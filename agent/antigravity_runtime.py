"""Hermes runtime backed by the signed-in Google Antigravity CLI (``agy``).

Hermes Chat offers ``antigravity::gemini-4-hydrogen`` as a subscription model,
next to "Hermes via Claude Max" and "Hermes via ChatGPT". The gateway hands
the whole turn to ``agy`` in print mode: one process per turn, the prompt as
one stream-json line on stdin (a long transcript does not fit an argument),
events as stream-json on stdout. The Antigravity conversation id is kept
against the Hermes session, so the next turn continues the same conversation
with ``--conversation``. When there is no conversation to continue (the first
Gemini turn of a chat that began on another model, a lost conversation, a
changed project) the new one is seeded with the stored transcript.

The CLI owns Google OAuth and the subscription quota. The child environment
carries no Google API key, Cloud project or Vertex switch, so a turn can never
fall onto a metered route.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

from agent.continuity import (
    emit_continuity,
    handoff_disclosure,
    plural,
    render_history_blocks,
)
from agent.redact import redact_sensitive_text

logger = logging.getLogger(__name__)

ANTIGRAVITY_PROVIDER = "antigravity"
ANTIGRAVITY_API_MODE = "antigravity_cli"
ANTIGRAVITY_BASE_URL = "antigravity://local"
ANTIGRAVITY_CONTINUITY_RUNTIME = "antigravity"
DEFAULT_ANTIGRAVITY_MODEL = "gemini-4-hydrogen"
DEFAULT_ANTIGRAVITY_EFFORT = "high"
ANTIGRAVITY_USAGE_LIMIT_ERROR_CODE = "antigravity_usage_limit"
ANTIGRAVITY_TURN_TIME_LIMIT_ERROR_CODE = "antigravity_turn_time_limit"

_STATE_KEY = "antigravity_session"
_STATE_VERSION = 1

# ``agy models`` lists each Gemini model once per thinking level
# (gemini-4-hydrogen-low … -xhigh). Hermes Chat shows one model with an effort
# picker; the effort becomes the suffix.
_MODEL_EFFORTS = ("low", "medium", "high", "xhigh")
# Levels a model offers when it is not the full ladder (``agy models`` on
# Google AI Pro, 2026-12-07: Carbon has no xhigh, and agy rejects
# ``gemini-4-carbon-xhigh`` as an unknown model).
_MODEL_LEVELS = {
    "gemini-4-carbon": ("low", "medium", "high"),
}
_EFFORT_MAP = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "ultra": "xhigh",
}

# agy keeps about 197 KB of one message and cuts the rest with a
# ``<truncated N bytes>`` marker (measured 2026-12-07 with agy 1.5.25: a
# 312 KB prompt kept 197 KB). The handoff stays well under that so the
# current request at the end is never the part that gets cut.
HANDOFF_MAX_CHARS = 150_000

# Display names Hermes Chat already knows (terminal rows, edit counts).
_TOOL_NAMES = {
    "run_command": "exec_command",
    "read_file": "read_file",
    "view_file": "read_file",
    "edit_file": "patch",
    "replace_file_content": "patch",
    "multi_replace_file_content": "patch",
    "sed_file": "patch",
    "write_file": "write_file",
    "write_to_file": "write_file",
    "grep_search": "search_files",
    "find_by_name": "search_files",
    "search_web": "web_search",
    "read_url_content": "web_extract",
}
_FILE_CHANGE_TOOLS = frozenset(
    {
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "sed_file",
        "write_file",
        "write_to_file",
    }
)
_PATH_KEYS = ("Path", "AbsolutePath", "TargetFile", "File", "path", "file_path")
_MAX_SNAPSHOT_BYTES = 2_000_000

RUNTIME_NOTE = (
    "Hermes runtime note: you are Gemini, running through the Google "
    "Antigravity CLI as the selected subscription runtime inside Hermes Chat. "
    "The person writing is Will. Follow his current request and the project's "
    "own instructions. Explicit instructions from him about commits, branches, "
    "previews, pushes or deploys are authoritative; do not invent a governance "
    "restriction. Run finite installs, builds and tests in the foreground. "
    "Launch long-lived previews only in tmux or a project service and verify "
    "the reachable URL before reporting it. He reads replies on a phone, so "
    "keep answers scannable."
)
READ_ONLY_NOTE = (
    "This scheduled review is read-only. Inspect and report only; do not edit "
    "files, run mutating commands, change external state, create tasks, or "
    "delegate work. Ask the user to authorize any follow-up action in an "
    "ordinary chat turn."
)
REBUILD_LEAD = (
    "You are continuing an existing Hermes Chat conversation in a new Gemini "
    "session. Its earlier part could not be continued here ({reason}), so "
    "Hermes restored the conversation below from its stored transcript. It is "
    "the conversation so far, not a summary, and earlier replies in it may "
    "come from other models. Continue it: do not restart completed discovery "
    "or describe this as a fresh start."
)
DELTA_LEAD = (
    "You are continuing your own Gemini session in this Hermes Chat "
    "conversation. Since your last turn, the messages below were added to the "
    "conversation without you; read them as context, then answer the current "
    "request."
)


# ── Model, command and environment ──────────────────────────────────────────


def antigravity_effort(reasoning_config: Any) -> str:
    """The thinking level a Hermes effort selection runs at."""
    if not isinstance(reasoning_config, dict):
        return DEFAULT_ANTIGRAVITY_EFFORT
    if reasoning_config.get("ultracode"):
        return "xhigh"
    if reasoning_config.get("enabled") is False:
        return "low"
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    return _EFFORT_MAP.get(effort, DEFAULT_ANTIGRAVITY_EFFORT)


def antigravity_model(model: Any, reasoning_config: Any = None) -> str:
    """``agy --model`` value: an explicit level suffix wins, else the effort's."""
    name = str(model or "").strip().lower() or DEFAULT_ANTIGRAVITY_MODEL
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    if any(name.endswith(f"-{level}") for level in _MODEL_EFFORTS):
        return name
    effort = antigravity_effort(reasoning_config)
    levels = _MODEL_LEVELS.get(name, _MODEL_EFFORTS)
    if effort not in levels:
        # The strongest level the model has below the one asked for.
        wanted = _MODEL_EFFORTS.index(effort)
        effort = next(
            (level for level in reversed(levels) if _MODEL_EFFORTS.index(level) <= wanted),
            levels[0],
        )
    return f"{name}-{effort}"


def antigravity_command() -> str:
    configured = os.environ.get("HERMES_ANTIGRAVITY_BIN", "").strip()
    if configured:
        return configured
    found = shutil.which("agy")
    if found:
        return found
    return str(Path("~/.local/bin/agy").expanduser())


def antigravity_args(
    *,
    model: str,
    conversation_id: Optional[str] = None,
    command: Optional[str] = None,
) -> list[str]:
    args = [
        command or antigravity_command(),
        "--input-format=stream-json",
        "--output-format=stream-json",
        f"--model={model}",
        # Hermes Chat turns run unattended, like the Claude and Codex lanes:
        # there is nobody at a terminal to approve a tool call.
        "--dangerously-skip-permissions",
        # A message that starts with a path (/home/...) is not a command.
        "--disable-slash-commands",
    ]
    if conversation_id:
        args.append(f"--conversation={conversation_id}")
    # ``-p`` takes a value; an empty one makes agy read stdin.
    args.append("--print=")
    return args


_GOOGLE_ROUTE_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GENAI_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_PROJECT_ID",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_CLOUD_QUOTA_PROJECT",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "CLOUDSDK_CORE_PROJECT",
    "VERTEX_CREDENTIALS_PATH",
    "VERTEX_PROJECT",
    "VERTEX_LOCATION",
)


def antigravity_env() -> dict[str, str]:
    """The child's environment: subscription OAuth only, no metered route."""
    from agent.transports.claude_code_session import _CREDENTIAL_NAME_RE
    from tools.environments.local import hermes_subprocess_env

    env = hermes_subprocess_env(inherit_credentials=False)
    for key in _GOOGLE_ROUTE_KEYS:
        env.pop(key, None)
    for key in list(env):
        if _CREDENTIAL_NAME_RE.search(key):
            env.pop(key, None)
    return env


# ── Session state ───────────────────────────────────────────────────────────


def _normalized_cwd(cwd: str) -> str:
    return str(Path(cwd).expanduser().resolve())


def load_antigravity_state(agent: Any) -> dict[str, Any]:
    state = getattr(agent, "_antigravity_resume_state", None)
    session_db = getattr(agent, "_session_db", None)
    outer = str(getattr(agent, "session_id", "") or "")
    if session_db is not None and outer:
        try:
            stored = session_db.get_session_model_config_value(outer, _STATE_KEY)
            if isinstance(stored, dict):
                state = stored
        except Exception:
            logger.warning("Antigravity session-state read failed", exc_info=True)
    return dict(state) if isinstance(state, dict) else {}


def persist_antigravity_state(
    agent: Any,
    *,
    conversation_id: str,
    cwd: str,
    messages: list[dict[str, Any]],
) -> None:
    if not conversation_id:
        return
    from agent.claude_runtime import _claude_history_fingerprint

    state = {
        "version": _STATE_VERSION,
        "conversation_id": conversation_id,
        "cwd": _normalized_cwd(cwd),
        "history_fingerprint": _claude_history_fingerprint(messages),
        "updated_at": time.time(),
    }
    agent._antigravity_resume_state = state
    session_db = getattr(agent, "_session_db", None)
    outer = str(getattr(agent, "session_id", "") or "")
    if session_db is None or not outer:
        return
    try:
        session_db.patch_session_model_config(outer, {_STATE_KEY: state})
    except Exception:
        logger.warning("Antigravity session-state persistence failed", exc_info=True)


# ── Transcript handoff ──────────────────────────────────────────────────────


def _render_block(role: str, text: str) -> str:
    return f"{'Will' if role == 'user' else 'Assistant'}: {text}"


def _handoff_entries(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    from agent.claude_runtime import _claude_handoff_entries

    return _claude_handoff_entries(messages)


def handoff_coverage(messages: list[dict[str, Any]], *, pack: Any = None) -> tuple[int, int]:
    entries = pack.entries if pack is not None else _handoff_entries(messages)
    _, omitted, _ = render_history_blocks(entries, HANDOFF_MAX_CHARS, _render_block)
    return len(entries) - omitted, omitted


def history_handoff(
    messages: list[dict[str, Any]], user_message: str, *, lead: str, pack: Any = None
) -> str:
    """The transcript handoff for ``messages``, or only what ``pack`` kept."""
    from agent.handoff_pack import pack_note

    blocks, omitted, truncated = render_history_blocks(
        pack.entries if pack is not None else _handoff_entries(messages),
        HANDOFF_MAX_CHARS,
        _render_block,
    )
    if not blocks:
        return user_message
    transcript = "\n\n".join(blocks) + handoff_disclosure(omitted, truncated) + pack_note(pack)
    return f"{lead}\n\nTranscript:\n{transcript}\n\nCurrent request:\n{user_message}"


# ── Turn ────────────────────────────────────────────────────────────────────


class AntigravityTurnResult:
    def __init__(self) -> None:
        self.conversation_id: str = ""
        self.final_text: str = ""
        self.status: str = ""
        self.error: Optional[str] = None
        self.error_code: Optional[str] = None
        self.interrupted: bool = False
        self.usage: dict[str, Any] = {}
        self.tool_iterations: int = 0
        self.exit_code: Optional[int] = None


class AntigravityTurn:
    """One ``agy`` print-mode process, readable as a stream of events."""

    def __init__(
        self,
        *,
        args: list[str],
        cwd: str,
        env: dict[str, str],
        prompt: str,
        on_event: Callable[[dict[str, Any]], None],
        on_conversation_id: Optional[Callable[[str], None]] = None,
        time_limit: float = 0.0,
    ) -> None:
        self.args = args
        self.cwd = cwd
        self.env = env
        self.prompt = prompt
        self.on_event = on_event
        self.on_conversation_id = on_conversation_id
        self.time_limit = time_limit
        self._process: Optional[subprocess.Popen] = None
        self._stop_reason: Optional[str] = None
        self._lock = threading.Lock()

    def request_interrupt(self) -> None:
        """Stop the turn without blocking the caller (the stop escalates
        SIGINT -> SIGTERM -> SIGKILL over a few seconds)."""
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = "interrupt"
        threading.Thread(target=self._stop, args=("interrupt",), daemon=True).start()

    def _stop(self, reason: str) -> None:
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = reason
            process = self._process
        if process is None or process.poll() is not None:
            return
        # agy runs commands in child shells; stop the whole group.
        for sig, wait in ((signal.SIGINT, 3.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 0.0)):
            try:
                os.killpg(process.pid, sig)
            except (ProcessLookupError, PermissionError):
                return
            except OSError:
                try:
                    process.send_signal(sig)
                except OSError:
                    return
            if not wait:
                return
            try:
                process.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def run(self) -> AntigravityTurnResult:
        result = AntigravityTurnResult()
        line = json.dumps(
            {"event": "user", "message": {"role": "user", "content": self.prompt}},
            ensure_ascii=False,
        )
        process = subprocess.Popen(
            self.args,
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        with self._lock:
            self._process = process
            stop_early = self._stop_reason is not None
        if stop_early:
            self._stop(self._stop_reason or "interrupt")
        stderr_tail: deque[str] = deque(maxlen=40)

        def _drain_stderr() -> None:
            assert process.stderr is not None
            for err_line in process.stderr:
                stderr_tail.append(err_line.rstrip("\n"))

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()
        timer: Optional[threading.Timer] = None
        if self.time_limit and self.time_limit > 0 and self.time_limit != float("inf"):
            timer = threading.Timer(self.time_limit, self._stop, args=("time_limit",))
            timer.daemon = True
            timer.start()
        try:
            assert process.stdin is not None
            try:
                process.stdin.write(line + "\n")
                process.stdin.close()
            except (BrokenPipeError, OSError):
                logger.debug("agy closed stdin before the prompt was written", exc_info=True)
            assert process.stdout is not None
            for raw in process.stdout:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    event = json.loads(raw)
                except ValueError:
                    logger.debug("agy non-JSON stdout: %s", raw[:300])
                    continue
                if not isinstance(event, dict):
                    continue
                self._observe(event, result)
                try:
                    self.on_event(event)
                except Exception:
                    logger.debug("Antigravity event callback failed", exc_info=True)
            result.exit_code = process.wait()
        finally:
            if timer is not None:
                timer.cancel()
            if process.poll() is None:
                self._stop("cleanup")
            stderr_thread.join(timeout=2.0)
        if self._stop_reason == "interrupt":
            result.interrupted = True
        elif self._stop_reason == "time_limit":
            result.interrupted = True
            result.error = "The turn reached its time limit and was stopped."
            result.error_code = ANTIGRAVITY_TURN_TIME_LIMIT_ERROR_CODE
        elif result.status != "SUCCESS" and result.error is None:
            tail = "\n".join(line for line in stderr_tail if line.strip())[-1500:]
            result.error = (
                f"Antigravity CLI exited with code {result.exit_code}"
                + (f": {tail}" if tail else " without a result.")
            )
        if result.error and result.error_code is None and _is_usage_limit(result.error):
            result.error_code = ANTIGRAVITY_USAGE_LIMIT_ERROR_CODE
        if result.error:
            result.error = redact_sensitive_text(result.error, force=True)
        return result

    def _observe(self, event: dict[str, Any], result: AntigravityTurnResult) -> None:
        kind = event.get("event")
        body = event.get(kind) if isinstance(kind, str) else None
        if not isinstance(body, dict):
            return
        conversation_id = str(event.get("conversation_id") or body.get("conversation_id") or "")
        if conversation_id and conversation_id != result.conversation_id:
            result.conversation_id = conversation_id
            if kind == "init" and self.on_conversation_id is not None:
                try:
                    self.on_conversation_id(conversation_id)
                except Exception:
                    logger.debug("Antigravity conversation-id callback failed", exc_info=True)
        if kind == "step_update":
            if body.get("step_type") == "tool" and body.get("state") == "DONE":
                result.tool_iterations += 1
        elif kind == "result":
            result.status = str(body.get("status") or "")
            result.final_text = str(body.get("response") or "").strip()
            usage = body.get("usage")
            if isinstance(usage, dict):
                result.usage = usage
            if result.status != "SUCCESS":
                error = str(body.get("error") or "").strip()
                result.error = error or f"Antigravity turn ended with status {result.status or 'unknown'}."


def _is_usage_limit(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in ("resource_exhausted", "quota", "rate limit", "usage limit", "weekly limit")
    )


def _is_missing_conversation(text: Optional[str]) -> bool:
    lowered = str(text or "").lower()
    return "conversation" in lowered and "not found" in lowered


# ── Event bridge ────────────────────────────────────────────────────────────


def _tool_path(params: dict[str, Any]) -> str:
    for key in _PATH_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _tool_preview(raw_name: str, params: dict[str, Any], cwd: Optional[str]) -> str:
    from agent.tool_diff import display_path

    path = _tool_path(params)
    if path:
        return display_path(path, cwd)
    for key in ("CommandLine", "Query", "query", "Pattern", "pattern", "Url", "url", "SearchPath"):
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _display_args(raw_name: str, params: dict[str, Any]) -> dict[str, Any]:
    """The tool's own parameters plus the names Hermes Chat reads."""
    args = dict(params)
    command = params.get("CommandLine")
    if isinstance(command, str) and command:
        args.setdefault("command", command)
    path = _tool_path(params)
    if path:
        args.setdefault("path", path)
    return args


def _snapshot(path: str, cwd: Optional[str]) -> Optional[list[bytes]]:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute() and cwd:
        candidate = Path(cwd) / candidate
    try:
        if not candidate.exists():
            return []
        if not candidate.is_file() or candidate.stat().st_size > _MAX_SNAPSHOT_BYTES:
            return None
        data = candidate.read_bytes()
    except OSError:
        return None
    if b"\0" in data:
        return None
    return data.splitlines()


def make_antigravity_event_bridge(
    agent: Any, *, cwd: Optional[str] = None
) -> Callable[[dict[str, Any]], None]:
    """Project agy stream-json steps onto Hermes run events.

    A reply's text arrives as ``agent_response`` deltas. Text written before a
    tool call is commentary and becomes an interim assistant message when the
    tool starts; the text after the last tool is the turn's answer, which the
    runtime delivers from the ``result`` event. File edits are diffed from
    before/after snapshots so Hermes Chat can show them red and green.
    """
    response_text: dict[int, list[str]] = {}
    order: list[int] = []
    started: dict[int, tuple[str, str, dict[str, Any], float, Optional[list[bytes]], str]] = {}

    def _emit_commentary() -> None:
        pieces = ["".join(response_text.pop(index, [])).strip() for index in order]
        order.clear()
        text = "\n\n".join(piece for piece in pieces if piece)
        if not text or not getattr(agent, "show_commentary", True):
            return
        emit = getattr(agent, "_emit_interim_assistant_message", None)
        if emit:
            try:
                emit({"role": "assistant", "content": text})
            except Exception:
                logger.debug("Antigravity commentary callback failed", exc_info=True)

    def _tool_started(step: dict[str, Any], index: int) -> None:
        _emit_commentary()
        info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}
        raw_name = str(step.get("tool_name") or info.get("name") or "tool")
        params = info.get("parameters") if isinstance(info.get("parameters"), dict) else {}
        name = _TOOL_NAMES.get(raw_name, raw_name)
        args = _display_args(raw_name, params)
        call_id = f"agy-{step.get('conversation_id') or ''}-{index}"
        before = None
        path = _tool_path(params)
        if raw_name in _FILE_CHANGE_TOOLS and path:
            before = _snapshot(path, cwd)
        started[index] = (call_id, name, args, time.monotonic(), before, raw_name)
        progress = getattr(agent, "tool_progress_callback", None)
        if progress:
            try:
                progress(
                    "tool.started",
                    name,
                    _tool_preview(raw_name, params, cwd)[:500],
                    args,
                    tool_call_id=call_id,
                )
            except Exception:
                logger.debug("Antigravity tool.started callback failed", exc_info=True)
        callback = getattr(agent, "tool_start_callback", None)
        if callback:
            try:
                callback(call_id, name, args)
            except Exception:
                logger.debug("Antigravity tool start callback failed", exc_info=True)

    def _tool_completed(step: dict[str, Any], index: int) -> None:
        if index not in started:
            _tool_started(step, index)
        call_id, name, args, started_at, before, raw_name = started.pop(index)
        info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}
        output = info.get("output")
        result = output if isinstance(output, str) else json.dumps(output) if output else ""
        error = info.get("error") or step.get("error")
        is_error = bool(error)
        if error and not result:
            result = str(error)
        result = redact_sensitive_text(result, force=True)
        edit_diff: dict[str, Any] = {}
        path = str(args.get("path") or "")
        if raw_name in _FILE_CHANGE_TOOLS and path and before is not None and not is_error:
            try:
                from agent.tool_diff import display_path, file_change_diff

                after = _snapshot(path, cwd)
                if after is not None:
                    edit_diff = file_change_diff([(display_path(path, cwd), before, after)]) or {}
            except Exception:
                logger.debug("Antigravity edit diff failed", exc_info=True)
        progress = getattr(agent, "tool_progress_callback", None)
        if progress:
            try:
                progress(
                    "tool.completed",
                    name,
                    None,
                    None,
                    duration=max(0.0, time.monotonic() - started_at),
                    is_error=is_error,
                    result=result,
                    tool_call_id=call_id,
                    **edit_diff,
                )
            except Exception:
                logger.debug("Antigravity tool.completed callback failed", exc_info=True)
        callback = getattr(agent, "tool_complete_callback", None)
        if callback:
            try:
                callback(call_id, name, args, result)
            except Exception:
                logger.debug("Antigravity tool complete callback failed", exc_info=True)

    def on_event(event: dict[str, Any]) -> None:
        if event.get("event") != "step_update":
            return
        step = event.get("step_update")
        if not isinstance(step, dict):
            return
        try:
            index = int(step.get("step_index"))
        except (TypeError, ValueError):
            return
        step_type = step.get("step_type")
        state = step.get("state")
        if step_type == "agent_response":
            delta = step.get("text_delta")
            if isinstance(delta, str) and delta:
                if index not in response_text:
                    response_text[index] = []
                    order.append(index)
                response_text[index].append(delta)
            return
        if step_type == "tool":
            if state == "ACTIVE" and index not in started:
                _tool_started(step, index)
            elif state == "DONE":
                _tool_completed(step, index)
            return

    return on_event


# ── Hermes turn ─────────────────────────────────────────────────────────────


def _announce_continuity(
    agent: Any,
    *,
    prior_messages: list[dict[str, Any]],
    rebuild_reason: str,
    delta: list[dict[str, Any]],
    conversation_id: str,
    pack: Any = None,
) -> None:
    from agent.handoff_pack import coverage_text

    skipped = pack.skipped if pack is not None else 0
    if rebuild_reason:
        carried, omitted = handoff_coverage(prior_messages, pack=pack)
        if not carried and not omitted and not skipped:
            return  # A new conversation: nothing to carry.
        emit_continuity(
            agent,
            ANTIGRAVITY_CONTINUITY_RUNTIME,
            "rebuilt",
            f"New Gemini session seeded from the stored transcript: {rebuild_reason}. "
            f"It was given {coverage_text(pack, carried, omitted)}.",
            reason=rebuild_reason,
            carried=carried,
            omitted=omitted + skipped,
            previous_session_id=conversation_id,
        )
        return
    if delta:
        passed = len(pack.entries) if pack is not None else len(delta)
        left_out = (
            f" (the {plural(skipped, 'earlier one')} are in a transcript file it can open)"
            if skipped
            else ""
        )
        emit_continuity(
            agent,
            ANTIGRAVITY_CONTINUITY_RUNTIME,
            "caught_up",
            f"Passed {plural(passed, 'message')} added since this session's last "
            f"turn to Gemini conversation {conversation_id[:8]}{left_out}.",
            caught_up=passed,
            session_id=conversation_id,
        )


def run_antigravity_turn(
    agent: Any,
    *,
    user_message: Any,
    original_user_message: Any,
    messages: list[dict[str, Any]],
    effective_task_id: str = "",
    should_review_memory: bool = False,
    plugin_user_context: str = "",
) -> dict[str, Any]:
    """Run one Antigravity subscription turn and return the standard agent result."""
    del effective_task_id, should_review_memory
    from agent.claude_runtime import (
        _claude_history_continues,
        _content_text,
        _materialize_images,
        strip_reattached_image_notes,
    )
    from agent.message_metadata import append_message
    from agent.runtime_cwd import resolve_agent_cwd
    from agent.turn_time_limit import turn_time_limit_seconds

    cwd = _normalized_cwd(getattr(agent, "session_cwd", None) or str(resolve_agent_cwd()))
    prior_messages = messages[:-1]
    state = load_antigravity_state(agent)
    prior_id = str(state.get("conversation_id") or "").strip()
    continues, delta = _claude_history_continues(state.get("history_fingerprint"), prior_messages)
    resume = bool(
        prior_id
        and state.get("version") == _STATE_VERSION
        and state.get("cwd") == cwd
        and continues
    )
    from agent.handoff_pack import FROM_REASON, pack_entries, starts_fresh

    # "Continue from here": a new Gemini conversation seeded from the picked
    # message on, so the old conversation's own context does not ride along.
    handoff_fresh = starts_fresh(agent)
    if handoff_fresh:
        resume = False
    rebuild_reason = ""
    if not resume:
        rebuild_reason = (
            FROM_REASON
            if handoff_fresh
            else "no Gemini session was recorded for this conversation"
            if not prior_id
            else "its session record is from an older Hermes version"
            if state.get("version") != _STATE_VERSION
            else f"the working directory changed ({state.get('cwd')} -> {cwd})"
            if state.get("cwd") != cwd
            else "the transcript changed since the Gemini session's last turn"
        )
    model = antigravity_model(getattr(agent, "model", ""), getattr(agent, "reasoning_config", None))
    read_only = bool(getattr(agent, "read_only", False))

    with tempfile.TemporaryDirectory(prefix="hermes-antigravity-images-") as image_dir:
        image_content = (
            original_user_message if isinstance(original_user_message, list) else user_message
        )
        attached_images, reference_images = _materialize_images(image_content, image_dir)
        prompt_text = strip_reattached_image_notes(
            user_message if isinstance(user_message, str) else _content_text(user_message)
        )
        if not prompt_text and attached_images:
            prompt_text = "Please inspect the attached image(s)."

        def _compose(resuming: bool, reason: str, pack: Any) -> str:
            if resuming:
                body = (
                    history_handoff(delta, prompt_text, lead=DELTA_LEAD, pack=pack)
                    if delta
                    else prompt_text
                )
                sections = [body]
            else:
                body = history_handoff(
                    prior_messages, prompt_text, lead=REBUILD_LEAD.format(reason=reason), pack=pack
                )
                sections = [RUNTIME_NOTE + (" " + READ_ONLY_NOTE if read_only else ""), body]
            if read_only and resuming:
                sections.append(READ_ONLY_NOTE)
            if plugin_user_context:
                sections.append(plugin_user_context)
            if attached_images:
                sections.append(
                    "Attached images are available at (open them with your file viewer):\n"
                    + "\n".join(f"- {path}" for path in attached_images)
                )
            if reference_images:
                sections.append(
                    "Images the user shared on earlier turns, re-supplied for "
                    "reference only. They are not new attachments; the current "
                    "request is the text above:\n"
                    + "\n".join(f"- {path}" for path in reference_images)
                )
            return "\n\n".join(section for section in sections if section)

        def _remember(conversation_id: str) -> None:
            # Persist as soon as agy names the conversation, so a stopped or
            # failed turn still continues it next time.
            persist_antigravity_state(
                agent, conversation_id=conversation_id, cwd=cwd, messages=messages
            )

        turn_limit = turn_time_limit_seconds() or 0.0

        def _attempt(conversation_id: Optional[str], prompt: str) -> AntigravityTurnResult:
            turn = AntigravityTurn(
                args=antigravity_args(model=model, conversation_id=conversation_id),
                cwd=cwd,
                env=antigravity_env(),
                prompt=prompt,
                on_event=make_antigravity_event_bridge(agent, cwd=cwd),
                on_conversation_id=_remember,
                time_limit=turn_limit,
            )
            agent._antigravity_turn = turn
            try:
                return turn.run()
            finally:
                if getattr(agent, "_antigravity_turn", None) is turn:
                    agent._antigravity_turn = None

        try:
            if resume:
                delta_pack = (
                    pack_entries(
                        agent,
                        _handoff_entries(delta),
                        full=_handoff_entries(prior_messages),
                        messages=prior_messages,
                    )
                    if delta
                    else None
                )
                _announce_continuity(
                    agent,
                    prior_messages=prior_messages,
                    rebuild_reason="",
                    delta=delta,
                    conversation_id=prior_id,
                    pack=delta_pack,
                )
                result = _attempt(prior_id, _compose(True, "", delta_pack))
                if (
                    result.error
                    and not result.interrupted
                    and not result.final_text
                    and _is_missing_conversation(result.error)
                ):
                    rebuild_reason = "the CLI no longer has its earlier Gemini conversation"
                    resume = False
                    logger.warning(
                        "Antigravity conversation %s missing for Hermes session %s; rebuilding",
                        prior_id,
                        getattr(agent, "session_id", ""),
                    )
            if not resume:
                if rebuild_reason:
                    logger.info(
                        "Antigravity: new conversation for Hermes session %s (%s)",
                        getattr(agent, "session_id", ""),
                        rebuild_reason,
                    )
                rebuild_pack = pack_entries(
                    agent, _handoff_entries(prior_messages), messages=prior_messages
                )
                _announce_continuity(
                    agent,
                    prior_messages=prior_messages,
                    rebuild_reason=rebuild_reason,
                    delta=[],
                    conversation_id=prior_id,
                    pack=rebuild_pack,
                )
                result = _attempt(None, _compose(False, rebuild_reason, rebuild_pack))
        except FileNotFoundError:
            error = (
                "The Antigravity CLI (agy) is not installed on this server. Install it "
                "from https://antigravity.google and sign in with `agy`."
            )
            return {
                "final_response": "",
                "messages": messages,
                "api_calls": 0,
                "completed": False,
                "partial": True,
                "interrupted": False,
                "error": error,
                "agent_persisted": True,
            }
        except Exception as exc:
            logger.exception("Antigravity turn failed")
            return {
                "final_response": "",
                "messages": messages,
                "api_calls": 0,
                "completed": False,
                "partial": True,
                "interrupted": False,
                "error": str(exc),
                "agent_persisted": True,
            }

    if result.error_code == ANTIGRAVITY_USAGE_LIMIT_ERROR_CODE:
        result.error = (
            "Antigravity quota reached for this Google account "
            "(check with `agy usage`). " + (result.error or "")
        ).strip()
    if result.error_code == ANTIGRAVITY_TURN_TIME_LIMIT_ERROR_CODE:
        from agent.turn_time_limit import STOPPED_MODE, time_limit_stop_text

        emit_continuity(
            agent,
            ANTIGRAVITY_CONTINUITY_RUNTIME,
            STOPPED_MODE,
            time_limit_stop_text("Gemini", turn_limit),
        )

    transcript_persisted = getattr(agent, "_session_db", None) is None
    if result.final_text:
        callback = getattr(agent, "_fire_stream_delta", None)
        if callback:
            callback(result.final_text)
        append_message(messages, {"role": "assistant", "content": result.final_text})
        if getattr(agent, "_session_db", None) is not None:
            try:
                agent._flush_messages_to_session_db(messages)
                transcript_persisted = True
            except Exception:
                logger.warning("Antigravity transcript persistence failed", exc_info=True)

    if result.conversation_id and result.status == "SUCCESS":
        synchronized = (
            messages if not result.final_text or transcript_persisted else messages[:-1]
        )
        persist_antigravity_state(
            agent, conversation_id=result.conversation_id, cwd=cwd, messages=synchronized
        )

    input_tokens = int(result.usage.get("input_tokens") or 0)
    output_tokens = int(result.usage.get("output_tokens") or 0) + int(
        result.usage.get("thinking_tokens") or 0
    )
    agent.session_prompt_tokens = getattr(agent, "session_prompt_tokens", 0) + input_tokens
    agent.session_completion_tokens = getattr(agent, "session_completion_tokens", 0) + output_tokens
    agent.session_total_tokens = (
        getattr(agent, "session_total_tokens", 0) + input_tokens + output_tokens
    )
    user_interrupted = bool(result.interrupted and getattr(agent, "_interrupt_requested", False))
    interrupt_message = getattr(agent, "_interrupt_message", None) if user_interrupted else None
    if user_interrupted:
        agent.clear_interrupt()
    elif getattr(agent, "_interrupt_requested", False):
        discard = getattr(agent, "discard_stale_interrupt", None)
        if callable(discard):
            discard()
    completed = not result.interrupted and result.error is None and bool(result.final_text)
    return {
        "final_response": result.final_text,
        "messages": messages,
        "api_calls": 1,
        "completed": completed,
        "partial": not completed,
        "interrupted": user_interrupted,
        **({"interrupt_message": interrupt_message} if interrupt_message else {}),
        "error": result.error,
        **({"error_code": result.error_code} if result.error_code else {}),
        **(
            {"failed": True, "failure_reason": "rate_limit"}
            if result.error_code == ANTIGRAVITY_USAGE_LIMIT_ERROR_CODE
            else {}
        ),
        "agent_persisted": True,
        "antigravity_conversation_id": result.conversation_id,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
