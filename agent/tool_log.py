"""A compact log of the tools each Hermes Chat turn used.

Handoff transcript files (agent.handoff_pack) hold the conversation a model
was not handed in full. Will asked (2026-12-07) for the tool calls to be in
that file too, compactly, while staying out of what any model is handed.

The Claude Code and agy lanes store only each turn's final answer in the
session transcript; their tool calls live in the CLI's own files. Every lane's
tool calls do pass through one place, the run's event callback in the API
server, so :func:`wrap_event_callback` records them there: one JSON line per
completed call in ``$HERMES_HOME/handoffs/<session>.tools.jsonl`` with the
tool, a short input, the head of its output and the turn's user message.
Input is cut to :data:`INPUT_MAX` characters, output to :data:`OUTPUT_MAX`,
and both are redacted.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from agent.redact import redact_sensitive_text

logger = logging.getLogger(__name__)

INPUT_MAX = 300
OUTPUT_MAX = 600
TURN_MAX = 300
_SUFFIX = ".tools.jsonl"


def _safe_name(value: str) -> str:
    from agent.handoff_pack import _safe_name as safe

    return safe(value)


def tool_log_path(session_id: str) -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "handoffs" / f"{_safe_name(session_id)}{_SUFFIX}"


def clip(text: Any, limit: int) -> str:
    """Redacted ``text`` cut to ``limit`` characters, saying how much was cut."""
    value = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str) if text else ""
    value = redact_sensitive_text(value.strip(), force=True)
    if len(value) <= limit:
        return value
    return f"{value[:limit].rstrip()} … [{len(value) - limit:,} characters cut]"


class ToolLogRecorder:
    """Pairs a run's tool starts with their completions and appends each call."""

    def __init__(self, session_id: str, turn_text: str, run_id: str = "") -> None:
        self.path = tool_log_path(session_id)
        self.turn = clip(turn_text, TURN_MAX)
        self.run_id = run_id
        self._by_id: dict[str, dict] = {}
        self._by_name: dict[str, deque] = {}
        self._lock = threading.Lock()

    def observe(self, event_type: str, tool_name: Optional[str], preview: Any, args: Any, **kwargs: Any) -> None:
        name = str(tool_name or "tool")
        call_id = str(kwargs.get("tool_call_id") or "")
        if event_type == "tool.started":
            shown = preview if isinstance(preview, str) and preview.strip() else args
            start = {"tool": name, "input": clip(shown, INPUT_MAX)}
            with self._lock:
                if call_id:
                    self._by_id[call_id] = start
                else:
                    self._by_name.setdefault(name, deque()).append(start)
            return
        if event_type not in {"tool.completed", "tool.failed"}:
            return
        with self._lock:
            start = self._by_id.pop(call_id, None) if call_id else None
            if start is None and self._by_name.get(name):
                start = self._by_name[name].popleft()
        record = {
            "at": round(time.time(), 3),
            "run_id": self.run_id,
            "turn": self.turn,
            "tool": (start or {}).get("tool") or name,
            "input": (start or {}).get("input", ""),
            "output": clip(kwargs.get("result"), OUTPUT_MAX),
            "error": bool(kwargs.get("is_error")) or event_type == "tool.failed",
        }
        self._append(record)

    def _append(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)


def wrap_event_callback(
    callback: Callable[..., Any], *, session_id: Optional[str], turn_text: str, run_id: str = ""
) -> Callable[..., Any]:
    """``callback`` that also records the run's tool calls; unchanged without a session."""
    if not session_id:
        return callback
    recorder = ToolLogRecorder(session_id, turn_text, run_id)

    def _wrapped(event_type: str, tool_name: Optional[str] = None, preview: Any = None, args: Any = None, **kwargs: Any):
        try:
            recorder.observe(event_type, tool_name, preview, args, **kwargs)
        except Exception:
            logger.debug("tool log record failed", exc_info=True)
        return callback(event_type, tool_name, preview, args, **kwargs)

    return _wrapped


def read_turns(session_id: str) -> list[dict]:
    """The recorded calls grouped by turn, oldest first: ``[{turn, calls}]``."""
    try:
        lines = tool_log_path(session_id).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    turns: list[dict] = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        key = (record.get("run_id") or "", record.get("turn") or "")
        if not turns or turns[-1]["key"] != key:
            turns.append({"key": key, "turn": record.get("turn") or "", "calls": []})
        turns[-1]["calls"].append(record)
    return turns
