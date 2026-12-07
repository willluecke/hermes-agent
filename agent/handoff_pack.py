"""What a model is given from the parts of a conversation it did not see.

A subscription CLI (Claude Code, Codex, agy) that joins a Hermes Chat
conversation without a session of its own is seeded with transcript text, and
one that resumes its session after other models answered gets the messages it
missed. Until 2026-12-07 both were the whole stored chat, up to 800k
characters on Claude. That block stays in the new session and rides along on
every later turn, and it buries the current task under old topics.

Hermes Chat now sends a choice with every turn (``handoff`` on /v1/runs):

- ``recent``: the last :data:`RECENT_EXCHANGES` exchanges, word for word: each
  of Will's messages and the final answer to it. Older exchanges, and the
  narration a model wrote between tool calls ("Let me check X..."), are saved
  to a transcript file the model can open when the request depends on them.
- ``all``: every message, narration included, as before. Also the default
  for callers that send no choice (workers, cron, other platforms), so they
  behave as they always did.
- ``from``: the exchanges from the message the user picked ("Continue from
  here"). It also starts the lane's session fresh, so the model's own older
  context does not ride along either.

Tool calls and tool output are never part of a handoff in any mode: the
stored dialogue the lanes hand over holds only text.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

RECENT_EXCHANGES = 10
MODES = ("recent", "all", "from")
DEFAULT_CHOICE = {"mode": "all"}
FROM_REASON = "Will chose to continue from an earlier message"
_FROM_TEXT_MAX = 2000
_MATCH_CHARS = 200


@dataclass
class HandoffPack:
    """The entries a model is handed, and what was left out."""

    entries: list
    skipped: int = 0
    mode: str = "all"
    transcript_path: Optional[str] = None
    anchor_missing: bool = False
    exchanges: int = 0


def clean_handoff(value: Any) -> Optional[dict]:
    """Validate a request's ``handoff``; None for absent or malformed."""
    if not isinstance(value, dict):
        return None
    mode = str(value.get("mode") or "").strip().lower()
    if mode in {"recent", "all"}:
        return {"mode": mode}
    if mode != "from":
        return None
    text = value.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    choice: dict = {"mode": "from", "text": text.strip()[:_FROM_TEXT_MAX]}
    if value.get("role") in {"user", "assistant"}:
        choice["role"] = value["role"]
    after = value.get("after")
    if isinstance(after, int) and not isinstance(after, bool) and 0 <= after <= 100_000:
        choice["after"] = after
    return choice


def handoff_choice(agent: Any) -> dict:
    choice = getattr(agent, "_handoff_choice", None)
    if isinstance(choice, dict) and choice.get("mode") in MODES:
        return choice
    return dict(DEFAULT_CHOICE)


def starts_fresh(agent: Any) -> bool:
    """Whether this turn must start its lane's session over ("Continue from here")."""
    return handoff_choice(agent).get("mode") == "from"


def entry_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "input_text", "output_text"}
        )
    return str(content or "")


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _matches(picked: str, stored: str) -> bool:
    picked, stored = _normalized(picked), _normalized(stored)
    if not picked or not stored:
        return False
    # The stored row starts with the picked text (up to _MATCH_CHARS). It may
    # carry more after it: an attachment note, a preflight note.
    size = min(_MATCH_CHARS, len(picked))
    return len(stored) >= size and stored[:size] == picked[:size]


def _anchor(entries: Sequence, choice: dict) -> Optional[int]:
    """Index of the picked message: a text match nearest its position."""
    role = choice.get("role")
    text = str(choice.get("text") or "")
    candidates = [
        index
        for index, entry in enumerate(entries)
        if (not role or entry[0] == role) and _matches(text, entry_text(entry[1]))
    ]
    if not candidates:
        return None
    # "question 1" also starts "question 10": a row that continues the picked
    # text past a word boundary (or not at all) is the better match.
    picked = _normalized(text)[:_MATCH_CHARS]
    whole = [
        index
        for index in candidates
        if len(picked) >= _MATCH_CHARS
        or _normalized(entry_text(entries[index][1]))[len(picked):len(picked) + 1] in {"", " "}
    ]
    candidates = whole or candidates
    after = choice.get("after")
    if not isinstance(after, int):
        return candidates[-1]
    last = len(entries) - 1
    return min(candidates, key=lambda index: (abs((last - index) - after), -index))


def exchanges(entries: Sequence) -> list:
    """Will's messages and the final answer to each.

    Of several assistant rows in a row only the last stays: the ones before it
    are narration between tool calls on the native Hermes models, or an answer
    restated after a verification send-back. On 2026-12-07 one chat held 138
    narration rows to Will's 21 messages, so ten raw messages could be three
    exchanges and filler.
    """
    kept = []
    for index, entry in enumerate(entries):
        if entry[0] == "assistant" and index + 1 < len(entries) and entries[index + 1][0] == "assistant":
            continue
        kept.append(entry)
    return kept


def _recent_start(dialogue: Sequence) -> int:
    users = [index for index, entry in enumerate(dialogue) if entry[0] == "user"]
    return users[-RECENT_EXCHANGES] if len(users) > RECENT_EXCHANGES else 0


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    return name[:120] or "conversation"


def _raw_calls(message: dict) -> list:
    calls = message.get("tool_calls")
    if isinstance(calls, str):
        try:
            import json

            calls = json.loads(calls)
        except ValueError:
            return []
    return calls if isinstance(calls, list) else []


def _transcript_items(entries: Sequence, messages: Optional[Sequence]) -> list:
    """``(kind, payload)`` in order: ``user``/``assistant`` text, ``call`` dicts.

    From the raw transcript when there is one: its tool rows are the calls of
    the native and Codex turns. Otherwise from the dialogue entries.
    """
    if messages is None:
        return [(entry[0], entry_text(entry[1])) for entry in entries]
    from agent.tool_log import INPUT_MAX, OUTPUT_MAX, clip

    items: list = []
    pending: dict = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if message.get("_pre_verify_synthetic") or message.get("_verification_stop_synthetic"):
            continue
        if role in {"user", "assistant"}:
            text = entry_text(message.get("content")).strip()
            if text:
                items.append((role, text))
            if role == "assistant":
                for call in _raw_calls(message):
                    function = call.get("function") if isinstance(call, dict) else None
                    if not isinstance(function, dict):
                        continue
                    record = {
                        "tool": str(function.get("name") or "tool"),
                        "input": clip(function.get("arguments"), INPUT_MAX),
                        "output": "",
                        "error": False,
                    }
                    items.append(("call", record))
                    if call.get("id"):
                        pending[str(call["id"])] = record
        elif role == "tool":
            record = pending.pop(str(message.get("tool_call_id") or ""), None)
            if record is not None:
                record["output"] = clip(entry_text(message.get("content")), OUTPUT_MAX)
    return items


def _call_lines(calls: Sequence) -> list:
    lines = ["Tools used in this turn (compact log):"]
    for call in calls:
        head = f"- {call.get('tool') or 'tool'}"
        if call.get("input"):
            head += f": {call['input']}"
        if call.get("error"):
            head += " (failed)"
        lines.append(head)
        if call.get("output"):
            lines.append("  → " + call["output"].replace("\n", "\n    "))
    return lines + [""]


def _matches_turn(user_text: str, recorded_turn: str) -> bool:
    a, b = _normalized(user_text)[:120], _normalized(recorded_turn)[:120]
    size = min(len(a), len(b))
    return bool(size) and a[:size] == b[:size]


def render_transcript(entries: Sequence, messages: Optional[Sequence], recorded: Sequence) -> list:
    """The transcript file's lines: the dialogue, each turn's tool calls under
    its user message. A turn's calls come from the recorded log when it has
    them (every lane, from 2026-12-07) and otherwise from the stored tool rows."""
    items = _transcript_items(entries, messages)
    lines = [
        "# Hermes Chat conversation transcript",
        "",
        "The whole conversation as text, oldest first, with a compact log of the "
        "tools used in each turn (inputs and the start of each output, trimmed). "
        "Saved by Hermes when a model was handed only part of the conversation.",
        "",
    ]
    number = 0
    cursor = 0
    index = 0
    while index < len(items):
        kind, payload = items[index]
        if kind != "user":
            if kind != "call":
                number += 1
                lines.extend([f"## {number}. Assistant", "", payload.strip(), ""])
            index += 1
            continue
        number += 1
        lines.extend([f"## {number}. Will", "", payload.strip(), ""])
        end = index + 1
        while end < len(items) and items[end][0] != "user":
            end += 1
        turn = items[index + 1:end]
        logged = None
        for position in range(cursor, len(recorded)):
            if _matches_turn(payload, str(recorded[position].get("turn") or "")):
                logged = recorded[position]["calls"]
                cursor = position + 1
                break
        calls = logged if logged is not None else [item[1] for item in turn if item[0] == "call"]
        if calls:
            lines.extend(_call_lines(calls))
        for kind, text in turn:
            if kind == "assistant":
                number += 1
                lines.extend([f"## {number}. Assistant", "", text.strip(), ""])
        index = end
    return lines


def write_transcript(
    agent: Any, entries: Sequence, messages: Optional[Sequence] = None
) -> Optional[str]:
    """Save the full dialogue and its tool log where the model can open it; the path, or None."""
    try:
        from hermes_constants import get_hermes_home
        from agent.tool_log import read_turns

        directory = get_hermes_home() / "handoffs"
        directory.mkdir(parents=True, exist_ok=True)
        session_id = str(getattr(agent, "session_id", "") or "")
        path = directory / f"{_safe_name(session_id)}.md"
        lines = render_transcript(entries, messages, read_turns(session_id) if session_id else [])
        fd, tmp = tempfile.mkstemp(dir=str(directory), prefix=".handoff-", suffix=".md")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines))
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise
        return str(path)
    except Exception:
        logger.warning("handoff transcript could not be saved", exc_info=True)
        return None


def pack_entries(
    agent: Any,
    entries: Sequence,
    *,
    full: Optional[Sequence] = None,
    messages: Optional[Sequence] = None,
) -> HandoffPack:
    """Apply this turn's choice to ``entries`` (``(role, content)`` pairs).

    ``full`` is the whole dialogue when ``entries`` is only a catch-up delta;
    it is what the transcript file holds. ``messages`` is the raw transcript
    the file is rendered from when the lane has it (its tool rows are the
    tool calls of turns from before the tool log existed).
    """
    entries = list(entries)
    choice = handoff_choice(agent)
    mode = choice["mode"]
    if mode == "all" or not entries:
        return HandoffPack(entries, 0, mode)
    dialogue = exchanges(entries)
    start: Optional[int] = None
    anchor_missing = False
    if mode == "from":
        start = _anchor(dialogue, choice)
        if start is None:
            anchor_missing = True
            logger.warning(
                "handoff: the picked message was not found in session %s; handing over recent work",
                getattr(agent, "session_id", ""),
            )
    if start is None:
        start = _recent_start(dialogue)
    kept = dialogue[start:]
    pack = HandoffPack(
        kept,
        len(entries) - len(kept),
        "recent" if anchor_missing else mode,
        None,
        anchor_missing,
        sum(1 for entry in kept if entry[0] == "user"),
    )
    if pack.skipped:
        pack.transcript_path = write_transcript(
            agent, list(full) if full is not None else entries, messages
        )
    return pack


def pack_note(pack: Optional[HandoffPack]) -> str:
    """The line that tells the model what was left out and where it is."""
    if pack is None or not pack.skipped:
        return ""
    from agent.continuity import plural

    what = (
        "This handoff starts at the message Will chose to continue from and holds "
        "his messages and the final answers"
        if pack.mode == "from"
        else f"This handoff holds the last {plural(pack.exchanges, 'exchange')} of the "
        "conversation: Will's messages and the final answers"
    )
    missing = (
        " (the message Will picked to continue from was not found, so the recent part is given instead)"
        if pack.anchor_missing
        else ""
    )
    where = (
        f" The full transcript, with a compact log of the tools used in each turn, is saved at "
        f"{pack.transcript_path}; open it if the request depends on something earlier."
        if pack.transcript_path
        else ""
    )
    return (
        f"\n[Hermes: {what}{missing}. The other {plural(pack.skipped, 'message')} "
        f"(earlier exchanges and narration between tool calls) are not included.{where}]"
    )


def coverage_text(pack: Optional[HandoffPack], carried: int, budget_omitted: int) -> str:
    """How a continuity row describes what the new session was given."""
    from agent.continuity import plural

    if pack is None or not pack.skipped:
        return f"{plural(carried, 'message')}" + (
            f"; the {plural(budget_omitted, 'oldest message')} did not fit" if budget_omitted else ""
        )
    given = (
        f"{plural(carried, 'message')} from the message you picked"
        if pack.mode == "from"
        else f"{plural(pack.exchanges, 'exchange')} of recent work ({plural(carried, 'message')})"
    )
    saved = " are in a transcript file it can open" if pack.transcript_path else " were left out"
    return f"{given}; the other {plural(pack.skipped + budget_omitted, 'message')}{saved}"
