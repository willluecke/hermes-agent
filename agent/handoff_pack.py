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


def write_transcript(agent: Any, entries: Sequence) -> Optional[str]:
    """Save the full dialogue where the model can open it; the path, or None."""
    try:
        from hermes_constants import get_hermes_home

        directory = get_hermes_home() / "handoffs"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{_safe_name(str(getattr(agent, 'session_id', '') or ''))}.md"
        lines = [
            "# Hermes Chat conversation transcript",
            "",
            "The whole conversation as text, oldest first. Saved by Hermes when a "
            "model was handed only part of it.",
            "",
        ]
        for number, entry in enumerate(entries, start=1):
            speaker = "Will" if entry[0] == "user" else "Assistant"
            lines.extend([f"## {number}. {speaker}", "", entry_text(entry[1]).strip(), ""])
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
    agent: Any, entries: Sequence, *, full: Optional[Sequence] = None
) -> HandoffPack:
    """Apply this turn's choice to ``entries`` (``(role, content)`` pairs).

    ``full`` is the whole dialogue when ``entries`` is only a catch-up delta;
    it is what the transcript file holds.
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
        pack.transcript_path = write_transcript(agent, list(full) if full is not None else entries)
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
        f" The full transcript is saved at {pack.transcript_path}; open it if the request depends on something earlier."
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
