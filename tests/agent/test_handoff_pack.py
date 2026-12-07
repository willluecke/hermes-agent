"""How much of a conversation a subscription CLI is handed (agent.handoff_pack).

Hermes Chat sends ``handoff`` with every turn: ``recent`` (the default in the
app), ``all``, or ``from`` a message the user picked. ``recent`` and ``from``
hand over exchanges (Will's messages and the final answers), word for word;
older exchanges and the narration between tool calls go to a transcript file
the model can open. ``from`` also starts the lane's session over. Callers that
send nothing keep the old whole-transcript handoff.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from agent import handoff_pack as hp


def _dialogue(pairs: int):
    entries = []
    for number in range(1, pairs + 1):
        entries.append(("user", f"question {number}"))
        entries.append(("assistant", f"answer {number}"))
    return entries


def _messages(pairs: int):
    return [{"role": role, "content": text} for role, text in _dialogue(pairs)]


# ── The choice ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"mode": "recent"}, {"mode": "recent"}),
        ({"mode": "ALL"}, {"mode": "all"}),
        ({"mode": "from", "text": "  pick me ", "role": "user", "after": 4},
         {"mode": "from", "text": "pick me", "role": "user", "after": 4}),
        ({"mode": "from", "text": "x", "role": "system", "after": True}, {"mode": "from", "text": "x"}),
        ({"mode": "from", "text": "   "}, None),
        ({"mode": "everything"}, None),
        ("recent", None),
        (None, None),
    ],
)
def test_clean_handoff(value, expected):
    assert hp.clean_handoff(value) == expected


def test_no_choice_keeps_the_whole_transcript():
    agent = SimpleNamespace(session_id="s")
    pack = hp.pack_entries(agent, _dialogue(12))
    assert len(pack.entries) == 24 and pack.skipped == 0 and pack.transcript_path is None
    assert hp.pack_note(pack) == ""
    assert not hp.starts_fresh(agent)


def test_recent_keeps_the_last_ten_exchanges_and_saves_the_rest(tmp_path):
    agent = SimpleNamespace(session_id="hermes-chat-abc", _handoff_choice={"mode": "recent"})
    pack = hp.pack_entries(agent, _dialogue(12))
    assert pack.entries[0] == ("user", "question 3")
    assert pack.exchanges == hp.RECENT_EXCHANGES and len(pack.entries) == 20 and pack.skipped == 4
    saved = Path(pack.transcript_path)
    assert saved.name == "hermes-chat-abc.md"
    text = saved.read_text()
    assert "question 1" in text and "answer 12" in text
    note = hp.pack_note(pack)
    assert "last 10 exchanges" in note and "other 4 messages" in note and str(saved) in note


def test_recent_hands_over_final_answers_not_the_narration_between_tool_calls():
    # Will, 2026-12-07: "only the last 10 back and forth from me and the
    # model's final answer". Narration rows go to the file, with Everything.
    entries = []
    for number in range(1, 13):
        entries += [("user", f"question {number}"), ("assistant", f"let me check {number}"),
                    ("assistant", f"still looking {number}"), ("assistant", f"answer {number}")]
    agent = SimpleNamespace(session_id="s-narration", _handoff_choice={"mode": "recent"})
    pack = hp.pack_entries(agent, entries)
    assert pack.entries[:2] == [("user", "question 3"), ("assistant", "answer 3")]
    assert all("let me check" not in text and "still looking" not in text for _, text in pack.entries)
    assert pack.exchanges == 10 and pack.skipped == len(entries) - 20
    assert "let me check 12" in Path(pack.transcript_path).read_text()
    everything = hp.pack_entries(SimpleNamespace(session_id="s", _handoff_choice={"mode": "all"}), entries)
    assert len(everything.entries) == len(entries)


def test_a_short_chat_with_narration_still_drops_the_narration():
    entries = [("user", "q1"), ("assistant", "let me look"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2")]
    agent = SimpleNamespace(session_id="s-short", _handoff_choice={"mode": "recent"})
    pack = hp.pack_entries(agent, entries)
    assert pack.entries == [("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2")]
    assert pack.skipped == 1 and pack.transcript_path


def test_a_short_chat_is_handed_over_whole():
    agent = SimpleNamespace(session_id="s", _handoff_choice={"mode": "recent"})
    pack = hp.pack_entries(agent, _dialogue(3))
    assert len(pack.entries) == 6 and pack.skipped == 0 and pack.transcript_path is None


def test_from_starts_at_the_picked_message():
    agent = SimpleNamespace(
        session_id="s", _handoff_choice={"mode": "from", "text": "question 3", "role": "user"}
    )
    pack = hp.pack_entries(agent, _dialogue(12))
    assert pack.entries[0] == ("user", "question 3") and pack.skipped == 4
    assert "message Will chose to continue from" in hp.pack_note(pack)
    assert hp.starts_fresh(agent)


def test_from_uses_the_position_to_tell_repeated_messages_apart():
    entries = [("user", "yes"), ("assistant", "a"), ("user", "other"), ("assistant", "b"),
               ("user", "yes"), ("assistant", "c")]
    first = SimpleNamespace(session_id="s", _handoff_choice={"mode": "from", "text": "yes", "role": "user", "after": 5})
    last = SimpleNamespace(session_id="s", _handoff_choice={"mode": "from", "text": "yes", "role": "user", "after": 1})
    assert hp.pack_entries(first, entries).skipped == 0
    assert hp.pack_entries(last, entries).skipped == 4


def test_a_whole_message_beats_a_longer_one_that_starts_the_same():
    agent = SimpleNamespace(session_id="s", _handoff_choice={"mode": "from", "text": "question 1", "role": "user"})
    pack = hp.pack_entries(agent, _dialogue(12))
    assert pack.entries[0] == ("user", "question 1") and pack.skipped == 0


def test_a_stored_row_may_carry_a_note_after_the_picked_text():
    entries = _dialogue(6)
    entries[4] = ("user", "question 3\n\n[Automated note from Jev ...]")
    agent = SimpleNamespace(session_id="s", _handoff_choice={"mode": "from", "text": "question 3", "role": "user"})
    assert hp.pack_entries(agent, entries).skipped == 4


def test_a_picked_message_that_is_gone_falls_back_to_recent_work():
    agent = SimpleNamespace(session_id="s", _handoff_choice={"mode": "from", "text": "never said"})
    pack = hp.pack_entries(agent, _dialogue(12))
    assert pack.anchor_missing and pack.mode == "recent"
    assert pack.entries[0] == ("user", "question 3")
    assert "was not found" in hp.pack_note(pack)


def test_a_delta_saves_the_whole_conversation_to_the_file():
    agent = SimpleNamespace(session_id="s-delta", _handoff_choice={"mode": "recent"})
    full = _dialogue(20)
    pack = hp.pack_entries(agent, full[-26:], full=full)
    assert pack.skipped == 6
    assert "question 1" in Path(pack.transcript_path).read_text()


def test_coverage_text():
    agent = SimpleNamespace(session_id="s", _handoff_choice={"mode": "recent"})
    pack = hp.pack_entries(agent, _dialogue(12))
    assert hp.coverage_text(pack, 20, 0) == (
        "10 exchanges of recent work (20 messages); the other 4 messages are in a transcript file it can open"
    )
    assert hp.coverage_text(None, 4, 0) == "4 messages"
    assert hp.coverage_text(None, 4, 2) == "4 messages; the 2 oldest messages did not fit"


# ── Claude Code lane ────────────────────────────────────────────────────────


@pytest.fixture
def claude_lane(tmp_path, monkeypatch):
    import os

    import run_agent
    from agent.transports.claude_code_session import ClaudeCodeSession, ClaudeCodeTurnResult
    from hermes_state import SessionDB

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
    calls = []

    def _run_turn(session, prompt):
        calls.append(SimpleNamespace(session_id=session.session_id, resume=session.resume, prompt=prompt))
        session.on_session_id(session.session_id)
        path = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "-work" / f"{session.session_id}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
        return ClaudeCodeTurnResult(final_text=f"answer {len(calls)}", session_id=session.session_id, session_confirmed=True)

    monkeypatch.setattr(ClaudeCodeSession, "run_turn", _run_turn)
    monkeypatch.setattr(ClaudeCodeSession, "close", lambda self: None)
    db = SessionDB()

    def make(session_id, choice=None):
        agent = run_agent.AIAgent(
            api_key="claude-cli-subscription-auth", base_url="claude-code://local",
            provider="claude-code", api_mode="claude_code", model="claude-fable-5",
            session_id=session_id, session_db=db, quiet_mode=True,
            skip_context_files=True, skip_memory=True, skip_background_review=True,
        )
        agent._handoff_choice = choice
        rows = []
        agent.tool_progress_callback = lambda event, name, preview, args, **kw: rows.append((event, preview, kw))
        agent.rows = rows
        return agent

    yield SimpleNamespace(make=make, calls=calls, db=db)
    db.close()


def test_claude_joining_a_long_chat_gets_recent_work_and_a_file(claude_lane):
    agent = claude_lane.make(f"hermes-chat-{uuid4()}", {"mode": "recent"})
    agent.run_conversation("Now on Claude.", conversation_history=_messages(12))
    prompt = claude_lane.calls[0].prompt
    assert "question 3" in prompt and "question 2" not in prompt
    assert "other 4 messages" in prompt and "/handoffs/" in prompt
    rows = [(preview, kw) for event, preview, kw in agent.rows if event == "session.continuity"]
    assert rows and rows[0][1]["mode"] == "rebuilt"
    assert "10 exchanges of recent work (20 messages); the other 4 messages are in a transcript file" in rows[0][0]


def test_claude_without_a_choice_still_gets_everything(claude_lane):
    agent = claude_lane.make(f"hermes-chat-{uuid4()}")
    agent.run_conversation("Now on Claude.", conversation_history=_messages(12))
    assert "question 1" in claude_lane.calls[0].prompt


def test_claude_continue_from_here_starts_a_fresh_session(claude_lane):
    session = f"hermes-chat-{uuid4()}"
    first = claude_lane.make(session, {"mode": "recent"})
    first.run_conversation("first topic")
    history = claude_lane.db.get_messages_as_conversation(session)
    history += [{"role": "user", "content": "second topic"}, {"role": "assistant", "content": "about the second"}]
    second = claude_lane.make(session, {"mode": "from", "text": "second topic", "role": "user"})
    second.run_conversation("carry on", conversation_history=history)
    fresh = claude_lane.calls[1]
    assert fresh.resume is False and fresh.session_id != claude_lane.calls[0].session_id
    assert "second topic" in fresh.prompt and "first topic" not in fresh.prompt
    assert "Will chose to continue from an earlier message" in fresh.prompt


# ── Codex lane ──────────────────────────────────────────────────────────────


class FakeCodexSession:
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.inputs = []
        self._thread_id = f"thread-{len(FakeCodexSession.instances) + 1}"
        self._resumed_existing_thread = False
        FakeCodexSession.instances.append(self)

    def capture_workspace_snapshot(self, task_id):
        return None

    def ensure_started(self):
        return self._thread_id

    def run_turn(self, user_input, absolute_turn_timeout=None, **_):
        self.inputs.append(user_input)
        return SimpleNamespace(
            interrupted=False, error=None, thread_id=self._thread_id, turn_id="turn-1",
            projected_messages=[{"role": "assistant", "content": "done"}], tool_iterations=0,
            final_text="done", should_retire=False, error_code=None,
        )

    def close(self):
        pass


def _codex_agent(tmp_path, choice):
    agent = MagicMock()
    agent._codex_session = None
    agent._codex_thread_state = {}
    agent._session_db = None
    agent._session_db_created = True
    agent.session_id = "hermes-chat-codex-handoff"
    agent.session_project = "general"
    agent.session_cwd = str(tmp_path)
    agent._steward_review = None
    agent.tool_progress_callback = None
    agent._iters_since_skill = 0
    agent._skill_nudge_interval = 0
    agent.valid_tool_names = set()
    agent.context_compressor = None
    agent._codex_compactions_announced = 0
    agent._history_prefix_restored = 0
    agent.read_only = False
    agent.reasoning_config = None
    agent.model = "gpt-6.1-sol"
    agent.provider = "openai-codex"
    agent.platform = "api_server"
    agent._handoff_choice = choice
    return agent


@pytest.fixture
def codex_lane(monkeypatch):
    import agent.transports.codex_app_server_session as transport

    FakeCodexSession.instances.clear()
    monkeypatch.setattr(transport, "CodexAppServerSession", FakeCodexSession)
    return FakeCodexSession


def test_codex_joining_a_long_chat_gets_recent_work_and_a_file(tmp_path, codex_lane):
    from agent.codex_runtime import run_codex_app_server_turn

    agent = _codex_agent(tmp_path, {"mode": "recent"})
    messages = _messages(12) + [{"role": "user", "content": "Now on Codex."}]
    run_codex_app_server_turn(agent, user_message="Now on Codex.", original_user_message="Now on Codex.",
                              messages=messages, effective_task_id="t")
    sent = str(codex_lane.instances[0].inputs[0])
    assert "question 3" in sent and "question 2" not in sent
    assert "other 4 messages" in sent and "/handoffs/" in sent


def test_codex_continue_from_here_starts_a_fresh_thread(tmp_path, codex_lane):
    from agent.codex_runtime import run_codex_app_server_turn

    agent = _codex_agent(tmp_path, {"mode": "recent"})
    run_codex_app_server_turn(agent, user_message="first topic", original_user_message="first topic",
                              messages=[{"role": "user", "content": "first topic"}], effective_task_id="t")
    agent._handoff_choice = {"mode": "from", "text": "second topic", "role": "user"}
    history = [
        {"role": "user", "content": "first topic"}, {"role": "assistant", "content": "done"},
        {"role": "user", "content": "second topic"}, {"role": "assistant", "content": "about the second"},
        {"role": "user", "content": "carry on"},
    ]
    run_codex_app_server_turn(agent, user_message="carry on", original_user_message="carry on",
                              messages=history, effective_task_id="t")
    assert len(codex_lane.instances) == 2
    assert codex_lane.instances[1].kwargs["resume_thread_id"] == ""
    sent = str(codex_lane.instances[1].inputs[0])
    assert "second topic" in sent and "first topic" not in sent
