"""Integration test for the codex_app_server runtime path through AIAgent.

Verifies that:
  - api_mode='codex_app_server' is accepted on AIAgent construction
  - run_conversation() takes the early-return path and never enters the
    chat completions loop
  - Projected messages from a fake Codex session land in the messages list
  - tool_iterations from the codex session tick the skill nudge counter
  - Memory nudge counter ticks once per turn
  - The returned dict has the same shape as the chat_completions path
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import run_agent
from agent.transports.codex_app_server_session import CodexAppServerSession, TurnResult


@pytest.fixture
def fake_session(monkeypatch):
    """Replace CodexAppServerSession with a stub that returns a fixed
    TurnResult, so we can drive AIAgent without spawning real codex."""

    def fake_run_turn(self, user_input: str, **kwargs):
        return TurnResult(
            final_text=f"echo: {user_input}",
            projected_messages=[
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "exec_1", "type": "function",
                                 "function": {"name": "exec_command",
                                              "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "exec_1", "content": "ok"},
                {"role": "assistant", "content": f"echo: {user_input}"},
            ],
            tool_iterations=1,
            interrupted=False,
            error=None,
            turn_id="turn-stub-1",
            thread_id="thread-stub-1",
        )

    monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
    monkeypatch.setattr(
        CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
    )


def _make_codex_agent(**kwargs):
    """Construct an AIAgent in codex_app_server mode without contacting any
    real provider. We pass api_mode explicitly so the constructor takes the
    fast path for direct credentials."""
    return run_agent.AIAgent(
        api_key="stub",
        base_url="https://stub.invalid",
        provider="openai",
        api_mode="codex_app_server",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        **kwargs,
    )


class TestApiModeAccepted:
    def test_api_mode_is_codex_app_server(self):
        agent = _make_codex_agent()
        assert agent.api_mode == "codex_app_server"


class TestRunConversationCodexPath:
    def test_run_conversation_returns_codex_shape(self, fake_session):
        agent = _make_codex_agent()
        # No background review fork during tests
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello there")
        assert result["final_response"] == "echo: hello there"
        assert result["completed"] is True
        assert result["partial"] is False
        assert result["error"] is None
        assert result["api_calls"] == 1
        assert result["codex_thread_id"] == "thread-stub-1"
        assert result["codex_turn_id"] == "turn-stub-1"

    def test_first_event_watchdog_uses_config_and_reports_durable_ids(
        self, monkeypatch
    ):
        observed = {}
        progress = []
        statuses = []

        def fake_resolve_timeout(key, *, default, env_var=None):
            del default, env_var
            assert key == "codex_app_server.first_event"
            return 17.0

        def fake_run_turn(session, user_input, **kwargs):
            del kwargs
            observed["input"] = user_input
            observed["first_event_timeout"] = session.first_event_timeout
            session.on_watchdog_timeout(
                {
                    "code": "codex_first_event_timeout",
                    "attempt": 1,
                    "retrying": False,
                    "timeout_seconds": 17.0,
                    "thread_id": "thread-stub-1",
                    "turn_id": "turn-stub-1",
                }
            )
            return TurnResult(
                interrupted=True,
                error="Codex accepted the turn but emitted no activity",
                error_code="codex_first_event_timeout",
                should_retire=True,
                thread_id="thread-stub-1",
                turn_id="turn-stub-1",
            )

        monkeypatch.setattr("agent.deadline.resolve_timeout", fake_resolve_timeout)
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession,
            "ensure_started",
            lambda self: "thread-stub-1",
        )
        agent = _make_codex_agent()
        agent.tool_progress_callback = lambda *args, **kwargs: progress.append(
            (args, kwargs)
        )
        agent.status_callback = lambda *args: statuses.append(args)

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("repair the stall")

        message = (
            "Codex accepted the turn but emitted no turn-scoped activity within "
            "17 seconds—stopping that turn and resetting the runtime. The prompt "
            "was not replayed."
        )
        assert observed == {
            "input": "repair the stall",
            "first_event_timeout": 17.0,
        }
        assert progress[0][0][:3] == (
            "runtime.first_event_timeout",
            "codex-app-server",
            message,
        )
        assert progress[0][1]["thread_id"] == "thread-stub-1"
        assert progress[0][1]["turn_id"] == "turn-stub-1"
        assert statuses == [("lifecycle", message)]
        assert result["completed"] is False
        assert result["partial"] is True
        assert result["error_code"] == "codex_first_event_timeout"

    def test_enabled_workspace_snapshot_precedes_native_turn(
        self, fake_session, monkeypatch, tmp_path
    ):
        workspace = tmp_path / "reg-watch"
        workspace.mkdir()
        order: list[str] = []
        original_run_turn = CodexAppServerSession.run_turn

        def tracked_run_turn(self, user_input: str, **kwargs):
            order.append("turn")
            return original_run_turn(self, user_input, **kwargs)

        snapshot = SimpleNamespace(as_dict=lambda: {"snapshot_id": "snap-1"})

        def fake_snapshot(**kwargs):
            order.append("snapshot")
            assert kwargs["workspace_root"] == str(workspace)
            assert kwargs["project"] == "reg-watch"
            assert kwargs["policy"].enabled is True
            return snapshot

        monkeypatch.setattr(CodexAppServerSession, "run_turn", tracked_run_turn)
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {
                "codex_runtime": {
                    "workspace_snapshots": {
                        "enabled": True,
                        "keep_snapshots": 8,
                        "timeout_seconds": 30,
                    }
                }
            },
        )
        monkeypatch.setattr(
            "tools.workspace_snapshots.capture_workspace_snapshot", fake_snapshot
        )

        agent = _make_codex_agent(status_callback=lambda kind, text: order.append(text))
        agent.session_cwd = str(workspace)
        agent.session_project = "reg-watch"
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("continue")

        assert result["completed"] is True
        # A snapshot that finishes quickly posts no notice: a notice left on
        # screen after a 0.05s snapshot read as the cause of a later Codex wait.
        assert order == ["snapshot", "turn"]
        assert agent._last_workspace_snapshot == {"snapshot_id": "snap-1"}

    def test_slow_workspace_snapshot_announces_itself_then_its_completion(
        self, fake_session, monkeypatch, tmp_path
    ):
        import time as _time

        import agent.codex_runtime as codex_runtime

        workspace = tmp_path / "reg-watch"
        workspace.mkdir()
        order: list[str] = []
        original_run_turn = CodexAppServerSession.run_turn

        def tracked_run_turn(self, user_input: str, **kwargs):
            order.append("turn")
            return original_run_turn(self, user_input, **kwargs)

        snapshot = SimpleNamespace(as_dict=lambda: {"snapshot_id": "snap-slow"})

        def slow_snapshot(**kwargs):
            _time.sleep(0.4)
            order.append("snapshot")
            return snapshot

        monkeypatch.setattr(codex_runtime, "SNAPSHOT_NOTICE_DELAY_SECONDS", 0.05)
        monkeypatch.setattr(CodexAppServerSession, "run_turn", tracked_run_turn)
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {
                "codex_runtime": {
                    "workspace_snapshots": {
                        "enabled": True,
                        "keep_snapshots": 8,
                        "timeout_seconds": 30,
                    }
                }
            },
        )
        monkeypatch.setattr(
            "tools.workspace_snapshots.capture_workspace_snapshot", slow_snapshot
        )

        agent = _make_codex_agent(status_callback=lambda kind, text: order.append(text))
        agent.session_cwd = str(workspace)
        agent.session_project = "reg-watch"
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("continue")

        assert result["completed"] is True
        assert order[0] == "Preparing a workspace recovery snapshot before Codex starts."
        assert order[1] == "snapshot"
        assert order[2].startswith("Recovery snapshot saved in 0.")
        assert order[2].endswith("s. Starting Codex…")
        # The completion line already says Codex is starting; no second notice.
        assert order[3:] == ["turn"]

    def test_workspace_snapshot_failure_prevents_native_turn(
        self, fake_session, monkeypatch, tmp_path
    ):
        from tools.workspace_snapshots import WorkspaceSnapshotError

        workspace = tmp_path / "reg-watch"
        workspace.mkdir()
        run_turn = MagicMock()
        monkeypatch.setattr(CodexAppServerSession, "run_turn", run_turn)
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {
                "codex_runtime": {
                    "workspace_snapshots": {"enabled": True}
                }
            },
        )
        monkeypatch.setattr(
            "tools.workspace_snapshots.capture_workspace_snapshot",
            MagicMock(side_effect=WorkspaceSnapshotError("snapshot unavailable")),
        )

        agent = _make_codex_agent()
        agent.session_cwd = str(workspace)
        agent.session_project = "reg-watch"
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("continue")

        run_turn.assert_not_called()
        assert result["completed"] is False
        assert "snapshot unavailable" in (result["error"] or "")

    def test_turn_completed_without_final_text_is_partial_failure(
        self, monkeypatch
    ):
        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(
                final_text="",
                projected_messages=[
                    {"role": "tool", "tool_call_id": "exec_1", "content": "ok"}
                ],
                tool_iterations=1,
                interrupted=False,
                error=None,
                turn_id="turn-empty-final",
                thread_id="thread-empty-final",
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession,
            "ensure_started",
            lambda self: "thread-empty-final",
        )

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("continue")

        assert result["final_response"] == ""
        assert result["completed"] is False
        assert result["partial"] is True
        assert "without final assistant text" in result["error"]

    def _thread_state(self, entries, thread_id, cwd=None):
        from agent.codex_runtime import (
            _codex_history_fingerprint,
            _normalized_codex_cwd,
        )
        from agent.runtime_cwd import resolve_agent_cwd

        return {
            "version": 1,
            "thread_id": thread_id,
            "cwd": _normalized_codex_cwd(cwd or str(resolve_agent_cwd())),
            "seen_count": len(entries),
            "fingerprint": _codex_history_fingerprint(entries),
            "updated_at": 0.0,
        }

    def _patch_session(self, monkeypatch, captured):
        def fake_init(self, **kwargs):
            captured["resume_thread_id"] = kwargs.get("resume_thread_id")
            self._thread_id = kwargs.get("resume_thread_id") or "thread-new"
            self._resumed_existing_thread = bool(kwargs.get("resume_thread_id"))

        def fake_run_turn(self, user_input, **kwargs):
            captured["user_input"] = user_input
            return TurnResult(
                final_text="continued",
                projected_messages=[
                    {"role": "assistant", "content": "continued"}
                ],
                turn_id="turn-resumed",
                thread_id=self._thread_id,
            )

        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(
            CodexAppServerSession,
            "ensure_started",
            lambda self: self._thread_id,
        )
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)

    def test_thread_without_recorded_history_is_not_resumed(
        self, monkeypatch, tmp_path
    ):
        """A bare thread id proves nothing about what that thread contains.

        This is the shape every conversation bound before thread state existed
        arrives in: resuming it would silently continue from whatever tail the
        native thread happens to hold.
        """
        from hermes_state import SessionDB

        captured: dict = {}
        self._patch_session(monkeypatch, captured)

        db = SessionDB(tmp_path / "state.db")
        session_id = "hermes-chat-context-legacy"
        db.create_session(session_id, "api_server")
        db.patch_session_model_config(
            session_id,
            {"_codex_app_server_thread_id": "thread-existing-regwatch"},
        )
        agent = _make_codex_agent(session_id=session_id, session_db=db)

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation(
                "continue",
                conversation_history=[
                    {"role": "user", "content": "Work on RegWatch"},
                    {"role": "assistant", "content": "RegWatch is loaded"},
                ],
            )

        assert captured["resume_thread_id"] in {None, ""}
        assert "<hermes_conversation_history>" in captured["user_input"]
        assert "RegWatch is loaded" in captured["user_input"]

    def test_thread_matching_the_transcript_resumes_untouched(
        self, monkeypatch, tmp_path
    ):
        from hermes_state import SessionDB

        captured: dict = {}
        self._patch_session(monkeypatch, captured)

        history = [
            {"role": "user", "content": "Work on RegWatch"},
            {"role": "assistant", "content": "RegWatch is loaded"},
        ]
        db = SessionDB(tmp_path / "state.db")
        session_id = "hermes-chat-context-current"
        db.create_session(session_id, "api_server")
        db.patch_session_model_config(
            session_id,
            {
                "_codex_app_server_thread_id": "thread-current",
                "_codex_app_server_thread_state": self._thread_state(
                    [
                        ("user", "Work on RegWatch"),
                        ("assistant", "RegWatch is loaded"),
                    ],
                    "thread-current",
                ),
            },
        )
        agent = _make_codex_agent(session_id=session_id, session_db=db)

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("continue", conversation_history=history)

        assert captured["resume_thread_id"] == "thread-current"
        # Nothing was missed, so the turn carries the user message alone.
        assert captured["user_input"] == "continue"

    def test_thread_behind_the_transcript_gets_only_the_missed_messages(
        self, monkeypatch, tmp_path
    ):
        """The regwatch failure: turns answered by another runtime while the
        native thread stood still. The thread is still usable — it just has to
        be told what it missed, and only what it missed."""
        from hermes_state import SessionDB

        captured: dict = {}
        self._patch_session(monkeypatch, captured)

        db = SessionDB(tmp_path / "state.db")
        session_id = "hermes-chat-context-behind"
        db.create_session(session_id, "api_server")
        db.patch_session_model_config(
            session_id,
            {
                "_codex_app_server_thread_id": "thread-behind",
                # The thread stopped after the first exchange.
                "_codex_app_server_thread_state": self._thread_state(
                    [
                        ("user", "Set up the mailbox"),
                        ("assistant", "Mailbox is Pending"),
                    ],
                    "thread-behind",
                ),
            },
        )
        agent = _make_codex_agent(session_id=session_id, session_db=db)

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation(
                "Did you see this or no?",
                conversation_history=[
                    {"role": "user", "content": "Set up the mailbox"},
                    {"role": "assistant", "content": "Mailbox is Pending"},
                    {"role": "user", "content": "I have been sending 3 a day"},
                    {
                        "role": "assistant",
                        "content": "Warmup started Sep 3 across three accounts",
                    },
                ],
            )

        assert captured["resume_thread_id"] == "thread-behind"
        user_input = captured["user_input"]
        assert "<hermes_missed_messages>" in user_input
        assert "I have been sending 3 a day" in user_input
        assert "Warmup started Sep 3 across three accounts" in user_input
        # The thread already holds the opening exchange; re-sending it would
        # duplicate context the native thread can see for itself.
        assert "Mailbox is Pending" not in user_input
        assert "<current_user_request>\nDid you see this or no?" in user_input

    def test_transcript_rewrite_forces_a_fresh_thread(
        self, monkeypatch, tmp_path
    ):
        from hermes_state import SessionDB

        captured: dict = {}
        self._patch_session(monkeypatch, captured)

        db = SessionDB(tmp_path / "state.db")
        session_id = "hermes-chat-context-rewritten"
        db.create_session(session_id, "api_server")
        db.patch_session_model_config(
            session_id,
            {
                "_codex_app_server_thread_id": "thread-rewritten",
                "_codex_app_server_thread_state": self._thread_state(
                    [
                        ("user", "Work on RegWatch"),
                        ("assistant", "RegWatch is loaded"),
                    ],
                    "thread-rewritten",
                ),
            },
        )
        agent = _make_codex_agent(session_id=session_id, session_db=db)

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation(
                "continue",
                conversation_history=[
                    # Same length, different content: a rewind/branch, not an
                    # append. The recorded prefix no longer describes it.
                    {"role": "user", "content": "Work on ToneTrace instead"},
                    {"role": "assistant", "content": "ToneTrace is loaded"},
                ],
            )

        assert captured["resume_thread_id"] in {None, ""}
        assert "<hermes_conversation_history>" in captured["user_input"]

    def test_resident_session_is_retired_when_its_thread_went_stale(
        self, monkeypatch, tmp_path
    ):
        """A warm process is not continuity. The same AIAgent survives a model
        switch, so a resident thread can be exactly as stale as a persisted one
        — and it never reaches the resume path at all."""
        from hermes_state import SessionDB

        captured: dict = {}
        self._patch_session(monkeypatch, captured)
        closed: list[str] = []

        db = SessionDB(tmp_path / "state.db")
        session_id = "hermes-chat-context-resident"
        db.create_session(session_id, "api_server")
        db.patch_session_model_config(
            session_id,
            {"_codex_app_server_thread_id": "thread-resident"},
        )
        agent = _make_codex_agent(session_id=session_id, session_db=db)
        agent._codex_session = SimpleNamespace(
            _thread_id="thread-resident",
            _resumed_existing_thread=True,
            close=lambda: closed.append("thread-resident"),
        )

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation(
                "continue",
                conversation_history=[
                    {"role": "user", "content": "Work on RegWatch"},
                    {"role": "assistant", "content": "RegWatch is loaded"},
                ],
            )

        assert closed == ["thread-resident"]
        assert "<hermes_conversation_history>" in captured["user_input"]

    def test_completed_turn_records_what_the_thread_consumed(
        self, monkeypatch, tmp_path
    ):
        from hermes_state import SessionDB
        from agent.codex_runtime import (
            _codex_dialogue_entries,
            _codex_history_fingerprint,
        )

        captured: dict = {}
        self._patch_session(monkeypatch, captured)

        db = SessionDB(tmp_path / "state.db")
        session_id = "hermes-chat-context-record"
        db.create_session(session_id, "api_server")
        agent = _make_codex_agent(session_id=session_id, session_db=db)

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation(
                "continue",
                conversation_history=[
                    {"role": "user", "content": "Work on RegWatch"},
                    {"role": "assistant", "content": "RegWatch is loaded"},
                ],
            )

        state = db.get_session_model_config_value(
            session_id, "_codex_app_server_thread_state"
        )
        assert state["thread_id"] == "thread-new"
        # prior exchange + this user message + the projected answer
        assert state["seen_count"] == 4
        assert state["fingerprint"] == _codex_history_fingerprint(
            _codex_dialogue_entries(
                [
                    {"role": "user", "content": "Work on RegWatch"},
                    {"role": "assistant", "content": "RegWatch is loaded"},
                    {"role": "user", "content": "continue"},
                    {"role": "assistant", "content": "continued"},
                ]
            )
        )

    def test_fresh_thread_receives_durable_history_handoff(
        self, monkeypatch, tmp_path
    ):
        from hermes_state import SessionDB

        captured: dict = {}

        def fake_init(self, **kwargs):
            captured["resume_thread_id"] = kwargs.get("resume_thread_id")
            self._thread_id = "thread-new-regwatch"
            self._resumed_existing_thread = False

        def fake_run_turn(self, user_input, **kwargs):
            captured["user_input"] = user_input
            return TurnResult(
                final_text="continued",
                projected_messages=[
                    {"role": "assistant", "content": "continued"}
                ],
                turn_id="turn-new",
                thread_id=self._thread_id,
            )

        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(
            CodexAppServerSession,
            "ensure_started",
            lambda self: self._thread_id,
        )
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)

        db = SessionDB(tmp_path / "state.db")
        session_id = "hermes-chat-context-fallback"
        agent = _make_codex_agent(session_id=session_id, session_db=db)

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation(
                "continue",
                conversation_history=[
                    {"role": "user", "content": "Work on RegWatch"},
                    {
                        "role": "assistant",
                        "content": "Final verdict: NOT PRODUCTION-READY",
                    },
                ],
            )

        assert captured["resume_thread_id"] in {None, ""}
        assert "<hermes_conversation_history>" in captured["user_input"]
        assert "Work on RegWatch" in captured["user_input"]
        assert "Final verdict: NOT PRODUCTION-READY" in captured["user_input"]
        assert "<current_user_request>\ncontinue" in captured["user_input"]
        assert (
            db.get_session_model_config_value(
                session_id, "_codex_app_server_thread_id"
            )
            == "thread-new-regwatch"
        )

    def test_codex_app_server_token_usage_updates_session_accounting(self, monkeypatch):
        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                turn_id="turn-usage-1",
                thread_id="thread-usage-1",
                token_usage_last={
                    "totalTokens": 130,
                    "inputTokens": 80,
                    "cachedInputTokens": 20,
                    "outputTokens": 25,
                    "reasoningOutputTokens": 5,
                },
                model_context_window=200000,
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-usage-1"
        )
        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello")

        assert result["api_calls"] == 1
        assert result["prompt_tokens"] == 100
        assert result["completion_tokens"] == 25
        assert result["total_tokens"] == 130
        assert result["input_tokens"] == 80
        assert result["output_tokens"] == 25
        assert result["cache_read_tokens"] == 20
        assert result["cache_write_tokens"] == 0
        assert result["reasoning_tokens"] == 5
        assert result["last_prompt_tokens"] == 100

        assert agent.session_api_calls == 1
        assert agent.session_prompt_tokens == 100
        assert agent.session_completion_tokens == 25
        assert agent.session_total_tokens == 130
        assert agent.session_input_tokens == 80
        assert agent.session_output_tokens == 25
        assert agent.session_cache_read_tokens == 20
        assert agent.session_cache_write_tokens == 0
        assert agent.session_reasoning_tokens == 5
        assert agent.context_compressor.last_prompt_tokens == 100
        assert agent.context_compressor.last_completion_tokens == 25
        assert agent.context_compressor.last_total_tokens == 130
        assert agent.context_compressor.context_length == 200000

    def test_native_codex_compaction_updates_bookkeeping(self, monkeypatch):
        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                turn_id="turn-compact-1",
                thread_id="thread-compact-1",
                compacted=True,
                token_usage_last={
                    "totalTokens": 300_000,
                    "inputTokens": 300_000,
                    "cachedInputTokens": 0,
                    "outputTokens": 0,
                    "reasoningOutputTokens": 0,
                },
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-compact-1"
        )
        events = []
        agent = _make_codex_agent(event_callback=lambda name, payload: events.append((name, payload)))

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert agent.context_compressor.compression_count == 1
        # A compacted turn with real usage is judged against that same real
        # prompt count, exactly like a normal completed compression boundary.
        assert agent.context_compressor.last_prompt_tokens == 300_000
        assert agent.context_compressor.awaiting_real_usage_after_compression is False
        assert agent.context_compressor._ineffective_compression_count == 1
        assert events == [
            (
                "session:compress",
                {
                    "platform": "",
                    "session_id": agent.session_id,
                    "old_session_id": "",
                    "in_place": False,
                    "compression_count": 1,
                    "runtime": "codex_app_server",
                    "thread_id": "thread-compact-1",
                    "turn_id": "turn-compact-1",
                },
            )
        ]

    def test_projected_messages_are_spliced(self, fake_session):
        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello")
        msgs = result["messages"]
        # User message + 3 projected (assistant tool_call + tool + assistant text)
        assert len(msgs) >= 4
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "hello"
        # Last assistant message has the final text
        final = [m for m in msgs if m.get("role") == "assistant"
                 and m.get("content") == "echo: hello"]
        assert final, f"expected final assistant message in {msgs}"

    def test_projected_messages_are_synced_to_external_memory(self, fake_session):
        agent = _make_codex_agent()
        agent._memory_manager = MagicMock()
        agent._memory_manager.build_system_prompt.return_value = ""

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello")

        agent._memory_manager.sync_all.assert_called_once()
        assert agent._memory_manager.sync_all.call_args.kwargs["messages"] == result["messages"]

    def test_nudge_counters_tick(self, fake_session):
        """The skill nudge counter must accumulate tool_iterations across
        turns. The memory nudge counter is gated on memory being configured
        (which we skip via skip_memory=True), so we don't assert on it here —
        a separate test below covers that path explicitly."""
        agent = _make_codex_agent()
        agent._iters_since_skill = 0
        agent._user_turn_count = 0
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("first")
        assert agent._iters_since_skill == 1  # one tool_iteration in fake turn
        # _user_turn_count is incremented by run_conversation pre-loop, not
        # by the codex helper — confirms we delegate that to the standard flow.
        assert agent._user_turn_count == 1
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("second")
        assert agent._iters_since_skill == 2
        assert agent._user_turn_count == 2

    def test_user_message_not_duplicated(self, fake_session):
        """Regression guard: the user message must appear exactly once in
        the messages list. The standard run_conversation pre-loop appends
        it, and the codex helper must NOT append again."""
        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("ping unique 12345")
        user_count = sum(
            1 for m in result["messages"]
            if m.get("role") == "user" and m.get("content") == "ping unique 12345"
        )
        assert user_count == 1, f"user message appeared {user_count}× in {result['messages']}"

    def test_background_review_NOT_invoked_below_threshold(self, fake_session):
        """A single turn shouldn't trigger background review — counters
        haven't reached the nudge interval (default 10)."""
        agent = _make_codex_agent()
        agent._memory_nudge_interval = 10
        agent._skill_nudge_interval = 10
        agent._iters_since_skill = 0
        with patch.object(agent, "_spawn_background_review",
                          return_value=None) as spawn:
            agent.run_conversation("ping")
        # Below threshold → review should NOT fire (was a real bug:
        # the helper was calling _spawn_background_review() with no
        # args after every turn, which would crash with TypeError).
        assert not spawn.called

    def test_background_review_skill_trigger_fires_above_threshold(
        self, monkeypatch
    ):
        """When tool iterations cross the skill nudge interval, the
        background review fires with review_skills=True and the right
        messages_snapshot signature."""
        from agent.transports.codex_app_server_session import (
            CodexAppServerSession, TurnResult,
        )
        # Make the fake session report 10 tool iterations in one turn
        # (matching the default skill threshold).
        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(
                final_text=f"echo: {user_input}",
                projected_messages=[
                    {"role": "assistant", "content": f"echo: {user_input}"},
                ],
                tool_iterations=10,
                turn_id="t1", thread_id="th1",
            )
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "th1"
        )

        agent = _make_codex_agent()
        agent._skill_nudge_interval = 10
        agent._iters_since_skill = 0
        # Make valid_tool_names include 'skill_manage' so the gate passes
        agent.valid_tool_names = set(getattr(agent, "valid_tool_names", set()))
        agent.valid_tool_names.add("skill_manage")

        with patch.object(agent, "_spawn_background_review",
                          return_value=None) as spawn:
            agent.run_conversation("do tool work")

        assert spawn.called, "skill threshold tripped but review didn't fire"
        # Verify the call signature matches what _spawn_background_review
        # actually expects — this is the regression guard for the original
        # bug where the codex path called it with no args at all.
        call = spawn.call_args
        assert "messages_snapshot" in call.kwargs
        assert isinstance(call.kwargs["messages_snapshot"], list)
        assert call.kwargs["review_skills"] is True
        # Counter should be reset after the review fires
        assert agent._iters_since_skill == 0

    def test_background_review_signature_never_breaks(self, fake_session):
        """Even when no trigger fires, the helper must never call
        _spawn_background_review with the wrong signature. Run a turn,
        then run another turn after manually tripping the skill counter
        and confirm the call shape is the kwargs-only form the function
        actually accepts."""
        agent = _make_codex_agent()
        agent._skill_nudge_interval = 1  # very low so any iter trips it
        agent._iters_since_skill = 0
        agent.valid_tool_names = set(getattr(agent, "valid_tool_names", set()))
        agent.valid_tool_names.add("skill_manage")

        with patch.object(agent, "_spawn_background_review",
                          return_value=None) as spawn:
            agent.run_conversation("first")
        # The fake session reports tool_iterations=1, which trips
        # _skill_nudge_interval=1. So review should fire.
        assert spawn.called
        # Critical invariant: positional args must be empty, all real
        # args must be kwargs (matching _spawn_background_review's
        # actual signature).
        call = spawn.call_args
        assert call.args == (), (
            f"expected no positional args, got {call.args!r} — "
            "would crash _spawn_background_review at runtime"
        )
        assert "messages_snapshot" in call.kwargs

    def test_chat_completions_loop_is_not_entered(self, fake_session):
        """The early-return must bypass the regular API call loop entirely.
        We confirm by patching the SDK call and asserting it's never invoked."""
        agent = _make_codex_agent()
        # The chat_completions loop calls self.client.chat.completions.create(...)
        # If our early-return works, that path is dead.
        with patch.object(agent, "client") as client_mock, patch.object(
            agent, "_spawn_background_review", return_value=None
        ):
            agent.run_conversation("hi")
        assert not client_mock.chat.completions.create.called

    def test_gateway_terminal_cwd_seeds_codex_thread_cwd(self, monkeypatch, tmp_path):
        """Gateway sessions set TERMINAL_CWD without stamping agent.session_cwd.
        Codex app-server must still start in that configured workspace instead
        of falling back to the Hermes daemon process cwd."""
        from agent.transports.codex_app_server_session import (
            CodexAppServerSession, TurnResult,
        )

        captured: dict[str, str] = {}

        def fake_init(self, **kwargs):
            captured["cwd"] = kwargs["cwd"]
            self._thread_id = "thread-stub-1"

        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(
                final_text="ok",
                projected_messages=[{"role": "assistant", "content": "ok"}],
                turn_id="turn-stub-1",
                thread_id="thread-stub-1",
            )

        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)

        agent = _make_codex_agent()
        assert not hasattr(agent, "session_cwd")
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("hi")

        assert captured["cwd"] == str(tmp_path)

    def test_read_only_posture_reaches_native_session_without_snapshot(self, monkeypatch):
        captured: dict = {}

        def fake_init(self, **kwargs):
            captured.update(kwargs)
            self._thread_id = "thread-read-only"

        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(
                final_text="inspected",
                projected_messages=[{"role": "assistant", "content": "inspected"}],
                turn_id="turn-read-only",
                thread_id="thread-read-only",
            )

        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: self._thread_id
        )
        agent = _make_codex_agent()
        agent.read_only = True

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("inspect")

        assert result["final_response"] == "inspected"
        assert captured["read_only"] is True

    def _capture_routing_agent(self, monkeypatch):
        """Build a codex agent with a CodexAppServerSession stub that captures
        the request_routing passed at construction time, so we can assert how
        the gateway-context approval routing was resolved."""
        captured: dict = {}

        def fake_init(self, **kwargs):
            captured.update(kwargs)
            self._thread_id = "thread-stub-1"

        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(
                final_text="ok",
                projected_messages=[{"role": "assistant", "content": "ok"}],
                turn_id="turn-stub-1",
                thread_id="thread-stub-1",
            )

        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )
        return captured

    def test_approvals_mode_off_auto_approves_codex_server_requests(
        self, monkeypatch
    ):
        """When the user disables Hermes approvals, codex app-server approval
        requests should not fail closed just because no interactive callback is
        wired (the typical gateway path). Codex's own sandbox permission
        profile remains the filesystem boundary."""
        captured = self._capture_routing_agent(monkeypatch)
        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"approvals": {"mode": "off"}},
        ):
            agent = _make_codex_agent(platform="api_server")
            with patch.object(
                agent, "_spawn_background_review", return_value=None
            ):
                agent.run_conversation("write something")
        routing = captured["request_routing"]
        assert routing.auto_approve_exec is True
        assert routing.auto_approve_apply_patch is True
        assert routing.guard_no_prompt_exec is False
        assert routing.guard_no_prompt_file_changes is False

    def test_command_center_no_prompt_enables_bounded_routing(
        self, monkeypatch
    ):
        captured = self._capture_routing_agent(monkeypatch)
        config = {
            "approvals": {"mode": "guarded_yolo"},
            "codex_runtime": {"no_prompt": {"enabled": True}},
        }
        with patch(
            "hermes_cli.config.load_config_readonly", return_value=config
        ), patch(
            "hermes_cli.config.load_config", return_value=config
        ):
            agent = _make_codex_agent(platform="api_server")
            with patch.object(
                agent, "_spawn_background_review", return_value=None
            ):
                agent.run_conversation("write something")
        routing = captured["request_routing"]
        assert routing.auto_approve_exec is True
        assert routing.auto_approve_apply_patch is True
        assert routing.guard_no_prompt_exec is True
        assert routing.guard_no_prompt_file_changes is True

    def test_no_prompt_flag_does_not_change_non_api_codex_sessions(
        self, monkeypatch
    ):
        captured = self._capture_routing_agent(monkeypatch)
        config = {
            "approvals": {"mode": "guarded_yolo"},
            "codex_runtime": {"no_prompt": {"enabled": True}},
        }
        with patch(
            "hermes_cli.config.load_config_readonly", return_value=config
        ), patch(
            "hermes_cli.config.load_config", return_value=config
        ):
            agent = _make_codex_agent(platform="cli")
            with patch.object(
                agent, "_spawn_background_review", return_value=None
            ):
                agent.run_conversation("write something")
        routing = captured["request_routing"]
        assert routing.auto_approve_exec is False
        assert routing.auto_approve_apply_patch is False
        assert routing.guard_no_prompt_exec is False
        assert routing.guard_no_prompt_file_changes is False

    def test_yaml_boolean_false_approval_mode_also_auto_approves(
        self, monkeypatch
    ):
        """YAML 1.1 parses unquoted `off` as False; match the normal approval
        subsystem's compatibility behavior for codex app-server routing too."""
        captured = self._capture_routing_agent(monkeypatch)
        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"approvals": {"mode": False}},
        ):
            agent = _make_codex_agent()
            with patch.object(
                agent, "_spawn_background_review", return_value=None
            ):
                agent.run_conversation("write something")
        routing = captured["request_routing"]
        assert routing.auto_approve_exec is True
        assert routing.auto_approve_apply_patch is True

    def test_manual_approvals_keep_codex_server_requests_fail_closed(
        self, monkeypatch
    ):
        """Default (manual) approvals must preserve the fail-closed behavior —
        this fix is a no-op for users who haven't opted out."""
        captured = self._capture_routing_agent(monkeypatch)
        with patch(
            "hermes_cli.config.load_config",
            return_value={"approvals": {"mode": "manual"}},
        ):
            agent = _make_codex_agent()
            with patch.object(
                agent, "_spawn_background_review", return_value=None
            ):
                agent.run_conversation("write something")
        routing = captured["request_routing"]
        assert routing.auto_approve_exec is False
        assert routing.auto_approve_apply_patch is False
        from tools.approval import request_codex_approval

        assert captured["approval_callback"] is request_codex_approval

    def test_frozen_yolo_env_auto_approves_codex_server_requests(
        self, monkeypatch
    ):
        """--yolo / HERMES_YOLO_MODE (frozen into _YOLO_MODE_FROZEN at import
        time — a prompt-injection-safe process-scoped bypass) should flow
        through to codex app-server routing so gateway/cron contexts do not
        fail closed when the user launched with yolo mode."""
        import tools.approval as _approval

        captured = self._capture_routing_agent(monkeypatch)
        monkeypatch.setattr(_approval, "_YOLO_MODE_FROZEN", True)
        with patch(
            "hermes_cli.config.load_config",
            return_value={"approvals": {"mode": "manual"}},
        ):
            agent = _make_codex_agent()
            with patch.object(
                agent, "_spawn_background_review", return_value=None
            ):
                agent.run_conversation("write something")
        routing = captured["request_routing"]
        assert routing.auto_approve_exec is True
        assert routing.auto_approve_apply_patch is True

    def test_session_yolo_auto_approves_codex_server_requests(
        self, monkeypatch
    ):
        """The /yolo session toggle should be honored at Codex session creation
        time, independent of the startup-time approvals config."""
        captured = self._capture_routing_agent(monkeypatch)
        with patch(
            "hermes_cli.config.load_config",
            return_value={"approvals": {"mode": "manual"}},
        ):
            agent = _make_codex_agent()
            with patch(
                "tools.approval.is_approval_bypass_active_for_session",
                return_value=True,
            ), patch.object(
                agent, "_spawn_background_review", return_value=None
            ):
                agent.run_conversation("write something")
        routing = captured["request_routing"]
        assert routing.auto_approve_exec is True
        assert routing.auto_approve_apply_patch is True


class TestReviewForkNativeCredentials:
    """Automatic HTTP reviews cannot inherit native child-process credentials."""

    def test_codex_app_server_parent_skips_automatic_review(self):
        agent = _make_codex_agent()
        agent._memory_store = MagicMock()
        agent._memory_enabled = True
        agent._user_profile_enabled = True
        # Even with reviewable memory, native credentials remain in the child.
        # The main turn must never spawn an HTTP fork with placeholder auth.
        with patch("agent.background_review.spawn_background_review_thread") as spawn:
            agent._spawn_background_review(
                messages_snapshot=[{"role": "user", "content": "x"}],
                review_memory=True,
                review_skills=False,
            )
        spawn.assert_not_called()

class TestErrorHandling:
    def test_session_exception_returns_partial_with_error(self, monkeypatch):
        def boom_run_turn(self, user_input, **kwargs):
            raise RuntimeError("subprocess died")

        monkeypatch.setattr(CodexAppServerSession, "ensure_started",
                            lambda self: "t1")
        monkeypatch.setattr(CodexAppServerSession, "run_turn", boom_run_turn)

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hi")
        assert result["completed"] is False
        assert result["partial"] is True
        assert "subprocess died" in result["error"]
        assert "codex-runtime auto" in result["final_response"]

    def test_interrupted_turn_marked_partial(self, monkeypatch):
        def interrupted_turn(self, user_input, **kwargs):
            return TurnResult(
                final_text="",
                projected_messages=[],
                tool_iterations=0,
                interrupted=True,
                error="user interrupted",
                turn_id="t",
                thread_id="th",
            )
        monkeypatch.setattr(CodexAppServerSession, "ensure_started",
                            lambda self: "th")
        monkeypatch.setattr(CodexAppServerSession, "run_turn", interrupted_turn)

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hi")
        assert result["completed"] is False
        assert result["partial"] is True
        assert result["error"] == "user interrupted"


class TestSessionRetirementOnRunAgent:
    """run_agent.py side: when run_turn returns should_retire=True, the
    AIAgent must close + null _codex_session so the next turn respawns."""

    def test_should_retire_drops_session(self, monkeypatch):
        closes = {"count": 0}

        def fake_run_turn(self, user_input, **kwargs):
            return TurnResult(
                final_text="",
                projected_messages=[],
                tool_iterations=0,
                interrupted=True,
                error="turn timed out after 600.0s",
                turn_id="tu1",
                thread_id="th1",
                should_retire=True,
            )

        def fake_close(self):
            closes["count"] += 1

        monkeypatch.setattr(CodexAppServerSession, "ensure_started",
                            lambda self: "th1")
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(CodexAppServerSession, "close", fake_close)

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hi")

        # The session was closed and cleared
        assert closes["count"] == 1
        assert getattr(agent, "_codex_session", "MISSING") is None
        # Partial result was still returned (caller still sees the error)
        assert result["partial"] is True
        assert result["error"] == "turn timed out after 600.0s"

    def test_normal_turn_keeps_session(self, fake_session):
        """fake_session fixture returns should_retire=False (default).
        The session must stay attached for the next turn to reuse."""
        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("hi")
        # Session was lazily created and still attached.
        assert getattr(agent, "_codex_session", None) is not None

    def test_exception_path_also_drops_session(self, monkeypatch):
        """Even if run_turn raises (not just sets should_retire), we must
        drop the session — a thrown exception is the strongest possible
        signal the process is dead."""
        closes = {"count": 0}

        def boom_run_turn(self, user_input, **kwargs):
            raise RuntimeError("codex segfaulted")

        def fake_close(self):
            closes["count"] += 1

        monkeypatch.setattr(CodexAppServerSession, "ensure_started",
                            lambda self: "th1")
        monkeypatch.setattr(CodexAppServerSession, "run_turn", boom_run_turn)
        monkeypatch.setattr(CodexAppServerSession, "close", fake_close)

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hi")

        assert closes["count"] == 1
        assert agent._codex_session is None
        assert result["completed"] is False
        assert "codex segfaulted" in result["error"]


class TestCodexToolProgressBridge:
    """#38835 / #33200: Codex app-server item notifications must surface as
    Hermes tool-progress so gateways show verbose breadcrumbs on this route.
    The original item/started-only mapper was superseded by the full event
    bridge (make_codex_app_server_event_bridge); these tests pin the same
    mapping contract against the bridge helpers."""

    def test_mapper_command_execution(self):
        from agent.codex_runtime import (
            _codex_item_to_args,
            _codex_item_to_preview,
            _codex_item_to_tool_name,
        )
        item = {"type": "commandExecution", "command": "ls -la", "cwd": "/tmp"}
        assert _codex_item_to_tool_name(item) == "exec_command"
        assert _codex_item_to_preview(item) == "ls -la"
        assert _codex_item_to_args(item) == {"command": "ls -la", "cwd": "/tmp"}

    def test_mapper_file_change(self):
        from agent.codex_runtime import (
            _codex_item_to_preview,
            _codex_item_to_tool_name,
        )
        item = {
            "type": "fileChange",
            "changes": [{"path": "a.py"}, {"path": "b.py"}],
        }
        assert _codex_item_to_tool_name(item) == "apply_patch"
        assert _codex_item_to_preview(item) == "a.py, b.py"

    def test_mapper_mcp_and_dynamic_tool_calls(self):
        from agent.codex_runtime import (
            _codex_item_to_args,
            _codex_item_to_tool_name,
        )
        mcp = {"type": "mcpToolCall", "server": "fs", "tool": "read", "arguments": {"p": 1}}
        assert _codex_item_to_tool_name(mcp) == "mcp.fs.read"
        assert _codex_item_to_args(mcp) == {"p": 1}

        dyn = {"type": "dynamicToolCall", "tool": "web_search", "arguments": {"q": "x"}}
        assert _codex_item_to_tool_name(dyn) == "web_search"

    def test_bridge_ignores_non_tool_items_and_other_methods(self):
        from agent.codex_runtime import make_codex_app_server_event_bridge
        events = []
        agent = SimpleNamespace(
            tool_progress_callback=lambda *a, **kw: events.append(a),
            _fire_stream_delta=None,
            _fire_reasoning_delta=None,
            _emit_interim_assistant_message=None,
        )
        on_event = make_codex_app_server_event_bridge(agent)
        # agentMessage started items are not tool-shaped
        on_event({"method": "item/started", "params": {
            "item": {"type": "agentMessage", "text": "hi"}}})
        # malformed / empty notes
        on_event({"method": "item/completed", "params": {}})
        on_event({})
        assert events == []

    def test_session_wired_with_on_event_that_fires_tool_progress(self, monkeypatch):
        """The session is constructed with an on_event hook that, when fed an
        item/started note, calls the agent's tool_progress_callback."""
        captured_init = {}
        events = []

        def fake_init(self, **kwargs):
            captured_init.update(kwargs)
            # minimal attrs so the rest of run_turn stubs work
            self._client = None

        def fake_run_turn(self, user_input, **kwargs):
            # Exercise the wired on_event hook with a real item/started note.
            on_event = captured_init.get("on_event")
            if on_event:
                on_event({"method": "item/started", "params": {"item": {
                    "type": "commandExecution", "command": "pytest", "cwd": "/repo"}}})
            return TurnResult(final_text="done", projected_messages=[
                {"role": "assistant", "content": "done"}], turn_id="t1", thread_id="th1")

        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(CodexAppServerSession, "ensure_started", lambda self: "th1")
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)

        agent = _make_codex_agent()
        agent.tool_progress_callback = lambda kind, name, preview, args, **kwargs: events.append(
            (kind, name, preview))
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("run the tests")

        assert "on_event" in captured_init and captured_init["on_event"] is not None
        assert ("tool.started", "exec_command", "pytest") in events


class TestUltracodeTurns:
    """Ultracode rides the Codex lane as effort plus a per-turn note (2026-09-23)."""

    def _patch(self, monkeypatch, captured):
        def fake_init(self, **kwargs):
            captured.setdefault("inits", []).append(kwargs)
            self._thread_id = "thread-uc"
            self._resumed_existing_thread = False

        def fake_run_turn(self, user_input, **kwargs):
            captured.setdefault("inputs", []).append(user_input)
            return TurnResult(final_text="done", projected_messages=[{"role": "assistant", "content": "done"}],
                              turn_id="turn-uc", thread_id=self._thread_id)

        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(CodexAppServerSession, "ensure_started", lambda self: self._thread_id)
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)

    def test_an_ultracode_turn_carries_the_note_and_the_flag(self, monkeypatch):
        from agent.codex_runtime import CODEX_ULTRACODE_NOTE

        captured: dict = {}
        self._patch(monkeypatch, captured)
        agent = _make_codex_agent(reasoning_config={"enabled": True, "effort": "max", "ultracode": True})
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("audit the sampler")

        assert captured["inits"][0]["ultracode"] is True
        assert captured["inits"][0]["effort"] == "max"
        assert captured["inputs"][0].endswith(CODEX_ULTRACODE_NOTE)
        assert "spawn_agent" in CODEX_ULTRACODE_NOTE and "wait_agent" in CODEX_ULTRACODE_NOTE

    def test_without_ultracode_there_is_no_note(self, monkeypatch):
        from agent.codex_runtime import CODEX_ULTRACODE_NOTE

        captured: dict = {}
        self._patch(monkeypatch, captured)
        agent = _make_codex_agent(reasoning_config={"enabled": True, "effort": "high"})
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("audit the sampler")

        assert captured["inits"][0]["ultracode"] is False
        assert CODEX_ULTRACODE_NOTE not in captured["inputs"][0]
