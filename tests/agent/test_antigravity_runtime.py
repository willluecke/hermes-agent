"""Gemini on the Google Antigravity subscription (``agy``) as a Hermes runtime.

Hermes Chat's ``antigravity::gemini-4-hydrogen`` hands the whole turn to the
signed-in ``agy`` CLI: one print-mode process per turn, the prompt on stdin
as stream-json, the conversation id kept so the next turn continues it.
These tests drive the runtime against a fake ``agy`` that records what it was
given and replays a scripted event stream.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import antigravity_runtime as agr


# ── Fake agy ────────────────────────────────────────────────────────────────

FAKE_AGY = textwrap.dedent(
    """\
    #!{python}
    import json, os, sys, time, uuid
    log_dir = {log_dir!r}
    argv = sys.argv[1:]
    line = sys.stdin.readline()
    calls = sorted(os.listdir(log_dir))
    index = len([c for c in calls if c.startswith("call-")])
    record = {{"argv": argv, "stdin": json.loads(line) if line.strip() else None,
               "env_keys": sorted(os.environ), "cwd": os.getcwd()}}
    with open(os.path.join(log_dir, f"call-{{index:02d}}.json"), "w") as fh:
        json.dump(record, fh)
    script_path = os.path.join(log_dir, f"script-{{index:02d}}.json")
    if not os.path.exists(script_path):
        script_path = os.path.join(log_dir, "script.json")
    script = json.load(open(script_path))
    conv = next((a.split("=", 1)[1] for a in argv if a.startswith("--conversation=")), None)
    if conv and script.get("missing_conversation"):
        print(json.dumps({{"event": "result", "result": {{"conversation_id": conv,
              "status": "ERROR", "error": f'conversation "{{conv}}" not found'}}}}), flush=True)
        sys.stderr.write(f'error: conversation "{{conv}}" not found\\n')
        sys.exit(1)
    conv = conv or script.get("new_id", "conv-" + uuid.uuid4().hex[:8])
    print(json.dumps({{"event": "init", "conversation_id": conv, "init": {{"model": "m"}}}}), flush=True)
    for event in script.get("events", []):
        if event == "SLEEP":
            time.sleep(60)
            continue
        step = dict(event)
        step["conversation_id"] = conv
        print(json.dumps({{"event": "step_update", "step_update": step}}), flush=True)
    result = {{"conversation_id": conv, "status": script.get("status", "SUCCESS"),
               "response": script.get("response", ""), "usage": {{"input_tokens": 10,
               "output_tokens": 3, "thinking_tokens": 2}}}}
    if script.get("error"):
        result["error"] = script["error"]
    print(json.dumps({{"event": "result", "result": result}}), flush=True)
    sys.exit(0 if result["status"] == "SUCCESS" else 1)
    """
)


@pytest.fixture
def fake_agy(tmp_path, monkeypatch):
    log_dir = tmp_path / "agy-log"
    log_dir.mkdir()
    binary = tmp_path / "agy"
    binary.write_text(FAKE_AGY.format(python=sys.executable, log_dir=str(log_dir)))
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("HERMES_ANTIGRAVITY_BIN", str(binary))

    def script(index=None, **body):
        name = "script.json" if index is None else f"script-{index:02d}.json"
        (log_dir / name).write_text(json.dumps(body))

    def calls():
        return [json.loads(p.read_text()) for p in sorted(log_dir.glob("call-*.json"))]

    return SimpleNamespace(script=script, calls=calls, dir=log_dir)


def _agent(tmp_path, **overrides):
    events = []
    interim = []
    streamed = []
    agent = SimpleNamespace(
        session_cwd=str(tmp_path),
        model="gemini-4-hydrogen",
        reasoning_config={"enabled": True, "effort": "medium"},
        read_only=False,
        _session_db=None,
        session_id="hermes-chat-test",
        show_commentary=True,
        tool_progress_callback=lambda event, name, preview, args, **kw: events.append(
            (event, name, preview, args, kw)
        ),
        _emit_interim_assistant_message=lambda message: interim.append(message["content"]),
        _fire_stream_delta=lambda text: streamed.append(text),
        _interrupt_requested=False,
        clear_interrupt=lambda: None,
    )
    for key, value in overrides.items():
        setattr(agent, key, value)
    agent.events, agent.interim, agent.streamed = events, interim, streamed
    return agent


def _run(agent, messages, text):
    messages = list(messages) + [{"role": "user", "content": text}]
    return agr.run_antigravity_turn(
        agent, user_message=text, original_user_message=text, messages=messages
    )


def _flag(argv, name):
    return next((a.split("=", 1)[1] for a in argv if a.startswith(f"{name}=")), None)


# ── Model, arguments, environment ───────────────────────────────────────────


@pytest.mark.parametrize(
    "model, config, expected",
    [
        ("gemini-4-hydrogen", None, "gemini-4-hydrogen-high"),
        ("gemini-4-hydrogen", {"effort": "low"}, "gemini-4-hydrogen-low"),
        ("gemini-4-hydrogen", {"effort": "minimal"}, "gemini-4-hydrogen-low"),
        ("gemini-4-hydrogen", {"effort": "max"}, "gemini-4-hydrogen-xhigh"),
        ("gemini-4-hydrogen", {"ultracode": True}, "gemini-4-hydrogen-xhigh"),
        ("gemini-4-hydrogen", {"enabled": False}, "gemini-4-hydrogen-low"),
        ("gemini-4-hydrogen-medium", {"effort": "xhigh"}, "gemini-4-hydrogen-medium"),
        ("", None, "gemini-4-hydrogen-high"),
        ("gemini-4-neon", {"effort": "xhigh"}, "gemini-4-neon-xhigh"),
        ("gemini-4-carbon", {"effort": "xhigh"}, "gemini-4-carbon-high"),
        ("gemini-4-carbon", {"ultracode": True}, "gemini-4-carbon-high"),
        ("gemini-4-carbon", {"effort": "medium"}, "gemini-4-carbon-medium"),
    ],
)
def test_effort_becomes_the_model_suffix(model, config, expected):
    assert agr.antigravity_model(model, config) == expected


def test_args_read_the_prompt_from_stdin_and_resume_by_id():
    fresh = agr.antigravity_args(model="gemini-4-hydrogen-high", command="agy")
    assert fresh[0] == "agy"
    assert fresh[-1] == "--print="  # -p takes a value; empty means stdin
    assert "--input-format=stream-json" in fresh and "--output-format=stream-json" in fresh
    assert "--dangerously-skip-permissions" in fresh
    assert not any(a.startswith("--conversation") for a in fresh)
    resumed = agr.antigravity_args(model="m", conversation_id="abc", command="agy")
    assert "--conversation=abc" in resumed


def test_child_env_has_no_metered_google_route(monkeypatch):
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_PROJECT",
                "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_APPLICATION_CREDENTIALS",
                "OPENAI_API_KEY", "SOME_SERVICE_TOKEN"):
        monkeypatch.setenv(key, "x")
    env = agr.antigravity_env()
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_PROJECT",
                "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_APPLICATION_CREDENTIALS",
                "OPENAI_API_KEY", "SOME_SERVICE_TOKEN"):
        assert key not in env
    assert env.get("HOME")  # agy finds its OAuth login under ~/.gemini


def test_provider_resolves_to_the_cli_lane():
    from hermes_cli.runtime_provider import _VALID_API_MODES, resolve_runtime_provider

    runtime = resolve_runtime_provider(requested="antigravity")
    assert runtime["provider"] == "antigravity"
    assert runtime["api_mode"] == "antigravity_cli"
    assert "antigravity_cli" in _VALID_API_MODES


# ── Turns ───────────────────────────────────────────────────────────────────


def test_first_turn_starts_a_conversation_and_the_next_continues_it(tmp_path, fake_agy):
    fake_agy.script(new_id="conv-1", response="first answer")
    agent = _agent(tmp_path)
    first = _run(agent, [], "hello there")
    assert first["completed"] and first["final_response"] == "first answer"
    assert agent.streamed == ["first answer"]
    assert first["messages"][-1]["role"] == "assistant"
    assert first["messages"][-1]["content"] == "first answer"

    call = fake_agy.calls()[0]
    assert _flag(call["argv"], "--model") == "gemini-4-hydrogen-medium"
    assert _flag(call["argv"], "--conversation") is None
    prompt = call["stdin"]["message"]["content"]
    assert call["stdin"]["event"] == "user"
    assert prompt.startswith(agr.RUNTIME_NOTE)
    assert prompt.endswith("hello there")
    assert call["cwd"] == str(tmp_path.resolve())

    fake_agy.script(response="second answer")
    second = _run(agent, first["messages"], "and again")
    assert second["final_response"] == "second answer"
    call = fake_agy.calls()[1]
    assert _flag(call["argv"], "--conversation") == "conv-1"
    assert call["stdin"]["message"]["content"] == "and again"
    assert agent._antigravity_resume_state["conversation_id"] == "conv-1"
    assert not [e for e in agent.events if e[0] == "session.continuity"]


def test_a_chat_that_began_on_another_model_is_handed_its_transcript(tmp_path, fake_agy):
    fake_agy.script(new_id="conv-2", response="ok")
    agent = _agent(tmp_path)
    history = [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer from Claude"},
    ]
    _run(agent, history, "follow-up")
    prompt = fake_agy.calls()[0]["stdin"]["message"]["content"]
    assert "Transcript:" in prompt
    assert "Will: earlier question" in prompt
    assert "Assistant: earlier answer from Claude" in prompt
    assert prompt.endswith("Current request:\nfollow-up")
    rows = [e for e in agent.events if e[0] == "session.continuity"]
    assert len(rows) == 1 and rows[0][4]["mode"] == "rebuilt"
    assert rows[0][4]["carried"] == 2


def test_messages_added_elsewhere_are_passed_as_a_delta(tmp_path, fake_agy):
    fake_agy.script(new_id="conv-3", response="one")
    agent = _agent(tmp_path)
    first = _run(agent, [], "q1")
    history = first["messages"] + [
        {"role": "user", "content": "asked on another model"},
        {"role": "assistant", "content": "answered elsewhere"},
    ]
    fake_agy.script(response="two")
    _run(agent, history, "q2")
    call = fake_agy.calls()[1]
    assert _flag(call["argv"], "--conversation") == "conv-3"
    prompt = call["stdin"]["message"]["content"]
    assert prompt.startswith(agr.DELTA_LEAD)
    assert "answered elsewhere" in prompt and "Will: q1" not in prompt
    modes = [e[4]["mode"] for e in agent.events if e[0] == "session.continuity"]
    assert modes == ["caught_up"]


def test_a_lost_conversation_is_rebuilt_from_the_transcript(tmp_path, fake_agy):
    fake_agy.script(new_id="conv-4", response="one")
    agent = _agent(tmp_path)
    first = _run(agent, [], "q1")
    fake_agy.script(missing_conversation=True, new_id="conv-5", response="rebuilt answer")
    second = _run(agent, first["messages"], "q2")
    assert second["final_response"] == "rebuilt answer" and second["error"] is None
    calls = fake_agy.calls()
    assert _flag(calls[1]["argv"], "--conversation") == "conv-4"
    assert _flag(calls[2]["argv"], "--conversation") is None
    assert "Will: q1" in calls[2]["stdin"]["message"]["content"]
    assert agent._antigravity_resume_state["conversation_id"] == "conv-5"


def test_tool_steps_become_tool_rows_and_earlier_text_is_commentary(tmp_path, fake_agy):
    target = tmp_path / "notes.txt"
    target.write_text("alpha\nbeta\n")
    fake_agy.script(
        new_id="conv-6",
        response="Done.",
        events=[
            {"step_index": 0, "state": "DONE", "step_type": "user_input"},
            {"step_index": 1, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Let me "},
            {"step_index": 1, "state": "DONE", "step_type": "agent_response", "text_delta": "look."},
            {"step_index": 2, "state": "ACTIVE", "step_type": "tool", "tool_name": "run_command",
             "tool_info": {"name": "run_command", "parameters": {"CommandLine": "ls"}}},
            {"step_index": 2, "state": "DONE", "step_type": "tool", "tool_name": "run_command",
             "tool_info": {"name": "run_command", "parameters": {"CommandLine": "ls"},
                           "output": "Command exited with code 0.\nnotes.txt"}},
            {"step_index": 3, "state": "DONE", "step_type": "agent_response", "text_delta": "Done."},
        ],
    )
    agent = _agent(tmp_path)
    result = _run(agent, [], "list it")
    assert result["final_response"] == "Done."
    assert agent.interim == ["Let me look."]
    started = [e for e in agent.events if e[0] == "tool.started"]
    completed = [e for e in agent.events if e[0] == "tool.completed"]
    assert started[0][1] == "exec_command" and started[0][2] == "ls"
    assert started[0][3]["command"] == "ls"
    assert "notes.txt" in completed[0][4]["result"]
    assert started[0][4]["tool_call_id"] == completed[0][4]["tool_call_id"]


def test_file_edits_report_a_diff(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("alpha\nbeta\n")
    events = []
    agent = SimpleNamespace(
        tool_progress_callback=lambda event, name, preview, args, **kw: events.append((event, name, kw)),
    )
    bridge = agr.make_antigravity_event_bridge(agent, cwd=str(tmp_path))
    step = {"conversation_id": "c", "step_index": 4, "step_type": "tool", "tool_name": "edit_file",
            "tool_info": {"name": "edit_file", "parameters": {"Path": str(target)}}}
    bridge({"event": "step_update", "step_update": {**step, "state": "ACTIVE"}})
    target.write_text("alpha\nBETA\n")
    bridge({"event": "step_update", "step_update": {**step, "state": "DONE"}})
    done = [e for e in events if e[0] == "tool.completed"][0]
    assert done[1] == "patch"
    assert done[2]["lines_added"] == 1 and done[2]["lines_removed"] == 1
    assert "-beta" in done[2]["diff"] and "+BETA" in done[2]["diff"]


def test_quota_errors_are_rate_limits(tmp_path, fake_agy):
    fake_agy.script(status="ERROR", error="RESOURCE_EXHAUSTED: weekly limit reached")
    agent = _agent(tmp_path)
    result = _run(agent, [], "hi")
    assert not result["completed"]
    assert result["error_code"] == agr.ANTIGRAVITY_USAGE_LIMIT_ERROR_CODE
    assert result["failure_reason"] == "rate_limit"
    assert "agy usage" in result["error"]


def test_a_stop_ends_the_cli_promptly(tmp_path, fake_agy):
    fake_agy.script(new_id="conv-7", events=["SLEEP"])
    agent = _agent(tmp_path)
    outcome = {}

    def run():
        outcome["result"] = _run(agent, [], "long job")

    worker = threading.Thread(target=run)
    worker.start()
    deadline = time.monotonic() + 10
    while getattr(agent, "_antigravity_turn", None) is None and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)
    agent._interrupt_requested = True
    agent._antigravity_turn.request_interrupt()
    worker.join(timeout=15)
    assert not worker.is_alive()
    result = outcome["result"]
    assert result["interrupted"] and not result["completed"]
    # The conversation was named before the stop, so the next turn continues it.
    assert agent._antigravity_resume_state["conversation_id"] == "conv-7"


def test_missing_cli_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_ANTIGRAVITY_BIN", str(tmp_path / "no-such-agy"))
    agent = _agent(tmp_path)
    result = _run(agent, [], "hi")
    assert not result["completed"]
    assert "not installed" in result["error"]


# ── How much of the chat a new conversation is handed (agent.handoff_pack) ──


def _long_history(pairs=12):
    rows = []
    for number in range(1, pairs + 1):
        rows += [{"role": "user", "content": f"question {number}"},
                 {"role": "assistant", "content": f"answer {number}"}]
    return rows


def test_joining_a_long_chat_hands_over_recent_work_and_a_file(tmp_path, fake_agy):
    fake_agy.script(new_id="conv-h1", response="ok")
    agent = _agent(tmp_path, _handoff_choice={"mode": "recent"})
    _run(agent, _long_history(), "now on Gemini")
    prompt = fake_agy.calls()[0]["stdin"]["message"]["content"]
    assert "question 8" in prompt and "question 7" not in prompt
    assert "14 earlier messages" in prompt and "/handoffs/" in prompt
    rows = [e for e in agent.events if e[0] == "session.continuity"]
    assert "of recent work" in rows[0][2]


def test_continue_from_here_starts_a_new_gemini_conversation(tmp_path, fake_agy):
    fake_agy.script(new_id="conv-h2", response="one")
    agent = _agent(tmp_path)
    first = _run(agent, [], "first topic")
    history = first["messages"] + [{"role": "user", "content": "second topic"},
                                   {"role": "assistant", "content": "about the second"}]
    agent._handoff_choice = {"mode": "from", "text": "second topic", "role": "user"}
    fake_agy.script(new_id="conv-h3", response="two")
    _run(agent, history, "carry on")
    call = fake_agy.calls()[1]
    assert _flag(call["argv"], "--conversation") is None
    prompt = call["stdin"]["message"]["content"]
    assert "second topic" in prompt and "first topic" not in prompt
    assert agent._antigravity_resume_state["conversation_id"] == "conv-h3"
