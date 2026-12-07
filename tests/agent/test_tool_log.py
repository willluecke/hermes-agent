"""The compact tool log behind handoff transcript files (agent.tool_log).

Will, 2026-12-07: keep tool calls out of what a model is handed, but put a
compact log of them in the transcript file it can open. Every lane's calls
pass through the run's event callback, which records them per session; turns
from before the log existed fall back to the tool rows stored in the
transcript (native and Codex turns).
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import handoff_pack as hp
from agent import tool_log as tl


def _records(session):
    return [json.loads(line) for line in tl.tool_log_path(session).read_text().splitlines()]


# ── Recorder ────────────────────────────────────────────────────────────────


def test_a_start_and_its_completion_become_one_record():
    recorder = tl.ToolLogRecorder("hermes-chat-log1", "Run the tests please", run_id="run_1")
    recorder.observe("tool.started", "exec_command", "npm test", {"command": "npm test"}, tool_call_id="c1")
    recorder.observe("tool.completed", "exec_command", None, None, tool_call_id="c1", result="604 passed", is_error=False)
    record, = _records("hermes-chat-log1")
    assert record["tool"] == "exec_command" and record["input"] == "npm test"
    assert record["output"] == "604 passed" and record["error"] is False
    assert record["turn"] == "Run the tests please" and record["run_id"] == "run_1"


def test_calls_without_ids_pair_by_tool_name_in_order():
    recorder = tl.ToolLogRecorder("hermes-chat-log2", "turn")
    recorder.observe("tool.started", "read_file", "a.py", None)
    recorder.observe("tool.started", "read_file", "b.py", None)
    recorder.observe("tool.completed", "read_file", None, None, result="A")
    recorder.observe("tool.completed", "read_file", None, None, result="B", is_error=True)
    first, second = _records("hermes-chat-log2")
    assert (first["input"], first["output"]) == ("a.py", "A")
    assert (second["input"], second["output"], second["error"]) == ("b.py", "B", True)


def test_input_and_output_are_cut_and_redacted():
    recorder = tl.ToolLogRecorder("hermes-chat-log3", "turn")
    secret = "export OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"
    recorder.observe("tool.started", "exec_command", secret + " " + "x" * 500, None, tool_call_id="c")
    recorder.observe("tool.completed", "exec_command", None, None, tool_call_id="c", result="y" * 5000)
    record, = _records("hermes-chat-log3")
    assert "sk-proj-abcdef" not in record["input"]
    assert record["input"].startswith("export OPENAI_API_KEY=***")
    assert len(record["input"].split(" … [")[0]) <= tl.INPUT_MAX
    assert record["output"].startswith("y" * tl.OUTPUT_MAX) and "4,400 characters cut" in record["output"]


def test_the_log_file_is_private():
    recorder = tl.ToolLogRecorder("hermes-chat-log4", "turn")
    recorder.observe("tool.completed", "web_search", None, None, result="r")
    mode = stat.S_IMODE(os.stat(tl.tool_log_path("hermes-chat-log4")).st_mode)
    assert mode == 0o600


def test_the_wrapper_passes_every_event_through_and_records_tools():
    seen = []
    callback = lambda *args, **kwargs: seen.append((args, kwargs))
    wrapped = tl.wrap_event_callback(callback, session_id="hermes-chat-log5", turn_text="hello", run_id="r")
    wrapped("tool.started", "exec_command", "ls", {}, tool_call_id="c")
    wrapped("tool.completed", "exec_command", None, None, tool_call_id="c", result="a.txt")
    wrapped("reasoning.available", "", "thinking", None)
    assert len(seen) == 3 and seen[1][1]["result"] == "a.txt"
    assert len(_records("hermes-chat-log5")) == 1
    assert tl.wrap_event_callback(callback, session_id=None, turn_text="x") is callback


def test_read_turns_groups_calls_by_run():
    for run, turn in (("r1", "first"), ("r2", "second")):
        recorder = tl.ToolLogRecorder("hermes-chat-log6", turn, run_id=run)
        for index in range(2):
            recorder.observe("tool.completed", "t", None, None, result=f"{turn}{index}")
    turns = tl.read_turns("hermes-chat-log6")
    assert [t["turn"] for t in turns] == ["first", "second"]
    assert [len(t["calls"]) for t in turns] == [2, 2]


# ── The transcript file ─────────────────────────────────────────────────────


def _chat(pairs):
    rows = []
    for number in range(1, pairs + 1):
        rows += [{"role": "user", "content": f"question {number}"},
                 {"role": "assistant", "content": f"answer {number}"}]
    return rows


def test_recorded_calls_sit_under_their_turn():
    recorded = [{"turn": "question 2", "calls": [{"tool": "exec_command", "input": "git log -1", "output": "abc123 fix", "error": False}]}]
    lines = hp.render_transcript([], _chat(3), recorded)
    text = "\n".join(lines)
    turn_two = text.index("question 2")
    log = text.index("Tools used in this turn")
    assert turn_two < log < text.index("answer 2") < text.index("question 3")
    assert "- exec_command: git log -1" in text and "→ abc123 fix" in text
    assert text.count("Tools used in this turn") == 1


def test_older_turns_fall_back_to_the_stored_tool_rows():
    messages = [
        {"role": "user", "content": "question 1"},
        {"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "print('hi')"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "question 2"},
        {"role": "assistant", "content": "", "tool_calls": json.dumps([
            {"id": "t2", "type": "function", "function": {"name": "exec_command", "arguments": "{\"command\": \"ls\"}"}}])},
        {"role": "tool", "tool_call_id": "t2", "content": "stale raw output"},
        {"role": "assistant", "content": "answer 2"},
    ]
    recorded = [{"turn": "question 2", "calls": [{"tool": "exec_command", "input": "ls", "output": "recorded output", "error": False}]}]
    text = "\n".join(hp.render_transcript([], messages, recorded))
    assert "- read_file: {\"path\": \"a.py\"}" in text and "→ print('hi')" in text
    assert "recorded output" in text and "stale raw output" not in text, "a recorded turn wins over its raw rows"
    assert "Let me look." in text, "narration stays in the file"


def test_a_recent_handoff_file_carries_the_tool_log_but_the_prompt_does_not(tmp_path):
    session = "hermes-chat-log7"
    recorder = tl.ToolLogRecorder(session, "question 2", run_id="r")
    recorder.observe("tool.started", "exec_command", "cat secret-notes.txt", None, tool_call_id="c")
    recorder.observe("tool.completed", "exec_command", None, None, tool_call_id="c", result="TOOL-ONLY-OUTPUT")
    agent = SimpleNamespace(session_id=session, _handoff_choice={"mode": "recent"})
    messages = _chat(12)
    entries = [(m["role"], m["content"]) for m in messages]
    pack = hp.pack_entries(agent, entries, messages=messages)
    assert all("TOOL-ONLY-OUTPUT" not in text for _, text in pack.entries)
    assert "TOOL-ONLY-OUTPUT" not in hp.pack_note(pack)
    saved = Path(pack.transcript_path).read_text()
    assert "TOOL-ONLY-OUTPUT" in saved and saved.index("question 2") < saved.index("TOOL-ONLY-OUTPUT") < saved.index("answer 2")
    assert "compact log of the tools" in hp.pack_note(pack)


@pytest.mark.parametrize("mode", ["recent", "all", "from"])
def test_no_mode_hands_over_tool_calls(mode):
    session = f"hermes-chat-log8-{mode}"
    recorder = tl.ToolLogRecorder(session, "question 1")
    recorder.observe("tool.completed", "exec_command", None, None, result="TOOL-ONLY-OUTPUT")
    messages = _chat(12)
    messages[1] = {"role": "assistant", "content": "answer 1", "tool_calls": [
        {"id": "t", "type": "function", "function": {"name": "exec_command", "arguments": "{}"}}]}
    messages.insert(2, {"role": "tool", "tool_call_id": "t", "content": "RAW-TOOL-OUTPUT"})
    choice = {"mode": mode} if mode != "from" else {"mode": "from", "text": "question 1", "role": "user"}
    agent = SimpleNamespace(session_id=session, _handoff_choice=choice)
    from agent.claude_runtime import _claude_handoff_entries

    pack = hp.pack_entries(agent, _claude_handoff_entries(messages), messages=messages)
    handed = "\n".join(text for _, text in pack.entries) + hp.pack_note(pack)
    assert "TOOL-ONLY-OUTPUT" not in handed and "RAW-TOOL-OUTPUT" not in handed
