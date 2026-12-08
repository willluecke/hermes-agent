"""The Claude Code and agy lanes never compact the stored chat at turn start.

They are handed a transcript handoff (agent.handoff_pack), never the stored
history, and their CLIs compact their own sessions. On 2026-12-07 a Gemini
turn waited 73 s while Hermes summarized ~960k tokens of an earlier Astra
chat (809 -> 540 stored messages), and the rewrite then cost the chat its
Gemini session ("the transcript changed since the Gemini session's last
turn"). Codex already skipped it through its native-compaction setting.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

import run_agent
from agent.turn_context import CLI_OWNS_CONTEXT


def _big_history(pairs: int = 60):
    rows = []
    for number in range(pairs):
        rows += [
            {"role": "user", "content": f"question {number} " + "detail " * 400},
            {"role": "assistant", "content": f"answer {number} " + "result " * 400},
        ]
    return rows


@pytest.mark.parametrize(
    "provider, api_mode, base_url, model, runner",
    [
        ("antigravity", "antigravity_cli", "antigravity://local", "gemini-4-neon",
         "agent.antigravity_runtime.run_antigravity_turn"),
        ("claude-code", "claude_code", "claude-code://local", "claude-opus-5-5",
         "run_agent.AIAgent._run_claude_code_turn"),
    ],
)
def test_a_cli_lane_turn_over_the_threshold_does_not_compact(provider, api_mode, base_url, model, runner):
    agent = run_agent.AIAgent(
        api_key="subscription", base_url=base_url, provider=provider, api_mode=api_mode,
        model=model, quiet_mode=True, skip_context_files=True, skip_memory=True,
        skip_background_review=True,
    )
    assert agent.api_mode in CLI_OWNS_CONTEXT
    assert agent.compression_enabled
    agent.context_compressor.threshold_tokens = 2_000  # the history is far past this
    statuses = []
    agent.status_callback = lambda *args, **kwargs: statuses.append(args)

    def _turn(*args, **kwargs):
        messages = kwargs.get("messages")
        return {"final_response": "ok", "messages": messages, "api_calls": 1, "completed": True,
                "partial": False, "interrupted": False, "error": None, "agent_persisted": True}

    with patch(runner, side_effect=_turn) as turn, patch.object(agent, "_compress_context") as compress:
        result = agent.run_conversation("carry on", conversation_history=_big_history())
    assert turn.called and result["final_response"] == "ok"
    compress.assert_not_called()
    assert not any("compress" in str(args).lower() for args in statuses)


def test_only_the_two_handoff_lanes_skip_it():
    assert CLI_OWNS_CONTEXT == frozenset({"claude_code", "antigravity_cli"})
