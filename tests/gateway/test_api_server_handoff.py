"""POST /v1/runs with ``handoff``: Hermes Chat's choice of how much of the
conversation a subscription CLI is handed (agent.handoff_pack). It is bound to
the agent for that run only, never part of the cached agent's identity, and a
malformed one is refused before any agent exists."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_SYNC_DATA_DIR", str(tmp_path / "sync"))
    (tmp_path / "reg-watch").mkdir()
    config = {"codex_runtime": {"workspaces": {"default_project": "reg-watch", "projects": {
        "reg-watch": str(tmp_path / "reg-watch")}}}}
    with patch("gateway.run._load_gateway_config", return_value=config):
        yield tmp_path


@pytest.fixture
def adapter():
    return APIServerAdapter(PlatformConfig(enabled=True, extra={}))


def _app(adapter):
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
    return app


async def _settled(cli, run_id):
    for _ in range(200):
        status = await (await cli.get(f"/v1/runs/{run_id}")).json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            return status
        await asyncio.sleep(0.02)
    raise AssertionError("run did not settle")


def _body(**changes):
    body = {"model": "hermes-agent", "input": "Carry on", "session_id": "hermes-chat-handoff",
            "project": "reg-watch"}
    body.update(changes)
    return body


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff, expected", [
    ({"mode": "recent"}, {"mode": "recent"}),
    ({"mode": "from", "text": "second topic", "role": "user", "after": 3},
     {"mode": "from", "text": "second topic", "role": "user", "after": 3}),
    (None, None),
])
async def test_handoff_reaches_the_agent_for_its_run_only(workspace, adapter, handoff, expected):
    captured = []
    agent = MagicMock()

    def _run(user_message=None, conversation_history=None, task_id=None, **_):
        captured.append(agent._handoff_choice)
        return {"final_response": "ok"}

    agent.run_conversation.side_effect = _run
    agent.session_prompt_tokens = agent.session_completion_tokens = agent.session_total_tokens = 0
    body = _body(handoff=handoff) if handoff is not None else _body()
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", return_value=agent):
            response = await cli.post("/v1/runs", json=body)
            assert response.status == 202, await response.text()
            await _settled(cli, (await response.json())["run_id"])
    assert captured == [expected]
    assert agent._handoff_choice is None  # a cached agent never carries it into the next turn


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [{"mode": "everything"}, {"mode": "from"}, "recent"])
async def test_a_malformed_handoff_is_refused(workspace, adapter, handoff):
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent") as create:
            response = await cli.post("/v1/runs", json=_body(handoff=handoff))
            assert response.status == 400, await response.text()
            create.assert_not_called()


@pytest.mark.asyncio
async def test_a_runs_tool_calls_are_recorded_for_its_session(workspace, adapter):
    """Every lane reports tools through the run's event callback; the API
    server wraps it so the session's compact tool log (agent.tool_log) gets
    each completed call with the turn's user message."""
    from agent.tool_log import read_turns

    agent = MagicMock()
    created = {}

    def _create(**kwargs):
        created.update(kwargs)
        return agent

    def _run(user_message=None, conversation_history=None, task_id=None, **_):
        callback = created["tool_progress_callback"]
        callback("tool.started", "exec_command", "git status --short", {}, tool_call_id="c1")
        callback("tool.completed", "exec_command", None, None, tool_call_id="c1", result=" M README.md")
        return {"final_response": "ok"}

    agent.run_conversation.side_effect = _run
    agent.session_prompt_tokens = agent.session_completion_tokens = agent.session_total_tokens = 0
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", side_effect=_create):
            response = await cli.post("/v1/runs", json=_body(session_id="hermes-chat-toollog", input="Check the tree"))
            assert response.status == 202, await response.text()
            await _settled(cli, (await response.json())["run_id"])
    turns = read_turns("hermes-chat-toollog")
    assert len(turns) == 1 and turns[0]["turn"] == "Check the tree"
    call, = turns[0]["calls"]
    assert (call["tool"], call["input"], call["output"]) == ("exec_command", "git status --short", "M README.md")
