"""The tiktok tool: Monid's free TikTok endpoints, and nothing that can spend.

Will, 2026-12-09: add Monid's "Free TikTok API". The tool reaches only the
six /free/tiktok/* endpoints of provider sft, sends maxCost 0 on every run
("0 allows only free runs"), and turns Monid's failures into plain messages.
"""
from __future__ import annotations

import json

import httpx
import pytest

from tools import tiktok_tool as tt


class _Recorder:
    def __init__(self, status=200, body=None):
        self.calls = []
        self.status = status
        self.body = {"status": "COMPLETED", "output": {"videos": [{"id": "1", "likes": 10}]}} if body is None else body

    def __call__(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return httpx.Response(self.status, json=self.body, request=httpx.Request("POST", url))


@pytest.fixture
def monid(monkeypatch):
    monkeypatch.setenv("MONID_API_KEY", "mk_test_123")
    recorder = _Recorder()
    monkeypatch.setattr(tt.httpx, "post", recorder)
    return recorder


def test_a_search_runs_the_free_endpoint_with_max_cost_zero(monid):
    out = tt.tiktok("search", {"query": "claude code", "sortBy": "most-liked"})
    assert json.loads(out) == {"videos": [{"id": "1", "likes": 10}]}
    call, = monid.calls
    assert call["url"] == "https://api.monid.ai/v1/run"
    assert call["headers"]["Authorization"] == "Bearer mk_test_123"
    assert call["json"] == {
        "provider": "sft",
        "endpoint": "/free/tiktok/search",
        "maxCost": 0,
        "input": {"body": {"query": "claude code", "sortBy": "most-liked"}},
        "tag": "hermes-tiktok",
    }


@pytest.mark.parametrize("action", ["profile", "videos", "video", "comments", "transcript"])
def test_every_action_maps_to_its_free_endpoint(monid, action):
    tt.tiktok(action, {"x": 1})
    assert monid.calls[0]["json"]["endpoint"] == f"/free/tiktok/{action}"
    assert monid.calls[0]["json"]["maxCost"] == 0


def test_nothing_outside_the_six_endpoints_is_reachable(monid):
    for action in ["bogus", "../paid/search", "/v1/run", ""]:
        assert "Unknown action" in json.loads(tt.tiktok(action, {}))["error"]
    assert "input must be an object" in json.loads(tt.tiktok("search", "claude"))["error"]
    assert monid.calls == []


def test_schema_reads_the_input_fields_from_inspect(monid):
    monid.body = {"inputSchema": {"body": {"query": {"type": "string"}}}}
    out = json.loads(tt.tiktok("schema", endpoint="search"))
    assert out == {"inputSchema": {"body": {"query": {"type": "string"}}}}
    call, = monid.calls
    assert call["url"] == "https://api.monid.ai/v1/inspect"
    assert call["json"] == {"provider": "sft", "endpoint": "/free/tiktok/search"}
    assert "schema needs endpoint" in json.loads(tt.tiktok("schema", endpoint="paid"))["error"]


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (429, {"errorCode": "FREE_LOOKUPS_USED", "message": "free lookups used"}, "free TikTok limit is used up"),
        (429, {"errorCode": "RATE_LIMITED"}, "50 calls/hour and 200/day"),
        (404, {"message": "no match"}, "No match"),
        (401, {"errorCode": "UNAUTHENTICATED"}, "rejected the API key"),
        (403, {"errorCode": "INSUFFICIENT_SCOPE"}, "runs:create"),
        (400, {"errorCode": "MAX_COST_EXCEEDED"}, "refused without charge"),
        (400, {"errorCode": "VALIDATION_FAILED", "message": "query is required"}, "action=schema"),
        (502, {"message": "bad gateway"}, "HTTP 502"),
    ],
)
def test_failures_read_as_plain_messages(monid, status, body, expected):
    monid.status, monid.body = status, body
    assert expected in json.loads(tt.tiktok("search", {"query": "x"}))["error"]


def test_a_blocked_run_or_a_provider_404_inside_a_200_is_explained(monid):
    monid.body = {"status": "BLOCKED", "reason": "wallet balance is 0"}
    assert "blocked the run: wallet balance is 0" in json.loads(tt.tiktok("profile", {"handle": "x"}))["error"]
    monid.body = {"status": "COMPLETED", "providerResponse": {"httpStatus": 404}, "output": None}
    assert "No match" in json.loads(tt.tiktok("profile", {"handle": "gone"}))["error"]


def test_without_a_key_the_tool_is_hidden_and_explains_itself(monkeypatch):
    monkeypatch.delenv("MONID_API_KEY", raising=False)
    monkeypatch.setattr(tt, "_api_key", lambda: "")
    assert tt.check_tiktok_requirements() is False
    assert "app.monid.ai" in json.loads(tt.tiktok("search", {"query": "x"}))["error"]


def test_the_tool_reaches_every_lane_read_only():
    from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS, READ_ONLY_TOOLS
    from tools.registry import registry
    from toolsets import _HERMES_CORE_TOOLS, TOOLSETS

    assert "tiktok" in EXPOSED_TOOLS and "tiktok" in READ_ONLY_TOOLS
    assert "tiktok" in _HERMES_CORE_TOOLS
    assert TOOLSETS["tiktok"]["tools"] == ["tiktok"]
    assert registry.get_toolset_for_tool("tiktok") == "tiktok"
    assert registry.get_schema("tiktok")["parameters"]["properties"]["action"]["enum"] == [
        "search", "profile", "videos", "video", "comments", "transcript", "schema",
    ]
