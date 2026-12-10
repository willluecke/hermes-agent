"""Read TikTok through Monid's free TikTok API (2026-12-09).

Will asked for Monid's "Free TikTok API" (monid.ai/lp/free-tiktok-api): search
TikTok videos, list an account's latest videos, read comments and transcripts.
Monid is a pay-per-call gateway for thousands of tools on one wallet; its
"Simple Free Tools" provider (``sft``) serves six TikTok endpoints at $0 with
a shared free limit (50 calls/hour, 200/day per workspace).

This tool reaches only those six endpoints and sends ``maxCost: 0`` on every
run, which Monid documents as "allows only free runs", so it can never spend
from the Monid wallet. The key (``MONID_API_KEY``) is read from
``~/.hermes/.env`` by the tool process; it never enters an agent's shell, and
the tool stays hidden until it is set.

Input fields live in Monid's schemas, readable only with a key, so the
``schema`` action returns an endpoint's schema from ``POST /v1/inspect`` and
the agent's ``input`` goes to the run unchanged as ``input.body``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

import httpx

from tools.registry import registry

logger = logging.getLogger(__name__)

MONID_BASE_URL = "https://api.monid.ai"
PROVIDER = "sft"
ENDPOINTS: Dict[str, str] = {
    "search": "/free/tiktok/search",
    "profile": "/free/tiktok/profile",
    "videos": "/free/tiktok/videos",
    "video": "/free/tiktok/video",
    "comments": "/free/tiktok/comments",
    "transcript": "/free/tiktok/transcript",
}
FREE_LIMIT = "50 calls/hour and 200/day, shared with Monid's other free social tools, reset at 00:00 UTC"
KEY_HELP = (
    "Create a free key at https://app.monid.ai (API keys) and add MONID_API_KEY=<key> "
    "to ~/.hermes/.env."
)
_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
_MAX_RESULT_CHARS = 60_000


def _api_key() -> str:
    try:
        from hermes_cli.config import get_env_value_prefer_dotenv

        value = get_env_value_prefer_dotenv("MONID_API_KEY")
    except Exception:
        value = None
    return str(value or os.environ.get("MONID_API_KEY") or "").strip()


def check_tiktok_requirements() -> bool:
    return bool(_api_key())


def _error(message: str, **extra: Any) -> str:
    return json.dumps({"error": message, **extra}, ensure_ascii=False)


def _failure(response: httpx.Response, endpoint: str) -> str:
    try:
        body = response.json()
    except ValueError:
        body = {}
    code = str(body.get("errorCode") or "")
    detail = str(body.get("message") or response.text[:300] or "").strip()
    status = response.status_code
    if code in {"FREE_LOOKUPS_USED", "RATE_LIMITED"} or status == 429:
        return _error(f"Monid's free TikTok limit is used up ({FREE_LIMIT}). Try again later.", detail=detail)
    if code == "MAX_COST_EXCEEDED":
        return _error(
            "Monid priced this call above $0, so it was refused without charge. "
            "The endpoint may no longer be free.",
            endpoint=endpoint,
            detail=detail,
        )
    if status == 401 or code == "UNAUTHENTICATED":
        return _error(f"Monid rejected the API key. {KEY_HELP}", detail=detail)
    if status == 403 or code in {"INSUFFICIENT_SCOPE", "FORBIDDEN"}:
        return _error("The Monid API key lacks permission to run endpoints (needs runs:create).", detail=detail)
    if status == 404:
        return _error(
            "No match: TikTok had nothing for this (or the account or video is private, deleted or unavailable).",
            endpoint=endpoint,
            detail=detail,
        )
    if status == 400:
        return _error(
            "Monid refused the input. Call action=schema for this endpoint to see its fields.",
            endpoint=endpoint,
            detail=detail,
        )
    return _error(f"Monid returned HTTP {status}.", endpoint=endpoint, detail=detail)


def _post(path: str, payload: Dict[str, Any], key: str) -> httpx.Response:
    return httpx.post(
        f"{MONID_BASE_URL}{path}",
        json=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        timeout=_TIMEOUT,
    )


def _clip(text: str) -> str:
    if len(text) <= _MAX_RESULT_CHARS:
        return text
    return text[:_MAX_RESULT_CHARS] + f"\n… [{len(text) - _MAX_RESULT_CHARS:,} characters cut]"


def tiktok(action: str, input: Optional[Dict[str, Any]] = None, endpoint: Optional[str] = None) -> str:
    """Run one free TikTok endpoint, or return an endpoint's input schema."""
    action = str(action or "").strip().lower()
    key = _api_key()
    if not key:
        return _error(f"The TikTok tool has no Monid API key. {KEY_HELP}")

    if action == "schema":
        target = str(endpoint or "").strip().lower()
        if target not in ENDPOINTS:
            return _error(f"schema needs endpoint, one of: {', '.join(ENDPOINTS)}.")
        try:
            response = _post("/v1/inspect", {"provider": PROVIDER, "endpoint": ENDPOINTS[target]}, key)
        except httpx.HTTPError as exc:
            return _error(f"Could not reach Monid: {exc}")
        if response.status_code >= 400:
            return _failure(response, ENDPOINTS[target])
        return _clip(json.dumps(response.json(), ensure_ascii=False))

    if action not in ENDPOINTS:
        return _error(f"Unknown action {action!r}. Use one of: {', '.join(ENDPOINTS)}, schema.")
    if input is not None and not isinstance(input, dict):
        return _error("input must be an object of the endpoint's fields (see action=schema).")
    payload = {
        "provider": PROVIDER,
        "endpoint": ENDPOINTS[action],
        # Monid: "0 allows only free runs". This tool never spends.
        "maxCost": 0,
        "input": {"body": dict(input or {})},
        "tag": "hermes-tiktok",
    }
    try:
        response = _post("/v1/run", payload, key)
    except httpx.HTTPError as exc:
        return _error(f"Could not reach Monid: {exc}")
    if response.status_code >= 400:
        return _failure(response, ENDPOINTS[action])
    try:
        run = response.json()
    except ValueError:
        return _error("Monid answered with something that is not JSON.")
    status = str(run.get("status") or "")
    if status == "BLOCKED":
        return _error(f"Monid blocked the run: {run.get('reason') or 'a workspace control refused it'}.")
    if status and status != "COMPLETED":
        return _error(f"The Monid run ended {status}.", run_id=run.get("runId"))
    provider_status = (run.get("providerResponse") or {}).get("httpStatus") if isinstance(run.get("providerResponse"), dict) else None
    if isinstance(provider_status, int) and provider_status == 404:
        return _error(
            "No match: TikTok had nothing for this (or the account or video is private, deleted or unavailable).",
            endpoint=ENDPOINTS[action],
        )
    return _clip(json.dumps(run.get("output"), ensure_ascii=False))


TIKTOK_SCHEMA = {
    "name": "tiktok",
    "description": (
        "Read public TikTok data for free through Monid. Actions: "
        "search (videos by keyword, a posting window from the past day to 180 days, sort by relevance, most liked or date; up to 20), "
        "profile (an account's followers, likes, video count, bio), "
        "videos (an account's latest 10 videos with likes, views, shares), "
        "video (one video by URL: likes, comments, shares, views, length), "
        "comments (a video's top-level comments, up to 20, with likes and reply counts), "
        "transcript (what a video says, with timestamps). "
        "Pass the endpoint's fields in `input`. If unsure of the field names, call action=schema with "
        "endpoint=<action> first; it returns the exact input schema. "
        f"Free, with a shared limit of {FREE_LIMIT}; a private, deleted or unknown target answers 'No match'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [*ENDPOINTS, "schema"],
                "description": "Which TikTok endpoint to run, or schema to read one's input fields.",
            },
            "input": {
                "type": "object",
                "description": "The endpoint's input fields, e.g. a search keyword and sort, an account handle, or a video URL.",
                "additionalProperties": True,
            },
            "endpoint": {
                "type": "string",
                "enum": list(ENDPOINTS),
                "description": "For action=schema: the endpoint whose input fields you want.",
            },
        },
        "required": ["action"],
    },
}


registry.register(
    name="tiktok",
    toolset="tiktok",
    schema=TIKTOK_SCHEMA,
    handler=lambda args, **kwargs: tiktok(
        args.get("action", ""), args.get("input"), args.get("endpoint")
    ),
    check_fn=check_tiktok_requirements,
    requires_env=["MONID_API_KEY"],
    emoji="🎵",
    max_result_size_chars=_MAX_RESULT_CHARS + 200,
)
