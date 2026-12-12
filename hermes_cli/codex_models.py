"""Codex model discovery from API, local cache, and config."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import List, Optional

import os

logger = logging.getLogger(__name__)

DEFAULT_CODEX_MODELS: List[str] = [
    # GPT-5.6 series (Sol/Terra/Luna). The public API exposes "-pro"
    # variants, but the ChatGPT Codex OAuth backend rejects them with HTTP 400,
    # so the curated offline fallback must not surface those dead choices.
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.4-mini",
    "gpt-5.4",
    "gpt-5.3-codex",
    # gpt-5.3-codex-spark is in research preview and is exposed *only* via
    # the Codex CLI / OAuth backend (chatgpt.com/backend-api/codex/models)
    # for ChatGPT Pro subscribers. It is NOT available in the public OpenAI
    # API, so it intentionally stays out of the "openai" provider catalog
    # in hermes_cli/models.py — only the openai-codex (OAuth) provider
    # surfaces it. The Codex backend reports ``supported_in_api: false`` for
    # this slug; that flag describes API availability, not Codex backend
    # availability, so the fetch/cache code paths below intentionally do
    # not filter on it. PR #12994 removed this entry on the assumption it
    # was unsupported — that was wrong; restored here. Keep it in the
    # curated fallback so Pro users still see Spark in `/model` when live
    # discovery is unavailable (offline first run, transient API failure).
    "gpt-5.3-codex-spark",
    # NOTE: gpt-5.2-codex / gpt-5.1-codex-max / gpt-5.1-codex-mini were
    # previously listed here but the chatgpt.com Codex backend returns
    # HTTP 400 "The '<model>' model is not supported when using Codex with
    # a ChatGPT account." for all three on every ChatGPT Pro account we've
    # tested (verified live 2026-05-27). Keeping them in the fallback list
    # leaked dead slugs into /model when live discovery was unavailable
    # (transient API failure, first-run before refresh) and surfaced HTTP 400
    # crashes on selection. The Codex CLI public catalog still references
    # these slugs, which is why they survived previously — but those entries
    # describe the public OpenAI API, not the OAuth-backed Codex backend
    # Hermes uses. Removed here. If OpenAI re-enables them on Codex backend,
    # live discovery will pick them up automatically via _fetch_models_from_api.
]

_FORWARD_COMPAT_TEMPLATE_MODELS: List[tuple[str, tuple[str, ...]]] = [
    ("gpt-5.6-sol", ("gpt-5.5", "gpt-5.4")),
    ("gpt-5.6-terra", ("gpt-5.5", "gpt-5.4")),
    ("gpt-5.6-luna", ("gpt-5.5", "gpt-5.4")),
    ("gpt-5.5", ("gpt-5.4", "gpt-5.4-mini", "gpt-5.3-codex")),
    ("gpt-5.4-mini", ("gpt-5.3-codex",)),
    ("gpt-5.4", ("gpt-5.3-codex",)),
    # Surface Spark whenever any compatible Codex template is present so
    # accounts hitting the live endpoint with an older lineup still see
    # Spark in the picker. Backend gates real availability by ChatGPT Pro
    # entitlement; Hermes does not.
    ("gpt-5.3-codex-spark", ("gpt-5.3-codex",)),
]

# These models are both entitlement- and client-gated. The account catalog can
# advertise one before the installed Codex app-server understands it, so only
# surface it after the app-server's own cache confirms local compatibility.
# The GPT-6.1 Sol / GPT-6 Sol / GPT-6 Luna trio (2026-09-29) is served by the
# ChatGPT backend only to Codex 0.160+; an older CLI gets HTTP 400 "not
# supported when using Codex with a ChatGPT account" for them (2026-10-02).
# GPT-6.2 Astra and Sol (released 2026-11-17) are served only to Codex 0.170+;
# 0.160 got "not supported when using Codex with a ChatGPT account" (2026-11-18).
# GPT-6.3 Astra (2026-12-12) first appeared in the catalog of Codex 0.177.4.
_LOCAL_CATALOG_REQUIRED_MODELS = {
    "gpt-6-astra", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna", "gpt-6.2-astra", "gpt-6.2-sol",
    "gpt-6.3-astra",
}


def _add_forward_compat_models(model_ids: List[str]) -> List[str]:
    """Add Clawdbot-style synthetic forward-compat Codex models.

    If a newer Codex slug isn't returned by live discovery, surface it when an
    older compatible template model is present. This mirrors Clawdbot's
    synthetic catalog / forward-compat behavior for GPT-5 Codex variants.
    """
    ordered: List[str] = []
    seen: set[str] = set()
    for model_id in model_ids:
        if model_id not in seen:
            ordered.append(model_id)
            seen.add(model_id)

    for synthetic_model, template_models in _FORWARD_COMPAT_TEMPLATE_MODELS:
        if synthetic_model in seen:
            continue
        if any(template in seen for template in template_models):
            ordered.append(synthetic_model)
            seen.add(synthetic_model)

    return ordered


def _extract_chatgpt_account_id(access_token: str) -> Optional[str]:
    """Best-effort extraction of ``chatgpt_account_id`` from the OAuth JWT.

    The Codex backend requires the ``ChatGPT-Account-Id`` header for the
    per-account catalog. Without it, ``GET /backend-api/codex/models``
    returns ``{"models":[]}`` (HTTP 200) — which masquerades as "no
    models available" and silently degrades the picker to the curated
    fallback list. The request-side path in ``auxiliary_client.py``
    already extracts the same claim; this mirrors that logic here so the
    probe sees the same catalog the request path will actually use.

    Returns ``None`` on any parse error — the probe then degrades
    gracefully to the unauthenticated fallback list instead of crashing.
    """
    try:
        parts = access_token.split(".")
        if len(parts) < 2:
            return None
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64))
        acct_id = (
            claims.get("https://api.openai.com/auth", {}).get("chatgpt_account_id")
            if isinstance(claims, dict)
            else None
        )
        return acct_id if isinstance(acct_id, str) and acct_id else None
    except Exception:
        return None


def _fetch_models_from_api(access_token: str) -> List[str]:
    """Fetch available models from the Codex API. Returns visible models sorted by priority."""
    try:
        import httpx
        headers = {"Authorization": f"Bearer {access_token}"}
        acct_id = _extract_chatgpt_account_id(access_token)
        if acct_id:
            headers["ChatGPT-Account-Id"] = acct_id
        resp = httpx.get(
            "https://chatgpt.com/backend-api/codex/models?client_version=1.0.0",
            headers=headers,
            timeout=10,
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        entries = data.get("models", []) if isinstance(data, dict) else []
    except Exception as exc:
        logger.debug("Failed to fetch Codex models from API: %s", exc)
        return []

    sortable = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        if not isinstance(slug, str) or not slug.strip():
            continue
        slug = slug.strip()
        # Codex CLI's catalog uses ``supported_in_api`` for the public OpenAI
        # API, not for the OAuth-backed Codex backend that this provider uses.
        # Some valid Codex CLI models (for example gpt-5.3-codex-spark) are
        # marked false here but are still accepted by the Codex route.
        visibility = item.get("visibility", "")
        if isinstance(visibility, str) and visibility.strip().lower() in {"hide", "hidden"}:
            continue
        priority = item.get("priority")
        rank = int(priority) if isinstance(priority, (int, float)) else 10_000
        sortable.append((rank, slug))

    sortable.sort(key=lambda x: (x[0], x[1]))
    return _add_forward_compat_models([slug for _, slug in sortable])


def _read_default_model(codex_home: Path) -> Optional[str]:
    config_path = codex_home / "config.toml"
    if not config_path.exists():
        return None
    try:
        import tomllib
    except Exception:
        return None
    try:
        payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    model = payload.get("model") if isinstance(payload, dict) else None
    if isinstance(model, str) and model.strip():
        return model.strip()
    return None


def _read_cache_catalog(codex_home: Path) -> tuple[List[str], Optional[str]]:
    cache_path = codex_home / "models_cache.json"
    if not cache_path.exists():
        return [], None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return [], None

    entries = raw.get("models") if isinstance(raw, dict) else None
    client_version = raw.get("client_version") if isinstance(raw, dict) else None
    if not isinstance(client_version, str) or not client_version.strip():
        client_version = None
    else:
        client_version = client_version.strip()
    sortable = []
    if isinstance(entries, list):
        for item in entries:
            if not isinstance(item, dict):
                continue
            slug = item.get("slug")
            if not isinstance(slug, str) or not slug.strip():
                continue
            slug = slug.strip()
            # Do not filter on ``supported_in_api`` here.  It describes the
            # public OpenAI API, while Hermes openai-codex talks to the same
            # OAuth-backed Codex backend as Codex CLI.
            visibility = item.get("visibility")
            if isinstance(visibility, str) and visibility.strip().lower() in {"hide", "hidden"}:
                continue
            priority = item.get("priority")
            rank = int(priority) if isinstance(priority, (int, float)) else 10_000
            sortable.append((rank, slug))

    sortable.sort(key=lambda item: (item[0], item[1]))
    deduped: List[str] = []
    for _, slug in sortable:
        if slug not in deduped:
            deduped.append(slug)
    return deduped, client_version


def _read_cache_models(codex_home: Path) -> List[str]:
    return _read_cache_catalog(codex_home)[0]


def _installed_codex_version(codex_bin: str = "codex") -> Optional[str]:
    try:
        from agent.transports.codex_app_server import check_codex_binary

        ok, version = check_codex_binary(codex_bin, min_version=(0, 0, 0))
        return version if ok else None
    except Exception:
        return None


def _visible_app_server_model_ids(entries: object) -> List[str]:
    ordered: List[str] = []
    if not isinstance(entries, list):
        return ordered
    for item in entries:
        if not isinstance(item, dict):
            continue
        model_id = str(
            item.get("id")
            or item.get("model")
            or item.get("slug")
            or ""
        ).strip()
        visibility = str(item.get("visibility") or "").lower()
        if (
            model_id
            and item.get("hidden") is not True
            and visibility not in {"hide", "hidden"}
            and model_id not in ordered
        ):
            ordered.append(model_id)
    return ordered


def _fetch_models_from_app_server(
    codex_home: Path,
    *,
    codex_bin: str = "codex",
) -> Optional[List[str]]:
    """Ask the installed, authenticated app-server for its executable catalog.

    This performs only the initialize + model/list handshake. It never starts
    a thread or model turn, so it cannot consume inference quota.
    """
    try:
        from agent.transports.codex_app_server import CodexAppServerClient

        client = CodexAppServerClient(
            codex_bin=codex_bin,
            codex_home=str(codex_home),
        )
        try:
            client.initialize(
                client_name="hermes-model-inventory",
                client_title="Hermes Model Inventory",
                client_version="1",
            )
            ordered: List[str] = []
            cursor: Optional[str] = None
            for _ in range(20):
                params = {"includeHidden": True}
                if cursor:
                    params["cursor"] = cursor
                response = client.request("model/list", params, timeout=15)
                entries = response.get("data", response.get("models", []))
                for model_id in _visible_app_server_model_ids(entries):
                    if model_id not in ordered:
                        ordered.append(model_id)
                cursor = response.get("nextCursor")
                if not cursor:
                    break
            return ordered
        finally:
            client.close()
    except Exception as exc:
        logger.debug("Failed to query Codex app-server model catalog: %s", exc)
        return None


def get_codex_app_server_model_ids(
    *,
    force_refresh: bool = False,
    codex_bin: str = "codex",
) -> List[str]:
    """Return models the installed Codex app-server can actually execute.

    Codex's shared cache can be rewritten by a resident older app-server after
    an in-place CLI upgrade. Trust it only when its recorded client version
    matches the currently installed executable; otherwise refresh through the
    executable itself. If that verification fails, client-gated models remain
    hidden instead of being advertised optimistically.
    """
    codex_home_str = os.getenv("CODEX_HOME", "").strip() or str(Path.home() / ".codex")
    codex_home = Path(codex_home_str).expanduser()
    cached_models, cached_version = _read_cache_catalog(codex_home)
    installed_version = _installed_codex_version(codex_bin)
    cache_matches = bool(
        installed_version
        and cached_version
        and cached_version == installed_version
    )
    if cached_models and cache_matches and not force_refresh:
        return cached_models

    live_models = _fetch_models_from_app_server(
        codex_home,
        codex_bin=codex_bin,
    )
    if live_models is not None:
        return live_models
    if cache_matches:
        return cached_models
    return [
        model_id
        for model_id in cached_models
        if model_id not in _LOCAL_CATALOG_REQUIRED_MODELS
    ]


def get_codex_model_ids(access_token: Optional[str] = None) -> List[str]:
    """Return available Codex model IDs, trying API first, then local sources.
    
    Resolution order: API (live, if token provided) > config.toml default >
    local cache > hardcoded defaults.
    """
    codex_home_str = os.getenv("CODEX_HOME", "").strip() or str(Path.home() / ".codex")
    codex_home = Path(codex_home_str).expanduser()
    ordered: List[str] = []

    # Try live API if we have a token
    if access_token:
        api_models = _fetch_models_from_api(access_token)
        if api_models:
            local_models = set(_read_cache_models(codex_home))
            compatible_api_models = [
                model_id
                for model_id in api_models
                if model_id not in _LOCAL_CATALOG_REQUIRED_MODELS
                or model_id in local_models
            ]
            return _add_forward_compat_models(compatible_api_models)

    # Fall back to local sources
    cached_models = _read_cache_models(codex_home)
    cached_model_set = set(cached_models)
    default_model = _read_default_model(codex_home)
    if default_model and (
        default_model not in _LOCAL_CATALOG_REQUIRED_MODELS
        or default_model in cached_model_set
    ):
        ordered.append(default_model)

    for model_id in cached_models:
        if model_id not in ordered:
            ordered.append(model_id)

    for model_id in DEFAULT_CODEX_MODELS:
        if model_id not in ordered:
            ordered.append(model_id)

    return _add_forward_compat_models(ordered)
