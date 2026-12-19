"""OpenCode Go provider support.

OpenCode Go is an OpenAI-compatible inference service:

    base URL  https://opencode.ai/inference/go/openai/v1
    auth      Authorization: Bearer <OpenCode Go API key>   (or an OpenCode
              sign-in access token from the OpenCode app on this Mac)
    headers   x-opencode-session: <stable id per conversation>
              User-Agent: not a generic HTTP-library name

Two ways to connect:
  1. Paste an OpenCode Go API key (console.opencode.ai). ``openskydive connect
     --api-key ...`` or the Connect dialog in the pill.
  2. Reuse the OpenCode app's own sign-in: its OAuth credential is stored in
     ``~/.local/share/opencode/opencode.db`` (read-only lookup). The pill
     auto-detects it, so no key is needed when the OpenCode app is signed in.

Default model: ``deepseek-v4.1-flash-fast`` ("DeepSeek V4.1 Flash 1214 Fast")
with ``reasoning_effort: "medium"``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from typing import Any, Dict, Optional, Tuple

DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-fast"
DEFAULT_EFFORT = "medium"
USER_AGENT = "openskydive-pill/0.2"
CONSOLE_URL = "https://opencode.ai/console"


def opencode_db_path() -> str:
    override = os.environ.get("OPENCODE_DB")
    if override:
        return os.path.expanduser(override)
    return os.path.join(os.path.expanduser("~"), ".local", "share", "opencode", "opencode.db")


def local_signin(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Read the OpenCode app's own OAuth credential (read-only), if present.

    Returns {"token", "email", "org", "account_id"} or None. Never writes to
    the OpenCode database and never prints the token.
    """
    path = db_path or opencode_db_path()
    if not os.path.exists(path):
        return None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        try:
            row = con.execute(
                "select value from credential where integration_id='opencode' "
                "and active=1 order by time_updated desc limit 1"
            ).fetchone()
        finally:
            con.close()
    except Exception:
        return None
    if not row:
        return None
    try:
        cred = json.loads(row[0])
    except Exception:
        return None
    token = cred.get("access")
    if not token:
        return None
    expires = cred.get("expires")
    if isinstance(expires, (int, float)) and expires > 0 and expires < time.time() * 1000:
        return None  # expired; the app will refresh it on next launch
    meta = cred.get("metadata") or {}
    return {
        "token": str(token),
        "email": meta.get("email") or "",
        "org": meta.get("orgName") or "",
        "account_id": meta.get("accountID") or "",
    }


def is_opencode_go(settings: Dict[str, Any]) -> bool:
    """True when the configured provider/endpoint is OpenCode Go."""
    if str(settings.get("provider") or "").lower() in ("opencode-go", "opencode_go", "opencode"):
        return True
    base = str(settings.get("base_url") or "")
    return "opencode.ai/inference/go" in base or "opencode.ai/zen/go" in base


def resolve_token(settings: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """Return ``(token, source_label)`` for OpenCode Go.

    Order: explicit API key in settings/config, OPENCODE_API_KEY env var, then
    the OpenCode app's local sign-in.
    """
    key = settings.get("api_key")
    if key and str(key).strip() and str(key).strip().lower() != "local":
        return str(key).strip(), "api key"
    env_key = os.environ.get("OPENCODE_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip(), "OPENCODE_API_KEY"
    local = local_signin()
    if local:
        who = local.get("email") or "OpenCode account"
        return local["token"], f"OpenCode sign-in ({who})"
    return None, ""


def connection_info(settings: Dict[str, Any]) -> Dict[str, Any]:
    token, source = resolve_token(settings)
    return {
        "connected": bool(token),
        "source": source,
        "model": settings.get("model") or DEFAULT_MODEL,
        "effort": settings.get("reasoning_effort") or DEFAULT_EFFORT,
    }


def session_id() -> str:
    return "ses_pill_" + uuid.uuid4().hex[:24]


def apply(cfg, settings: Dict[str, Any]):
    """Configure an LLMConfig for OpenCode Go (no-op for other providers)."""
    if not is_opencode_go(settings):
        return cfg
    token, _source = resolve_token(settings)
    if token:
        cfg.api_key = token
    if not cfg.base_url or "opencode.ai" not in cfg.base_url:
        cfg.base_url = DEFAULT_BASE_URL
    if not cfg.model:
        cfg.model = DEFAULT_MODEL
    effort = settings.get("reasoning_effort") or DEFAULT_EFFORT
    body = dict(cfg.extra_body or {})
    body["reasoning_effort"] = effort
    cfg.extra_body = body
    headers = dict(cfg.headers or {})
    headers.setdefault("User-Agent", USER_AGENT)
    headers.setdefault("x-opencode-session", session_id())
    headers.setdefault("Accept", "text/event-stream")
    cfg.headers = headers
    return cfg


def connect_config(api_key: Optional[str] = None, model: Optional[str] = None,
                   effort: Optional[str] = None) -> Dict[str, Any]:
    """Settings dict to save for OpenCode Go."""
    values: Dict[str, Any] = {
        "provider": "opencode-go",
        "base_url": DEFAULT_BASE_URL,
        "model": model or DEFAULT_MODEL,
        "reasoning_effort": effort or DEFAULT_EFFORT,
        "text_eyes": False,
        "extra_body": {},
    }
    if api_key:
        values["api_key"] = api_key
    return values
