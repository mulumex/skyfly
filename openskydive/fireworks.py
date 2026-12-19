"""Fireworks AI provider support.

Fireworks serves open models (including vision-language models such as
DeepSeek V4.1 Flash, Kimi K3, GLM 5.3 Flash) through an OpenAI-compatible
Chat Completions API:

    base URL  https://api.fireworks.ai/inference/v1
    auth      Authorization: Bearer $FIREWORKS_API_KEY
    model     accounts/fireworks/models/<model-id>

Connect with ``openskydive connect --provider fireworks --api-key ...`` or
just pass ``--provider fireworks --model accounts/fireworks/models/<id>`` to
``pill`` / ``run``. Any other OpenAI-compatible endpoint works the same way
with ``--base-url`` / ``--model`` / ``--api-key``.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

DEFAULT_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "accounts/fireworks/models/deepseek-v4p1-flash"
USER_AGENT = "openskydive/0.2"
MODELS_URL = "https://api.fireworks.ai/inference/v1/models"


def is_fireworks(settings: Dict[str, Any]) -> bool:
    provider = str(settings.get("provider") or "").lower()
    if provider in ("fireworks", "fireworks-ai", "fireworks_ai"):
        return True
    return "api.fireworks.ai" in str(settings.get("base_url") or "")


def resolve_key(settings: Dict[str, Any]) -> Optional[str]:
    key = settings.get("api_key")
    if key and str(key).strip() and str(key).strip().lower() != "local":
        return str(key).strip()
    env_key = os.environ.get("FIREWORKS_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


def apply(cfg, settings: Dict[str, Any]):
    """Configure an LLMConfig for Fireworks AI (no-op for other providers)."""
    if not is_fireworks(settings):
        return cfg
    key = resolve_key(settings)
    if key:
        cfg.api_key = key
    if not cfg.base_url or "fireworks.ai" not in cfg.base_url:
        cfg.base_url = DEFAULT_BASE_URL
    if not cfg.model:
        cfg.model = DEFAULT_MODEL
    headers = dict(cfg.headers or {})
    headers.setdefault("User-Agent", USER_AGENT)
    cfg.headers = headers
    return cfg


def connect_config(api_key: Optional[str] = None, model: Optional[str] = None,
                   base_url: Optional[str] = None) -> Dict[str, Any]:
    values: Dict[str, Any] = {
        "provider": "fireworks",
        "base_url": (base_url or DEFAULT_BASE_URL).rstrip("/"),
        "model": model or DEFAULT_MODEL,
        "text_eyes": False,
        "extra_body": {},
    }
    if api_key:
        values["api_key"] = api_key
    return values
