"""Persisted settings so `openskydive run "..."` just works next time.

Stored as JSON at ``~/.config/openskydive/config.json`` (override the directory
with ``OPENSKYDIVE_CONFIG_DIR``). ``openskydive setup`` writes it; flags and
environment variables override file values.

Recognised keys:
  base_url        OpenAI-compatible endpoint (e.g. http://127.0.0.1:1337/v1)
  model           model id served by that endpoint
  api_key         optional key (local servers usually need none)
  text_eyes       true -> describe the screen with local OCR instead of images
  max_tokens      planner reply budget
  extra_body      extra JSON merged into every chat-completions request
                  (e.g. {"reasoning_budget": 0} for llama.cpp reasoning models)
  mode            default mode for `run`: dry-run | review | auto | guide
  mouse_speed, interval, max_steps, speak
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

KNOWN_KEYS = {
    "base_url", "model", "api_key", "text_eyes", "max_tokens", "extra_body",
    "mode", "mouse_speed", "interval", "max_steps", "speak", "max_width",
    "provider", "reasoning_effort",
}


def config_dir() -> str:
    return os.environ.get("OPENSKYDIVE_CONFIG_DIR") or os.path.join(
        os.path.expanduser("~"), ".config", "openskydive"
    )


def config_path() -> str:
    return os.path.join(config_dir(), "config.json")


def load_config() -> Dict[str, Any]:
    path = config_path()
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k in KNOWN_KEYS}
    except FileNotFoundError:
        return {}
    except Exception:
        return {}
    return {}


def save_config(values: Dict[str, Any]) -> str:
    clean = {k: v for k, v in values.items() if k in KNOWN_KEYS}
    os.makedirs(config_dir(), exist_ok=True)
    path = config_path()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return path
