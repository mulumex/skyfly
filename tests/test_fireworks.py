import json

from openskydive import fireworks
from openskydive.cli import _llm_config, _settings, build_parser
from openskydive.llm import ChatClient, LLMConfig


def test_is_fireworks():
    assert fireworks.is_fireworks({"provider": "fireworks"})
    assert fireworks.is_fireworks({"base_url": "https://api.fireworks.ai/inference/v1"})
    assert not fireworks.is_fireworks({"base_url": "https://opencode.ai/inference/go/openai/v1"})
    assert not fireworks.is_fireworks({})


def test_fireworks_defaults():
    assert fireworks.DEFAULT_BASE_URL == "https://api.fireworks.ai/inference/v1"
    assert fireworks.DEFAULT_MODEL.startswith("accounts/fireworks/models/")


def test_resolve_key_prefers_settings_then_env(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    assert fireworks.resolve_key({}) is None
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_env")
    assert fireworks.resolve_key({}) == "fw_env"
    assert fireworks.resolve_key({"api_key": "fw_cfg"}) == "fw_cfg"
    assert fireworks.resolve_key({"api_key": "local"}) == "fw_env"


def test_apply_sets_base_model_key_and_headers():
    settings = {"provider": "fireworks", "api_key": "fw_key"}
    cfg = fireworks.apply(LLMConfig(base_url="", model=""), settings)
    assert cfg.base_url == fireworks.DEFAULT_BASE_URL
    assert cfg.model == fireworks.DEFAULT_MODEL
    assert cfg.api_key == "fw_key"
    assert cfg.headers["User-Agent"].startswith("openskydive")
    other = LLMConfig(base_url="http://127.0.0.1:1337/v1", model="m")
    assert fireworks.apply(other, {"base_url": other.base_url}) is other


def test_settings_for_fireworks_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_CONFIG_DIR", str(tmp_path))
    for var in ("OPENSKYDIVE_PROVIDER", "OPENSKYDIVE_MODEL", "OPENSKYDIVE_BASE_URL",
                "OPENSKYDIVE_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_env_key")
    args = build_parser().parse_args(["pill", "--provider", "fireworks"])
    s = _settings(args)
    assert s["provider"] == "fireworks"
    assert s["base_url"] == fireworks.DEFAULT_BASE_URL
    assert s["model"] == fireworks.DEFAULT_MODEL
    assert s["api_key"] == "fw_env_key"
    assert s["text_eyes"] is False
    cfg = _llm_config(s)
    assert cfg.api_key == "fw_env_key" and cfg.base_url == fireworks.DEFAULT_BASE_URL


def test_settings_fireworks_custom_model_and_key_not_leaked(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_CONFIG_DIR", str(tmp_path))
    for var in ("OPENSKYDIVE_PROVIDER", "OPENSKYDIVE_MODEL", "OPENSKYDIVE_BASE_URL",
                "OPENSKYDIVE_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_env_key")
    args = build_parser().parse_args([
        "run", "x", "--provider", "fireworks", "--api-key", "fw_flag",
        "--model", "accounts/fireworks/models/kimi-k3"])
    s = _settings(args)
    assert s["api_key"] == "fw_flag"
    assert s["model"] == "accounts/fireworks/models/kimi-k3"
    # FIREWORKS_API_KEY must not leak to a non-Fireworks provider.
    other = build_parser().parse_args(["run", "x", "--base-url", "https://api.openai.com/v1"])
    so = _settings(other)
    assert so["provider"] == ""
    assert so["api_key"] is None


def test_fireworks_connect_config_shape():
    c = fireworks.connect_config(api_key="fw_123", model="accounts/fireworks/models/kimi-k3")
    assert c["provider"] == "fireworks"
    assert c["base_url"] == fireworks.DEFAULT_BASE_URL
    assert c["model"] == "accounts/fireworks/models/kimi-k3"
    assert c["api_key"] == "fw_123"
    assert c["text_eyes"] is False


def test_chat_client_sends_fireworks_bearer():
    seen = {}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"done \\"ok\\""}}]}\n'
            yield b"data: [DONE]\n"

    def opener(req, timeout=None):
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        return Resp()

    settings = {"provider": "fireworks", "api_key": "fw_key"}
    cfg = fireworks.apply(LLMConfig(), settings)
    lines = list(ChatClient(cfg, opener=opener).stream_lines([{"role": "user", "content": "hi"}]))
    assert lines == ['done "ok"']
    assert seen["headers"]["authorization"] == "Bearer fw_key"
