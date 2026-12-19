import json
import sqlite3
import time

from openskydive import opencode_go
from openskydive.llm import ChatClient, LLMConfig


def _make_db(path, cred, active=1, integration="opencode"):
    con = sqlite3.connect(str(path))
    con.execute("create table credential (id text, integration_id text, label text, value text, "
                "connector_id text, method_id text, active integer, time_created integer, time_updated integer)")
    con.execute("insert into credential values (?,?,?,?,?,?,?,?,?)",
                ("c1", integration, "Default", json.dumps(cred), None, None, active, 1, 1))
    con.commit()
    con.close()


def test_local_signin_reads_opencode_oauth(tmp_path, monkeypatch):
    db = tmp_path / "opencode.db"
    _make_db(db, {"type": "oauth", "access": "st_test_token", "expires": int(time.time() * 1000) + 3600_000,
                  "metadata": {"email": "me@example.com", "orgName": "Default", "accountID": "acc1"}})
    info = opencode_go.local_signin(str(db))
    assert info["token"] == "st_test_token"
    assert info["email"] == "me@example.com"


def test_local_signin_rejects_expired_and_missing(tmp_path):
    db = tmp_path / "opencode.db"
    _make_db(db, {"type": "oauth", "access": "st_old", "expires": 1000})
    assert opencode_go.local_signin(str(db)) is None
    assert opencode_go.local_signin(str(tmp_path / "nope.db")) is None


def test_resolve_token_precedence(tmp_path, monkeypatch):
    db = tmp_path / "opencode.db"
    _make_db(db, {"type": "oauth", "access": "st_local", "expires": int(time.time() * 1000) + 3600_000,
                  "metadata": {"email": "a@b.c"}})
    monkeypatch.setenv("OPENCODE_DB", str(db))
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    assert opencode_go.resolve_token({"api_key": "key_123"}) == ("key_123", "api key")
    token, source = opencode_go.resolve_token({"api_key": "local"})
    assert token == "st_local" and source.startswith("OpenCode sign-in")
    monkeypatch.setenv("OPENCODE_API_KEY", "env_key")
    assert opencode_go.resolve_token({}) == ("env_key", "OPENCODE_API_KEY")


def test_is_opencode_go():
    assert opencode_go.is_opencode_go({"provider": "opencode-go"})
    assert opencode_go.is_opencode_go({"base_url": "https://opencode.ai/inference/go/openai/v1"})
    assert not opencode_go.is_opencode_go({"base_url": "http://127.0.0.1:1337/v1"})


def test_apply_sets_headers_model_effort(monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    settings = {"provider": "opencode-go", "api_key": "k", "reasoning_effort": "medium"}
    cfg = opencode_go.apply(LLMConfig(base_url="", model=""), settings)
    assert cfg.base_url == opencode_go.DEFAULT_BASE_URL
    assert cfg.model == opencode_go.DEFAULT_MODEL == "deepseek-v4.1-flash-fast"
    assert cfg.extra_body["reasoning_effort"] == "medium"
    assert cfg.headers["User-Agent"].startswith("openskydive")
    assert cfg.headers["x-opencode-session"].startswith("ses_pill_")
    assert cfg.api_key == "k"
    # no-op for other providers
    other = LLMConfig(base_url="http://127.0.0.1:1337/v1", model="m")
    assert opencode_go.apply(other, {"base_url": other.base_url}) is other
    assert other.headers == {} and other.extra_body == {}


def test_connect_config_shape():
    c = opencode_go.connect_config(api_key="k")
    assert c["provider"] == "opencode-go" and c["api_key"] == "k"
    assert c["model"] == "deepseek-v4.1-flash-fast" and c["reasoning_effort"] == "medium"
    assert c["text_eyes"] is False
    assert "api_key" not in opencode_go.connect_config()


def test_chat_client_sends_extra_headers_and_reasoning_effort():
    seen = {}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"done \\"ok\\""}}]}\n'
            yield b"data: [DONE]\n"

    def opener(req, timeout=None):
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["body"] = json.loads(req.data.decode())
        return Resp()

    cfg = LLMConfig(base_url="https://opencode.ai/inference/go/openai/v1",
                    model="deepseek-v4.1-flash-fast", api_key="k",
                    extra_body={"reasoning_effort": "medium"},
                    headers={"User-Agent": "openskydive-pill/0.2", "x-opencode-session": "ses_1"})
    lines = list(ChatClient(cfg, opener=opener).stream_lines([{"role": "user", "content": "hi"}]))
    assert lines == ['done "ok"']
    assert seen["headers"]["user-agent"] == "openskydive-pill/0.2"
    assert seen["headers"]["x-opencode-session"] == "ses_1"
    assert seen["headers"]["authorization"] == "Bearer k"
    assert seen["body"]["reasoning_effort"] == "medium"
