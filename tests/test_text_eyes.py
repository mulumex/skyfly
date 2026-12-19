import json

from openskydive.capture import SyntheticCapture
from openskydive.cli import _settings, build_parser
from openskydive.config import config_path, load_config, save_config
from openskydive.engine import Engine
from openskydive.executor import Executor, NullBackend
from openskydive.eyes import EyesResult, TextEyes, TextItem, normalise_box
from openskydive.frames import DisplayGeometry, FrameBuffer
from openskydive.llm import LLMConfig, ScriptedClient
from openskydive.overlay import NullOverlay
from openskydive.planner import build_text_messages
from openskydive.safety import Mode


class _Box:
    def __init__(self, x, y, w, h):
        self.origin = type("P", (), {"x": x, "y": y})()
        self.size = type("S", (), {"width": w, "height": h})()


def test_normalise_box_flips_y_and_centres():
    # Full-screen box -> centre (500, 500)
    assert normalise_box(_Box(0.0, 0.0, 1.0, 1.0)) == (500, 500)
    # Top-left quarter -> centre near (250, 250): Vision y is bottom-up.
    assert normalise_box(_Box(0.0, 0.5, 0.5, 0.5)) == (250, 250)
    # Bottom-right quarter -> centre near (750, 750)
    assert normalise_box(_Box(0.5, 0.0, 0.5, 0.5)) == (750, 750)


def test_eyes_result_render_lists_labels_and_positions():
    res = EyesResult(
        items=[TextItem("File", 123, 45), TextItem("Settings", 500, 900)],
        frontmost_app="TextEdit",
    )
    text = res.render()
    assert "Frontmost app: TextEdit" in text
    assert '"File" at (123, 45)' in text
    assert '"Settings" at (500, 900)' in text


def test_eyes_result_render_empty_explains():
    text = EyesResult(items=[], frontmost_app="Finder").render()
    assert "No readable text" in text
    assert "Frontmost app: Finder" in text


def test_eyes_result_render_caps_items():
    items = [TextItem(f"item{i}", i, i) for i in range(10)]
    text = EyesResult(items=items).render(max_items=3)
    assert "7 more text items" in text


def test_build_text_messages_has_no_images():
    msgs = build_text_messages("scroll down", 'Frontmost app: Safari\n"Home" at (10, 20)',
                               history=["did a thing"], screen_note="SCREEN UNCHANGED")
    assert msgs[0]["role"] == "system"
    assert "OCR" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert isinstance(user, str)  # plain text, not a list of image parts
    assert "Goal: scroll down" in user
    assert '"Home" at (10, 20)' in user
    assert "did a thing" in user and "SCREEN UNCHANGED" in user


class _FakeEyes:
    def __init__(self):
        self.looks = 0

    def look(self, frame):
        self.looks += 1
        return EyesResult(items=[TextItem("Download", 400, 500)], frontmost_app="Safari")


def test_engine_uses_text_eyes_and_sends_plain_text_prompts():
    buf = FrameBuffer()
    cap = SyntheticCapture()
    for _ in range(2):
        buf.push(cap.capture())
    backend = NullBackend()
    executor = Executor(backend, geometry=DisplayGeometry(1000, 800, 1000.0, 800.0))
    script = ScriptedClient(script=['click 400 500\ndone "clicked Download"'])
    eyes = _FakeEyes()
    engine = Engine(
        script, buf, executor, mode=Mode.REVIEW, overlay=NullOverlay(),
        on_event=lambda _m: None, max_rounds=3, settle_seconds=0.0, eyes=eyes,
    )
    outcome = engine.run_goal("download the file")
    assert outcome.status == "done"
    assert eyes.looks == 1
    # The prompt sent to the model is a plain string containing OCR text.
    user = script.calls[0][1]["content"]
    assert isinstance(user, str) and "Download" in user and "(400, 500)" in user
    # Click used the OCR centre coordinates.
    click = [c for c in backend.calls if c[0] == "click"][0]
    assert click[1] == 400.0 and click[2] == 400.0  # 500/1000 * 800 height


def test_text_eyes_caches_by_fingerprint(monkeypatch):
    # Inject a fake ocr_bytes to avoid depending on Vision in unit tests.
    import openskydive.eyes as eyes_mod

    calls = {"n": 0}

    def fake_ocr(image, suffix=".jpg"):
        calls["n"] += 1
        return [TextItem("Hello", 100, 200)]

    monkeypatch.setattr(eyes_mod, "ocr_bytes", fake_ocr)
    monkeypatch.setattr(eyes_mod, "frontmost_app", lambda: "Finder")
    eyes = TextEyes()
    cap = SyntheticCapture()
    f = cap.capture()
    r1 = eyes.look(f)
    r2 = eyes.look(f)  # same fingerprint -> cached
    assert calls["n"] == 1
    assert r1.items[0].text == "Hello" and r2.items[0].text == "Hello"
    assert eyes.looks == 1


def test_config_roundtrip_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_CONFIG_DIR", str(tmp_path))
    assert load_config() == {}
    path = save_config({
        "base_url": "http://127.0.0.1:1337/v1",
        "model": "local-model",
        "text_eyes": True,
        "extra_body": {"reasoning_budget": 0},
        "unknown_key": "ignored",
    })
    assert path == config_path()
    data = json.loads(open(path).read())
    assert data["model"] == "local-model"
    assert "unknown_key" not in data
    loaded = load_config()
    assert loaded["text_eyes"] is True
    assert loaded["extra_body"] == {"reasoning_budget": 0}


def test_settings_precedence_file_env_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_CONFIG_DIR", str(tmp_path))
    save_config({
        "base_url": "http://127.0.0.1:1337/v1",
        "model": "file-model",
        "text_eyes": True,
        "extra_body": {"reasoning_budget": 0},
        "max_tokens": 512,
    })
    monkeypatch.delenv("OPENSKYDIVE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_MODEL", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    args = build_parser().parse_args(["run", "goal"])
    s = _settings(args)
    assert s["base_url"] == "http://127.0.0.1:1337/v1"
    assert s["model"] == "file-model"
    assert s["text_eyes"] is True
    assert s["api_key"] == "local"  # loopback needs no key
    assert s["max_tokens"] == 512

    # Env beats file
    monkeypatch.setenv("OPENSKYDIVE_MODEL", "env-model")
    assert _settings(args)["model"] == "env-model"
    # Flag beats env
    args2 = build_parser().parse_args(["run", "goal", "--model", "flag-model"])
    assert _settings(args2)["model"] == "flag-model"


def test_llm_config_extra_body_default():
    assert LLMConfig().extra_body == {}
