import threading
import time

import pytest

from openskydive import planner
from openskydive.capture import SyntheticCapture, geometry_for_frame
from openskydive.commands import parse_line
from openskydive.engine import Engine
from openskydive.executor import Executor, NullBackend
from openskydive.frames import DisplayGeometry, FrameBuffer
from openskydive.llm import ScriptedClient
from openskydive.overlay import NullOverlay
from openskydive.safety import Mode
from openskydive.server import AgentServer, make_http_server
import json
import urllib.request


class GeoSynthetic(SyntheticCapture):
    """A synthetic screen with an explicit logical display size."""

    def __init__(self, frame_w=640, frame_h=400, pt_w=1470.0, pt_h=956.0):
        super().__init__(width=frame_w, height=frame_h)
        self.geometry = DisplayGeometry(frame_w, frame_h, pt_w, pt_h)


def test_geometry_for_frame_prefers_display_points_over_frame_pixels():
    src = GeoSynthetic(frame_w=1280, frame_h=832, pt_w=1470.0, pt_h=956.0)
    frame = src.capture()
    geo = geometry_for_frame(src, frame)
    assert geo is src.geometry
    # 500,500 on a 1470x956 screen must map to the centre in points, not 640,416.
    assert geo.to_screen(500, 500) == (735.0, 478.0)
    assert geo.to_screen(500, 500) != (640.0, 416.0)


def test_server_maps_click_with_real_display_points_not_frame_size():
    backend = NullBackend()
    agent = AgentServer(
        settings={"model": "fake", "max_steps": 2},
        source=GeoSynthetic(frame_w=640, frame_h=400, pt_w=1000.0, pt_h=800.0),
        client_factory=lambda: ScriptedClient(script=['click 500 500\ndone "clicked"']),
        backend_factory=lambda: backend,
        capture_interval=0.05,
        settle_seconds=0.0,
    )
    agent.start()
    httpd = make_http_server(agent, "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        req = urllib.request.Request(
            base + "/run", data=json.dumps({"goal": "click centre", "mode": "auto"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            job = json.loads(r.read())
        assert job["status"] == "done"
        click = [c for c in backend.calls if c[0] == "click"][0]
        # 500/1000 * 1000pt = 500pt, 500/1000 * 800pt = 400pt (NOT 320, 200!)
        assert click[1] == 500.0 and click[2] == 400.0
    finally:
        agent.stop(); httpd.shutdown(); httpd.server_close()


def test_frame_buffer_wait_for_frame_after_refreshes_even_when_unchanged():
    buf = FrameBuffer()
    cap = SyntheticCapture(width=64, height=48)
    f1 = cap.capture()
    buf.push(f1)
    old = f1.captured_mono
    # new capture with same pixels but later timestamp (capture thread ticks)
    f2 = type(f1)(index=f1.index, image=f1.image, mime=f1.mime, width=f1.width,
                  height=f1.height, captured_at=f1.captured_at + 1,
                  captured_mono=time.monotonic() + 0.05, fingerprint=f1.fingerprint)
    threading.Timer(0.05, lambda: buf.push(f2)).start()
    got = buf.wait_for_frame_after(old, timeout=1.0)
    assert got is f2


def test_frame_buffer_wait_for_frame_after_timeout_returns_latest():
    buf = FrameBuffer()
    f1 = SyntheticCapture(width=64, height=48).capture()
    buf.push(f1)
    t0 = time.time()
    got = buf.wait_for_frame_after(time.monotonic() + 5.0, timeout=0.1)
    assert got is f1 and time.time() - t0 >= 0.08


def test_planner_draws_coordinate_grid_and_explains_it():
    frame = SyntheticCapture(width=640, height=400).capture()
    annotated = planner.annotate_for_model(frame)
    assert annotated.fingerprint == frame.fingerprint + "-grid"
    assert annotated.image != frame.image  # grid + labels were drawn
    assert (annotated.width, annotated.height) == (frame.width, frame.height)
    # cached
    assert planner.annotate_for_model(frame) is annotated
    msgs = planner.build_messages("do it", [frame])
    sys_text = msgs[0]["content"]
    assert "10x10 reference grid" in sys_text
    assert "locate the target using the grid" in sys_text.lower()
    user_text = msgs[1]["content"][0]["text"]
    assert "coordinate grid" in user_text
    # the attached image is the annotated one, not raw
    url = msgs[1]["content"][1]["image_url"]["url"]
    import base64
    raw = base64.b64decode(url.split(",", 1)[1])
    assert raw == annotated.image


def test_engine_waits_for_fresh_frame_after_acting_round():
    buf = FrameBuffer()
    cap = GeoSynthetic(frame_w=640, frame_h=400, pt_w=1000.0, pt_h=800.0)
    buf.push(cap.capture())
    calls = []

    def fake_wait(mono, timeout):
        calls.append((mono, timeout))
        return buf.latest

    buf.wait_for_frame_after = fake_wait
    backend = NullBackend()
    ex = Executor(backend, geometry=cap.geometry, accessibility_check=lambda: True)
    script = ScriptedClient(script=['click 500 500', 'done "ok"'])
    engine = Engine(script, buf, ex, mode=Mode.AUTO, overlay=NullOverlay(),
                    on_event=lambda _m: None, max_rounds=3, settle_seconds=0.0,
                    wait_fresh=True)
    outcome = engine.run_goal("click")
    assert outcome.status == "done"
    assert len(calls) == 1 and calls[0][1] == 1.5
    # the click was mapped with real points (1000x800), centre = (500, 400)
    assert backend.calls[0][:3] == ("click", 500.0, 400.0)


def test_engine_without_wait_fresh_does_not_wait():
    buf = FrameBuffer()
    buf.push(SyntheticCapture().capture())
    engine = Engine(ScriptedClient(script=['done "ok"']), buf,
                    Executor(NullBackend()), mode=Mode.AUTO, overlay=NullOverlay(),
                    on_event=lambda _m: None, max_rounds=2, settle_seconds=0.0)
    assert engine.run_goal("x").status == "done"


def test_quartz_open_app_reports_failure(monkeypatch):
    from openskydive import executor as exmod

    if not exmod._HAS_QUARTZ:
        pytest.skip("Quartz not available")
    b = exmod.QuartzBackend()

    class P:
        returncode = 1
        stderr = b"Unable to find application named 'Nope'"
        stdout = b""

    monkeypatch.setattr(exmod.subprocess, "run", lambda *a, **k: P())
    with pytest.raises(RuntimeError, match="Unable to find application"):
        b.open_app("Nope")
    ex = Executor(b, accessibility_check=lambda: True)
    res = ex.execute(parse_line("open_app Nope"))
    assert res.performed is False and "Unable to find application" in res.detail
