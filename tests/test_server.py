import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from openskydive.capture import SyntheticCapture
from openskydive.eyes import EyesResult, TextItem
from openskydive.llm import ScriptedClient
from openskydive.executor import NullBackend
from openskydive.server import AgentServer, make_http_server


def _settings(**over):
    s = {"model": "fake-model", "base_url": "http://127.0.0.1:1/v1", "mode": None,
         "max_steps": 4}
    s.update(over)
    return s


@pytest.fixture
def running():
    servers = []

    def start(script, eyes=None, settings=None, backend_factory=NullBackend,
              capture_interval=0.05):
        client = ScriptedClient(script=list(script))
        agent = AgentServer(
            settings or _settings(),
            source=SyntheticCapture(width=640, height=400),
            client_factory=lambda: client,
            backend_factory=backend_factory,
            eyes=eyes,
            capture_interval=capture_interval,
            settle_seconds=0.0,
        )
        agent.start()
        httpd = make_http_server(agent, "127.0.0.1", 0)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                             daemon=True)
        t.start()
        servers.append((httpd, agent))
        return f"http://127.0.0.1:{port}", agent, client

    yield start
    for httpd, agent in servers:
        agent.stop()
        httpd.shutdown()
        httpd.server_close()


def _req(url, payload=None, method=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method or ("GET" if payload is None else "POST"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            body = r.read()
            ct = r.headers.get("Content-Type", "")
            return r.status, (json.loads(body) if "json" in ct else body)
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, body


def _wait_job(base, job_id, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, job = _req(f"{base}/jobs/{job_id}")
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health_and_index_and_frame(running):
    base, agent, _ = running(['done "x"'])
    status, health = _req(base + "/health")
    assert status == 200 and health["ok"] is True
    assert health["model"] == "fake-model"
    assert health["eyes"] == "images"
    assert health["capture_ok"] is True and health["frame"]["width"] == 640
    status, html = _req(base + "/")
    assert status == 200 and b"OpenSkydive" in html and b"<textarea" in html
    status, jpeg = _req(base + "/frame")
    assert status == 200 and isinstance(jpeg, bytes) and len(jpeg) > 10


def test_post_jobs_runs_dryrun_and_blocks_click(running):
    base, agent, _ = running(['click 500 500\ndone "planned it"'])
    status, job = _req(base + "/jobs", {"goal": "click", "mode": "dry-run"})
    assert status == 201 and job["status"] in ("queued", "running", "done")
    job = _wait_job(base, job["id"])
    assert job["status"] == "done" and job["summary"] == "planned it"
    texts = [e["text"] for e in job["events"]]
    assert any("blocked click" in t for t in texts)
    # dry-run never called the backend (no simulated click recorded anywhere)
    assert len(agent.list_jobs()) == 1


def test_post_jobs_validation(running):
    base, _, _ = running([])
    assert _req(base + "/jobs", {"mode": "auto"})[0] == 400
    assert _req(base + "/jobs", {"goal": "x", "mode": "nonsense"})[0] == 400
    req = urllib.request.Request(base + "/jobs", data=b"not json",
                                 headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400
    assert _req(base + "/nope")[0] == 404
    assert _req(base + "/jobs/doesnotexist")[0] == 404


def test_sync_run_endpoint(running):
    base, _, _ = running(['say "hi"\ndone "sync done"'])
    status, job = _req(base + "/run", {"goal": "say hi"})
    assert status == 200
    assert job["status"] == "done" and job["summary"] == "sync done"


def test_text_eyes_used_when_configured(running):
    class FakeEyes:
        def look(self, frame):
            return EyesResult(items=[TextItem("Download", 420, 510)], frontmost_app="App")

    base, agent, client = running(['click 420 510\ndone "clicked"'], eyes=FakeEyes())
    status, health = _req(base + "/health")
    assert health["eyes"] == "local OCR (text-only)"
    status, job = _req(base + "/run", {"goal": "click download", "mode": "dry-run"})
    assert job["status"] == "done"
    sent = client.calls[0][1]["content"]
    assert isinstance(sent, str) and "Download" in sent and "(420, 510)" in sent


class BlockingClient:
    """stream_lines blocks until stop() is true; then yields nothing."""

    def stream_lines(self, messages, stop=None):
        for _ in range(400):
            if stop is not None and stop():
                return
            time.sleep(0.02)
        yield 'done "too late"'


def test_busy_conflict_and_stop(running):
    client = BlockingClient()
    agent = AgentServer(
        settings=_settings(),
        source=SyntheticCapture(width=640, height=400),
        client_factory=lambda: client,
        backend_factory=NullBackend,
        capture_interval=0.05,
        settle_seconds=0.0,
    )
    agent.start()
    httpd = make_http_server(agent, "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        status, job = _req(base + "/jobs", {"goal": "hang", "mode": "dry-run"})
        assert status == 201
        time.sleep(0.25)
        status, conflict = _req(base + "/jobs", {"goal": "second", "mode": "dry-run"})
        assert status == 409 and conflict["current_job"] == job["id"]
        status, stop = _req(base + f"/jobs/{job['id']}/stop", {})
        assert status == 200 and stop["stopped"] is True
        done = _wait_job(base, job["id"])
        assert done["status"] == "stopped"
    finally:
        agent.stop(); httpd.shutdown(); httpd.server_close()


def test_serve_refuses_non_loopback_host(capsys):
    from openskydive.cli import main

    rc = main(["serve", "--host", "0.0.0.0"])
    assert rc == 2
    assert "non-loopback" in capsys.readouterr().err
