"""Local HTTP server + tiny web UI for OpenSkydive.

`openskydive serve` runs a loopback-only server (127.0.0.1 by default) that
reuses your saved config: same local model, same OCR eyes, same safety modes.
One job runs at a time.

API:
  GET  /                  web UI
  GET  /health            status + model/eyes/permission info
  GET  /frame             current screen as JPEG (latest capture)
  GET  /jobs              recent jobs (summaries)
  POST /jobs              {"goal": "...", "mode": "dry-run|review|auto|guide"} -> 201 job
  GET  /jobs/<id>         job status + streamed events
  POST /jobs/<id>/stop    ask the running job to stop (user-wins)
  POST /run               synchronous: runs a job and returns it when finished
  POST /stop              stop the currently running job

Security: loopback only, no CORS headers, no auth (any local process can
already capture your screen and post events). Do not expose it on 0.0.0.0.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional

from . import __version__
from .capture import accessibility_permission, screen_capture_permission
from .engine import Engine
from .executor import Executor, NullBackend, make_backend
from .frames import DisplayGeometry, FrameBuffer
from .overlay import NullOverlay
from .safety import Mode

ALLOWED_MODES = {m.value for m in Mode}
MAX_BODY = 64 * 1024
MAX_JOBS_KEPT = 30


class Job:
    def __init__(self, goal: str, mode: str) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.goal = goal
        self.mode = mode
        self.status = "queued"  # queued | running | done | failed | max_steps | stopped | error
        self.events: List[Dict[str, Any]] = []
        self.summary = ""
        self.rounds = 0
        self.actions = 0
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.done = threading.Event()
        self._lock = threading.Lock()

    def add_event(self, text: str) -> None:
        with self._lock:
            self.events.append({"t": round(time.time(), 3), "text": text})

    def snapshot(self, full: bool = True) -> Dict[str, Any]:
        with self._lock:
            data = {
                "id": self.id,
                "goal": self.goal,
                "mode": self.mode,
                "status": self.status,
                "summary": self.summary,
                "rounds": self.rounds,
                "actions": self.actions,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "event_count": len(self.events),
            }
            if full:
                data["events"] = list(self.events)
            return data


class AgentServer:
    """Owns the continuous capture feed and a one-at-a-time job runner."""

    def __init__(
        self,
        settings: Dict[str, Any],
        source,
        client_factory: Callable[[], Any],
        backend_factory: Callable[[], Any] = make_backend,
        eyes=None,
        capture_interval: float = 0.5,
        settle_seconds: float = 0.4,
    ) -> None:
        self.settings = settings
        self.source = source
        self.client_factory = client_factory
        self.backend_factory = backend_factory
        self.eyes = eyes
        self.capture_interval = capture_interval
        self.settle_seconds = settle_seconds
        self.buffer = FrameBuffer()
        self._capture_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_capture = threading.Event()
        self.capture_error: str = ""
        self._jobs: "Dict[str, Job]" = {}
        self._job_order: List[str] = []
        self._jobs_lock = threading.Lock()
        self._run_lock = threading.Lock()  # one job at a time
        self._current: Optional[Job] = None
        self._current_engine: Optional[Engine] = None
        self._current_executor: Optional[Executor] = None

    # -- capture feed -------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._capture_loop, daemon=True,
                                        name="openskydive-serve-capture")
        self._thread.start()
        # Wait briefly for a first frame so /health and /frame are useful fast.
        deadline = time.time() + 8.0
        while time.time() < deadline and self.buffer.latest is None and not self.capture_error:
            time.sleep(0.05)

    def stop(self) -> None:
        self._stop_capture.set()
        self.stop_current()

    def _capture_loop(self) -> None:
        while not self._stop_capture.is_set():
            started = time.monotonic()
            try:
                with self._capture_lock:
                    frame = self.source.capture()
                self.buffer.push(frame)
                self.capture_error = ""
            except Exception as exc:
                self.capture_error = str(exc)
            self._stop_capture.wait(max(0.1, self.capture_interval - (time.monotonic() - started)))

    def current_frame_bytes(self) -> Optional[bytes]:
        latest = self.buffer.latest
        if latest is not None:
            return latest.image
        return None

    # -- jobs ---------------------------------------------------------------
    def _register(self, job: Job) -> None:
        with self._jobs_lock:
            self._jobs[job.id] = job
            self._job_order.append(job.id)
            while len(self._job_order) > MAX_JOBS_KEPT:
                old = self._job_order.pop(0)
                self._jobs.pop(old, None)

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._jobs_lock:
            return [self._jobs[j].snapshot(full=False) for j in reversed(self._job_order)
                    if j in self._jobs]

    def busy(self) -> bool:
        return self._current is not None

    def submit(self, goal: str, mode: str) -> Job:
        if self._run_lock.locked() or self._current is not None:
            raise RuntimeError("a job is already running; stop it or wait")
        job = Job(goal=goal, mode=mode)
        self._register(job)
        self._current = job
        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True,
                                  name=f"openskydive-job-{job.id}")
        thread.start()
        return job

    def _run_job(self, job: Job) -> None:
        with self._run_lock:
            job.status = "running"
            job.started_at = time.time()
            executor = None
            try:
                latest = self.buffer.latest
                if latest is None:
                    # Give capture one more chance.
                    got = self.buffer.wait_for_change(-1, timeout=4.0) or self.buffer.latest
                    latest = got
                geo = None
                if latest is not None:
                    geo = DisplayGeometry(latest.width, latest.height,
                                          float(latest.width), float(latest.height))
                backend = self.backend_factory()
                executor = Executor(backend, geometry=geo)
                self._current_executor = executor
                engine = Engine(
                    self.client_factory(),
                    self.buffer,
                    executor,
                    mode=Mode(job.mode),
                    approver=None,  # no interactive approver over HTTP: fail closed
                    overlay=NullOverlay(),
                    on_event=job.add_event,
                    max_rounds=int(self.settings.get("max_steps") or 25),
                    settle_seconds=self.settle_seconds,
                    eyes=self.eyes,
                )
                self._current_engine = engine
                outcome = engine.run_goal(job.goal)
                job.status = outcome.status
                job.summary = outcome.summary
                job.rounds = outcome.rounds
                job.actions = outcome.actions
            except Exception as exc:
                job.status = "error"
                job.summary = f"server error: {exc}"
                job.add_event(job.summary)
            finally:
                job.finished_at = time.time()
                self._current_engine = None
                self._current_executor = None
                self._current = None
                job.done.set()

    def stop_current(self) -> bool:
        executor = self._current_executor
        if executor is None:
            return False
        executor.request_stop()
        job = self._current
        if job is not None:
            job.add_event("stop requested by user")
        return True

    # -- status -------------------------------------------------------------
    def health(self) -> Dict[str, Any]:
        s = self.settings
        latest = self.buffer.latest
        cur = self._current
        return {
            "ok": True,
            "name": "openskydive",
            "version": __version__,
            "model": s.get("model"),
            "base_url": s.get("base_url"),
            "eyes": "local OCR (text-only)" if self.eyes is not None else "images",
            "default_mode": s.get("mode") or "dry-run",
            "busy": cur is not None,
            "current_job": cur.id if cur is not None else None,
            "screen_recording": screen_capture_permission(),
            "accessibility": accessibility_permission(),
            "capture_ok": latest is not None,
            "capture_error": self.capture_error,
            "frame": {"width": latest.width, "height": latest.height,
                      "index": latest.index} if latest else None,
            "jobs": len(self._job_order),
        }


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenSkydive</title>
<style>
  :root {
    --bg: #0d0f12; --panel: #15191e; --line: #252b33; --text: #e7eaee;
    --muted: #8b95a3; --accent: #7de2c3; --warn: #f2c14e; --bad: #f27c7c;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 14px/1.5 var(--sans); }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 28px 22px 48px; }
  header { display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; margin-bottom: 22px; }
  h1 { font-size: 20px; font-weight: 650; letter-spacing: -0.01em; margin: 0; }
  .sub { color: var(--muted); font-size: 12.5px; }
  .pill { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--line);
          border-radius: 999px; padding: 2px 10px; font-size: 12px; color: var(--muted);
          background: var(--panel); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--accent); } .dot.warn { background: var(--warn); } .dot.bad { background: var(--bad); }
  .grid { display: grid; grid-template-columns: 1fr 300px; gap: 18px; align-items: start; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px; }
  label { display: block; font-size: 12px; color: var(--muted); margin: 0 0 6px; }
  textarea, select { width: 100%; background: #0f1318; color: var(--text); border: 1px solid var(--line);
                     border-radius: 8px; padding: 10px 12px; font: inherit; outline: none; }
  textarea { resize: vertical; min-height: 76px; }
  textarea:focus, select:focus { border-color: #3b4a57; }
  .row { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
  .row .grow { flex: 1; min-width: 150px; }
  button { font: inherit; font-weight: 600; border-radius: 8px; padding: 9px 16px; cursor: pointer;
           border: 1px solid var(--line); background: #1d242c; color: var(--text); }
  button.primary { background: var(--accent); color: #06231b; border-color: transparent; }
  button.danger { border-color: #5a2b2b; color: #ffb4b4; background: #221416; }
  button:disabled { opacity: 0.45; cursor: default; }
  .status { margin-top: 16px; display: flex; gap: 8px; align-items: center; font-size: 13px; }
  .log { margin-top: 12px; background: #0b0e11; border: 1px solid var(--line); border-radius: 10px;
         padding: 12px 14px; min-height: 220px; max-height: 430px; overflow: auto;
         font: 12.5px/1.6 var(--mono); white-space: pre-wrap; word-break: break-word; }
  .log .goal { color: var(--accent); }
  .log .err { color: var(--warn); }
  .log .muted { color: var(--muted); }
  .preview { width: 100%; border-radius: 8px; border: 1px solid var(--line); display: block; background: #0b0e11; }
  .meta { font-size: 12px; color: var(--muted); margin-top: 12px; display: grid; gap: 4px; }
  .meta b { color: var(--text); font-weight: 550; }
  h2 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
       margin: 0 0 10px; font-weight: 600; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>OpenSkydive</h1>
    <span class="sub">local computer-use agent</span>
    <span class="pill" id="pillModel"><span class="dot" id="dotModel"></span><span id="modelName">connecting…</span></span>
    <span class="pill" id="pillEyes">eyes: …</span>
    <span class="pill" id="pillPerm">permissions: …</span>
  </header>

  <div class="grid">
    <section class="panel">
      <label for="goal">Goal</label>
      <textarea id="goal" placeholder="e.g. scroll down the page, or open TextEdit and type hello"></textarea>
      <div class="row">
        <div class="grow">
          <label for="mode">Mode</label>
          <select id="mode">
            <option value="dry-run">dry-run — plan only, touch nothing</option>
            <option value="review">review — safe acts, risky steps denied without approver</option>
            <option value="guide">guide — point and annotate only</option>
            <option value="auto">auto — act fully (live)</option>
          </select>
        </div>
        <button class="primary" id="runBtn">Run</button>
        <button class="danger" id="stopBtn" disabled>Stop</button>
      </div>
      <div class="status"><span class="dot" id="jobDot"></span><span id="jobStatus">idle</span></div>
      <div class="log" id="log"><span class="muted">No job yet. Enter a goal and press Run.</span></div>
    </section>

    <aside class="panel">
      <h2>Screen</h2>
      <img class="preview" id="screen" alt="latest screen frame" src="/frame?t=0">
      <div class="meta" id="meta"></div>
    </aside>
  </div>
</div>
<script>
const $ = (id) => document.getElementById(id);
let jobId = null, pollTimer = null, frameTimer = null;

function esc(s) { return String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function showLog(evts) {
  const log = $('log');
  if (!evts.length) { log.innerHTML = '<span class="muted">Waiting for events…</span>'; return; }
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  log.innerHTML = evts.map(e => {
    const cls = /blocked|✗|error|denied/.test(e.text) ? 'err' : (e.text.startsWith('goal:') ? 'goal' : '');
    return `<div class="${cls}">${esc(e.text)}</div>`;
  }).join('');
  if (atBottom) log.scrollTop = log.scrollHeight;
}

async function refreshHealth() {
  try {
    const h = await (await fetch('/health')).json();
    $('modelName').textContent = h.model;
    $('dotModel').className = 'dot ' + (h.busy ? 'warn' : (h.capture_ok ? 'ok' : 'bad'));
    $('pillEyes').textContent = 'eyes: ' + h.eyes;
    const p = $('pillPerm'); const d = $('pillPerm') && $('pillPerm').querySelector('.dot');
    const ok = h.screen_recording && h.accessibility;
    $('pillPerm').innerHTML = `<span class="dot ${ok ? 'ok' : 'warn'}"></span>permissions: ` +
      `screen ${h.screen_recording ? 'ok' : 'missing'} · accessibility ${h.accessibility ? 'ok' : 'missing'}`;
    if (!$('mode').dataset.touched) $('mode').value = h.default_mode === 'dry-run' ? 'dry-run' : h.default_mode;
    $('meta').innerHTML =
      `<div><b>Model</b> ${esc(h.model)}</div>` +
      `<div><b>Endpoint</b> ${esc(h.base_url)}</div>` +
      `<div><b>Frame</b> ${h.frame ? h.frame.width + '×' + h.frame.height : 'none'}</div>` +
      (h.capture_error ? `<div style="color:var(--bad)">${esc(h.capture_error)}</div>` : '');
  } catch (e) { $('dotModel').className = 'dot bad'; $('modelName').textContent = 'server unreachable'; }
}

async function pollJob() {
  if (!jobId) return;
  try {
    const j = await (await fetch('/jobs/' + jobId)).json();
    showLog(j.events || []);
    const running = j.status === 'queued' || j.status === 'running';
    $('jobDot').className = 'dot ' + (running ? 'warn' : (j.status === 'done' ? 'ok' : 'bad'));
    $('jobStatus').textContent = running
      ? `${j.status} — ${j.goal}`
      : `${j.status} — ${j.summary || '(no summary)'}`;
    $('runBtn').disabled = running;
    $('stopBtn').disabled = !running;
    if (!running) { clearInterval(pollTimer); pollTimer = null; refreshHealth(); }
  } catch (e) { /* keep polling */ }
}

async function startJob() {
  const goal = $('goal').value.trim();
  if (!goal) { $('goal').focus(); return; }
  $('runBtn').disabled = true;
  $('log').innerHTML = '<span class="muted">Starting…</span>';
  const res = await fetch('/jobs', { method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ goal, mode: $('mode').value }) });
  const data = await res.json();
  if (!res.ok) {
    $('jobDot').className = 'dot bad';
    $('jobStatus').textContent = data.error || 'could not start job';
    $('runBtn').disabled = false;
    return;
  }
  jobId = data.id;
  $('stopBtn').disabled = false;
  clearInterval(pollTimer);
  pollTimer = setInterval(pollJob, 600);
  pollJob(); refreshHealth();
}

async function stopJob() {
  if (!jobId) return;
  $('stopBtn').disabled = true;
  await fetch('/jobs/' + jobId + '/stop', { method: 'POST' });
}

$('runBtn').addEventListener('click', startJob);
$('stopBtn').addEventListener('click', stopJob);
$('mode').addEventListener('change', () => { $('mode').dataset.touched = '1'; });
$('goal').addEventListener('keydown', (e) => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') startJob(); });

function refreshFrame() {
  const img = new Image();
  img.onload = () => { $('screen').src = img.src; };
  img.src = '/frame?t=' + Date.now();
}
refreshHealth(); setInterval(refreshHealth, 4000);
refreshFrame(); frameTimer = setInterval(refreshFrame, 2500);
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "OpenSkydive/" + __version__
    agent: AgentServer = None  # type: ignore[assignment]

    # -- helpers ------------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, obj: Any) -> None:
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"ok": False, "error": message})

    def _read_json(self) -> Optional[dict]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            return None
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def log_message(self, fmt, *args):  # quieter logs, one line each
        import sys
        sys.stderr.write("[server] %s %s\n" % (self.address_string(), fmt % args))

    # -- routes -------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        agent = self.agent
        if path == "/" or path == "/index.html":
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/health":
            self._json(200, agent.health())
            return
        if path == "/frame":
            data = agent.current_frame_bytes()
            if data is None:
                self._error(503, agent.capture_error or "no frame captured yet")
            else:
                self._send(200, data, "image/jpeg")
            return
        if path == "/jobs":
            self._json(200, {"jobs": agent.list_jobs()})
            return
        m = re.fullmatch(r"/jobs/([A-Za-z0-9]+)", path)
        if m:
            job = agent.get_job(m.group(1))
            if job is None:
                self._error(404, "no such job")
            else:
                self._json(200, job.snapshot(full=True))
            return
        self._error(404, "not found")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        agent = self.agent
        if path == "/jobs":
            data = self._read_json()
            if data is None:
                self._error(400, "body must be JSON")
                return
            goal = str(data.get("goal") or "").strip()
            if not goal:
                self._error(400, "goal is required")
                return
            mode = data.get("mode") or agent.settings.get("mode") or "dry-run"
            if mode not in ALLOWED_MODES:
                self._error(400, f"mode must be one of {sorted(ALLOWED_MODES)}")
                return
            if data.get("allow_approval") is not None:
                pass  # reserved
            try:
                job = agent.submit(goal, mode)
            except RuntimeError as exc:
                cur = agent._current
                self._json(409, {"ok": False, "error": str(exc),
                                 "current_job": cur.id if cur else None})
                return
            self._json(201, job.snapshot(full=True))
            return

        if path == "/run":
            data = self._read_json()
            if data is None:
                self._error(400, "body must be JSON")
                return
            goal = str(data.get("goal") or "").strip()
            if not goal:
                self._error(400, "goal is required")
                return
            mode = data.get("mode") or agent.settings.get("mode") or "dry-run"
            if mode not in ALLOWED_MODES:
                self._error(400, f"mode must be one of {sorted(ALLOWED_MODES)}")
                return
            try:
                job = agent.submit(goal, mode)
            except RuntimeError as exc:
                self._error(409, str(exc))
                return
            timeout = float(data.get("timeout") or 300)
            finished = job.done.wait(timeout)
            snap = job.snapshot(full=True)
            if not finished:
                self._json(202, snap)
            else:
                self._json(200 if job.status == "done" else 200, snap)
            return

        m = re.fullmatch(r"/jobs/([A-Za-z0-9]+)/stop", path)
        if m:
            job = agent.get_job(m.group(1))
            if job is None:
                self._error(404, "no such job")
                return
            cur = agent._current
            stopped = False
            if cur is not None and cur.id == job.id:
                stopped = agent.stop_current()
            self._json(200, {"ok": True, "stopped": stopped, "job": job.snapshot(full=False)})
            return

        if path == "/stop":
            stopped = agent.stop_current()
            self._json(200, {"ok": True, "stopped": stopped})
            return

        self._error(404, "not found")


def make_http_server(agent: AgentServer, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = type("OpenSkydiveHandler", (_Handler,), {"agent": agent})
    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), handler)
