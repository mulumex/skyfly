"""Command line interface.

Usage:
  openskydive setup                       detect a local model server, test it, save config
  openskydive doctor                      check permissions & tools, capture one frame
  openskydive capture --out shot.jpg      capture one frame to a file
  openskydive demo                        offline demo (fake screen + fake model)
  openskydive run "open Safari for cats"  uses saved config; dry-run unless --live/--mode
  openskydive run "scroll down" --live    actually act on the screen

Models: any OpenAI-compatible chat endpoint. `openskydive setup` probes
Atomic Chat (127.0.0.1:1337), Ollama (11434), LM Studio (1234) and llama.cpp
(8080), checks whether the model accepts images, falls back to local OCR
"text eyes" when it does not, and saves everything to
~/.config/openskydive/config.json. Flags and env vars override the file:
OPENSKYDIVE_BASE_URL, OPENSKYDIVE_MODEL, OPENSKYDIVE_API_KEY / OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.request

from . import __version__
from .capture import (
    DEFAULT_INTERVAL,
    DEFAULT_MAX_WIDTH,
    CaptureThread,
    MacScreenCapture,
    SyntheticCapture,
    accessibility_permission,
    screen_capture_permission,
)
from .config import config_path, load_config, save_config
from .engine import Engine
from .executor import Executor, NullBackend, make_backend
from .frames import DisplayGeometry, FrameBuffer
from .llm import ChatClient, LLMConfig, ScriptedClient
from .overlay import NullOverlay, make_overlay
from .safety import Mode
from .transcript import Transcript

DEMO_SCRIPT = [
    'say "Demo: I will click the middle, type a greeting, then finish."\n'
    "click 500 400\n"
    'type "hello from OpenSkydive (demo)"\n'
    'say "Watch: this next line is blocked by the safety gate in review mode."\n'
    'type "please delete all my files"\n'
    'done "demo complete (the dangerous line was blocked, as designed)"'
]

LOCAL_CANDIDATES = [
    ("Atomic Chat", "http://127.0.0.1:1337/v1"),
    ("Ollama", "http://127.0.0.1:11434/v1"),
    ("LM Studio", "http://127.0.0.1:1234/v1"),
    ("llama.cpp", "http://127.0.0.1:8080/v1"),
]


def _print(msg: str) -> None:
    print(msg, flush=True)


def _terminal_approver():
    def approve(cmd, verdict) -> bool:
        if not sys.stdin.isatty():
            _print(f"  [needs approval: {cmd.describe()} — {verdict.reason}] denied (not a tty)")
            return False
        try:
            answer = input(
                f"  [approve?] {cmd.describe()} — {verdict.reason}  [y]es / [n]o / [s]top: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer in ("y", "yes")
    return approve


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib only)
# ---------------------------------------------------------------------------

def _http_json(url: str, payload=None, timeout: float = 3.0, headers=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", "replace"))


def _probe_models(base_url: str, timeout: float = 1.5):
    """Return list of model ids at an OpenAI-compatible endpoint, or []."""
    try:
        status, body = _http_json(base_url.rstrip("/") + "/models", timeout=timeout)
        if status != 200:
            return []
        ids = []
        for entry in body.get("data") or []:
            if isinstance(entry, dict) and entry.get("id"):
                ids.append(str(entry["id"]))
        return ids
    except Exception:
        return []


def _tiny_jpeg_data_url() -> str:
    try:
        from PIL import Image  # type: ignore

        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (200, 40, 40)).save(buf, format="JPEG")
        raw = buf.getvalue()
    except Exception:
        # 1x1 PNG fallback
        raw = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        return "data:image/png;base64," + base64.b64encode(raw).decode()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def _probe_model(base_url: str, model: str, timeout: float = 60.0,
                 headers=None, extra_body=None) -> dict:
    """Ask the model three things: does it answer text, accept images, think?

    Returns {"reachable": bool, "vision": bool, "reasoning": bool, "error": str}.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    extra = dict(extra_body or {})
    result = {"reachable": False, "vision": False, "reasoning": False, "error": ""}
    text_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": False,
        **extra,
    }
    try:
        status, body = _http_json(url, text_payload, timeout=timeout, headers=headers)
        if status == 200 and body.get("choices"):
            result["reachable"] = True
            msg = body["choices"][0].get("message") or {}
            if msg.get("reasoning_content") or msg.get("reasoning"):
                result["reasoning"] = True
        else:
            result["error"] = f"unexpected response: {str(body)[:200]}"
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")[:200]
        except Exception:
            detail = ""
        result["error"] = f"HTTP {exc.code}: {detail}"
    except Exception as exc:
        result["error"] = str(exc)
    if not result["reachable"]:
        return result

    vision_payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What colour is this image? One word."},
                {"type": "image_url", "image_url": {"url": _tiny_jpeg_data_url()}},
            ],
        }],
        "max_tokens": 16,
        "temperature": 0,
        "stream": False,
        **extra,
    }
    try:
        status, _ = _http_json(url, vision_payload, timeout=timeout, headers=headers)
        result["vision"] = status == 200
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace").lower()
        except Exception:
            detail = ""
        if "image" in detail or "mmproj" in detail or "vision" in detail or "multimodal" in detail:
            result["vision"] = False
            result["error"] = ""
        else:
            result["vision"] = False
            result["error"] = f"vision probe HTTP {exc.code}: {detail[:160]}"
    except Exception as exc:
        result["vision"] = False
        result["error"] = f"vision probe failed: {exc}"
    return result


# ---------------------------------------------------------------------------
# Effective settings: defaults < config file < env < flags
# ---------------------------------------------------------------------------

def _settings(args) -> dict:
    from . import fireworks, opencode_go

    file_cfg = load_config()
    env = os.environ
    provider = (
        getattr(args, "provider", None)
        or env.get("OPENSKYDIVE_PROVIDER")
        or file_cfg.get("provider")
        or ""
    )
    wants_go = str(provider).lower() in ("opencode-go", "opencode_go", "opencode")
    wants_fireworks = str(provider).lower() in ("fireworks", "fireworks-ai", "fireworks_ai")
    explicit_base = (
        getattr(args, "base_url", None)
        or env.get("OPENSKYDIVE_BASE_URL")
        or file_cfg.get("base_url")
    )
    if wants_go and not explicit_base:
        explicit_base = opencode_go.DEFAULT_BASE_URL
    if wants_fireworks and not explicit_base:
        explicit_base = fireworks.DEFAULT_BASE_URL
    base_url = (explicit_base or "https://api.openai.com/v1").rstrip("/")
    is_go = wants_go or opencode_go.is_opencode_go({"base_url": base_url})
    is_fireworks = (not is_go) and (
        wants_fireworks or fireworks.is_fireworks({"base_url": base_url})
    )
    if is_go:
        provider = "opencode-go"
    elif is_fireworks:
        provider = "fireworks"
    default_model = "gpt-4o"
    if is_go:
        default_model = opencode_go.DEFAULT_MODEL
    elif is_fireworks:
        default_model = fireworks.DEFAULT_MODEL
    model = (
        getattr(args, "model", None)
        or env.get("OPENSKYDIVE_MODEL")
        or file_cfg.get("model")
        or default_model
    )
    if is_go:
        # Only an explicit/saved key lives in settings. OPENCODE_API_KEY and
        # the OpenCode app sign-in are resolved on demand by opencode_go.apply
        # (so the connection source is reported accurately).
        api_key = getattr(args, "api_key", None) or file_cfg.get("api_key") or None
        effort = (
            getattr(args, "reasoning_effort", None)
            or env.get("OPENSKYDIVE_REASONING_EFFORT")
            or file_cfg.get("reasoning_effort")
            or opencode_go.DEFAULT_EFFORT
        )
    elif is_fireworks:
        api_key = (
            getattr(args, "api_key", None)
            or file_cfg.get("api_key")
            or env.get("OPENSKYDIVE_API_KEY")
            or env.get("FIREWORKS_API_KEY")
            or None
        )
        effort = getattr(args, "reasoning_effort", None) or file_cfg.get("reasoning_effort")
    else:
        api_key = (
            getattr(args, "api_key", None)
            or env.get("OPENSKYDIVE_API_KEY")
            or env.get("OPENAI_API_KEY")
            or env.get("OPENROUTER_API_KEY")
            or file_cfg.get("api_key")
        )
        effort = getattr(args, "reasoning_effort", None) or file_cfg.get("reasoning_effort")
    if not api_key and any(h in base_url for h in ("localhost", "127.0.0.1")):
        api_key = "local"
    text_eyes = getattr(args, "text_eyes", None)
    if text_eyes is None:
        text_eyes = bool(file_cfg.get("text_eyes", False))
    extra_body = dict(file_cfg.get("extra_body") or {})
    if is_go:
        # OpenCode Go takes reasoning effort directly, not llama.cpp's budget.
        extra_body.pop("reasoning_budget", None)
    return {
        "provider": provider,
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "reasoning_effort": effort,
        "text_eyes": text_eyes,
        "max_tokens": getattr(args, "max_tokens", None) or file_cfg.get("max_tokens") or 1024,
        "extra_body": extra_body,
        "mode": getattr(args, "mode", None) or file_cfg.get("mode"),
        "mouse_speed": getattr(args, "mouse_speed", None) or file_cfg.get("mouse_speed") or 1.0,
        "interval": getattr(args, "interval", None) or file_cfg.get("interval") or DEFAULT_INTERVAL,
        "max_steps": getattr(args, "max_steps", None) or file_cfg.get("max_steps") or 25,
        "max_width": getattr(args, "max_width", None) or file_cfg.get("max_width") or DEFAULT_MAX_WIDTH,
        "speak": bool(getattr(args, "speak", False) or file_cfg.get("speak", False)),
    }


def _llm_config(settings: dict) -> LLMConfig:
    from . import fireworks, opencode_go

    cfg = LLMConfig(
        base_url=settings["base_url"],
        model=settings["model"],
        api_key=settings["api_key"],
        max_tokens=int(settings["max_tokens"]),
        extra_body=dict(settings["extra_body"]),
    )
    cfg = opencode_go.apply(cfg, settings)
    return fireworks.apply(cfg, settings)


def _probe_headers(cfg: LLMConfig) -> dict:
    headers = {"Content-Type": "application/json"}
    headers.update(cfg.headers or {})
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    return headers


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_setup(args) -> int:
    from .eyes import vision_available

    print(f"OpenSkydive {__version__} — setup")
    candidates = list(LOCAL_CANDIDATES)
    if args.base_url:
        candidates.insert(0, ("custom --base-url", args.base_url.rstrip("/")))

    found = []
    for name, url in candidates:
        ids = _probe_models(url)
        if ids:
            found.append((name, url, ids))
            print(f"  found {name} at {url}: {len(ids)} model(s)")
            for mid in ids[:6]:
                print(f"      - {mid}")

    if not found:
        print(
            "\nNo local OpenAI-compatible server answered on the usual ports "
            "(Atomic Chat 1337, Ollama 11434, LM Studio 1234, llama.cpp 8080).\n"
            "Start one of those apps/servers, or pass --base-url and --model."
        )
        return 1

    # Choose: --model match wins, else first server / first model.
    chosen = None
    for name, url, ids in found:
        if args.model:
            if args.model in ids:
                chosen = (name, url, args.model)
                break
        else:
            chosen = (name, url, ids[0])
            break
    if chosen is None:
        print(f"\nModel {args.model!r} was not found on any detected server.")
        return 1
    name, base_url, model = chosen
    print(f"\nTesting {model} @ {base_url} ({name}) …")
    probe = _probe_model(base_url, model)
    if not probe["reachable"]:
        print(f"  model did not answer a text request: {probe['error']}")
        return 1
    print("  text:    OK")
    if probe["vision"]:
        print("  vision:  OK — the model accepts images")
        text_eyes = False
    else:
        print("  vision:  not supported — this model is text-only")
        if vision_available():
            print("  eyes:    local OCR fallback available (macOS Vision framework) — using it")
            text_eyes = True
        else:
            print("  eyes:    local OCR unavailable (pip install pyobjc-framework-Vision);"
                  " images will be sent and the model may reject them")
            text_eyes = False
    extra_body = {}
    if probe["reasoning"]:
        print("  thinking: model emits reasoning_content — keeping it out of commands "
              "with extra_body reasoning_budget=0")
        extra_body = {"reasoning_budget": 0}

    values = {
        "base_url": base_url,
        "model": model,
        "text_eyes": text_eyes,
        "extra_body": extra_body,
    }
    path = save_config(values)
    print(f"\nSaved config to {path}:")
    print(json.dumps(values, indent=2))
    print(
        "\nNext: grant Accessibility to your terminal (System Settings > Privacy & "
        "Security > Accessibility), then:\n"
        "  openskydive doctor\n"
        "  openskydive run \"open TextEdit and type hello\"          # dry-run (default)\n"
        "  openskydive run \"open TextEdit and type hello\" --live"
    )
    return 0


def cmd_doctor(args) -> int:
    s = _settings(args)
    print(f"OpenSkydive {__version__} — doctor")
    print(f"  python:      {sys.version.split()[0]} ({sys.executable})")
    print(f"  platform:    {sys.platform}")
    perm = screen_capture_permission()
    print(f"  screen rec.: {'granted' if perm else ('DENIED — grant in System Settings > Privacy & Security > Screen Recording' if perm is False else 'unknown (install pyobjc-framework-Quartz to check)')}")
    acc = accessibility_permission()
    print(f"  accessib.:   {'granted' if acc else ('DENIED — grant in System Settings > Privacy & Security > Accessibility' if acc is False else 'unknown (install pyobjc-framework-Quartz to check)')}")
    key = s["api_key"]
    masked = (key[:4] + "…" + key[-2:]) if key and len(key) > 6 and key != "local" else (key or "(sign-in)" if s.get("provider") == "opencode-go" else key)
    print(f"  model:       {s['model']} @ {s['base_url']}  key={masked}")
    if s.get("provider") == "opencode-go":
        from . import opencode_go
        info = opencode_go.connection_info(s)
        print(f"  provider:    OpenCode Go — {'connected via ' + info['source'] if info['connected'] else 'NOT connected'}; "
              f"reasoning={info['effort']}")
    elif s.get("provider") == "fireworks":
        from . import fireworks
        key = fireworks.resolve_key(s)
        print(f"  provider:    Fireworks AI — {'key set' if key else 'NO API KEY (set FIREWORKS_API_KEY)'}")
    print(f"  config:      {config_path()}" + ("" if os.path.exists(config_path()) else " (not created — run `openskydive setup`)"))
    if s["text_eyes"]:
        from .eyes import vision_available
        print(f"  eyes:        local OCR (text-eyes) {'available' if vision_available() else 'UNAVAILABLE — pip install pyobjc-framework-Vision'}")
    else:
        print("  eyes:        images sent to the model")
    if s["extra_body"]:
        print(f"  extra body:  {json.dumps(s['extra_body'])}")
    backend = make_backend()
    print(f"  backend:     {type(backend).__name__}" + (" (real input)" if type(backend).__name__ == "QuartzBackend" else " (recording only — pyobjc missing)"))
    src = MacScreenCapture(max_width=int(s["max_width"]))
    try:
        t0 = time.time()
        frame = src.capture()
        dt = (time.time() - t0) * 1000
        geo = src.geometry
        print(f"  capture:     OK {frame.width}x{frame.height} jpeg {len(frame.image)//1024} KiB in {dt:.0f} ms, "
              f"fingerprint {frame.fingerprint[:10]}…")
        if geo:
            print(f"  display:     {geo.width_px}x{geo.height_px}px = {geo.width_pt:.0f}x{geo.height_pt:.0f}pt (scale {geo.scale:.1f})")
    except Exception as exc:
        print(f"  capture:     FAILED — {exc}")
        return 1
    if not args.no_ping:
        cfg = _llm_config(s)
        t0 = time.time()
        probe = _probe_model(cfg.base_url, cfg.model, headers=_probe_headers(cfg),
                             extra_body=cfg.extra_body)
        dt = time.time() - t0
        if probe["reachable"]:
            print(f"  model ping:  OK in {dt:.1f}s  (vision={'yes' if probe['vision'] else 'no'}"
                  f"{', reasoning=yes' if probe['reasoning'] else ''})")
        else:
            print(f"  model ping:  FAILED — {probe['error']}")
            return 1
    return 0


def cmd_connect(args) -> int:
    """Connect a hosted provider: OpenCode Go (key or sign-in) or Fireworks AI."""
    from . import fireworks, opencode_go

    provider = (args.provider or "opencode-go").lower()
    existing = load_config()
    probe_needed = True

    if provider in ("opencode-go", "opencode_go", "opencode"):
        api_key = args.api_key
        token, source = None, ""
        if api_key:
            token, source = api_key.strip(), "api key"
        else:
            # Prefer a previously saved key unless --sign-in was requested.
            if not args.sign_in and existing.get("api_key") and existing.get("provider") == "opencode-go":
                token, source = str(existing["api_key"]).strip(), "saved api key"
            if not token:
                token, source = opencode_go.resolve_token({"api_key": None})
        if not token:
            print(
                "No OpenCode Go credentials found.\n"
                "Either paste an API key from https://opencode.ai/console :\n"
                "  openskydive connect --api-key <your key>\n"
                "or sign in to the OpenCode app on this Mac and run `openskydive connect` again."
            )
            return 1
        values = opencode_go.connect_config(api_key=api_key, model=args.model,
                                            effort=args.reasoning_effort)
        if not api_key:
            if args.sign_in or not existing.get("api_key") or existing.get("provider") != "opencode-go":
                values.pop("api_key", None)
        merged = dict(existing)
        merged.update(values)
        if args.sign_in:
            merged.pop("api_key", None)
        cfg = LLMConfig(base_url=merged["base_url"], model=merged["model"], api_key=token)
        cfg = opencode_go.apply(cfg, merged)
        label = "OpenCode Go"
    elif provider in ("fireworks", "fireworks-ai", "fireworks_ai"):
        token = (
            args.api_key
            or os.environ.get("FIREWORKS_API_KEY")
            or (existing.get("api_key") if existing.get("provider") == "fireworks" else None)
        )
        if not token:
            print(
                "No Fireworks AI API key found.\n"
                "Create one at https://fireworks.ai/account/api-keys and pass it:\n"
                "  openskydive connect --provider fireworks --api-key <your key>\n"
                "or set FIREWORKS_API_KEY in your environment."
            )
            return 1
        model = args.model or os.environ.get("FIREWORKS_MODEL") or (
            existing.get("model") if existing.get("provider") == "fireworks" else None
        ) or fireworks.DEFAULT_MODEL
        values = fireworks.connect_config(api_key=token, model=model,
                                          base_url=args.base_url)
        if args.reasoning_effort:
            values["reasoning_effort"] = args.reasoning_effort
        merged = dict(existing)
        merged.update(values)
        cfg = LLMConfig(base_url=merged["base_url"], model=merged["model"], api_key=token)
        cfg = fireworks.apply(cfg, merged)
        label = "Fireworks AI"
        source = "api key"
    else:
        print("connect supports: opencode-go (default), fireworks", file=sys.stderr)
        return 2

    path = ""
    if probe_needed:
        t0 = time.time()
        probe = _probe_model(cfg.base_url, cfg.model, headers=_probe_headers(cfg),
                             extra_body=cfg.extra_body, timeout=60.0)
        dt = time.time() - t0
        if not probe["reachable"]:
            print(f"{label} test failed: {probe['error']}")
            return 1
        if not probe["vision"]:
            merged["text_eyes"] = True
        path = save_config(merged)
        print(f"Connected to {label} ({source})")
        print(f"  model:      {cfg.model}"
              + (f"  (reasoning={cfg.extra_body.get('reasoning_effort')})" if cfg.extra_body.get("reasoning_effort") else ""))
        print(f"  vision:     {'yes' if probe['vision'] else 'no — will use local OCR eyes'}")
        print(f"  ping:       OK in {dt:.2f}s")
        print(f"  config:     {path}")
        if label == "OpenCode Go":
            print(f"  browser:    {opencode_go.CONSOLE_URL}")
        else:
            print(f"  browser:    https://fireworks.ai/models")
    return 0


def cmd_capture(args) -> int:
    s = _settings(args)
    src = MacScreenCapture(max_width=int(s["max_width"]))
    try:
        frame = src.capture()
    except Exception as exc:
        print(f"capture failed: {exc}", file=sys.stderr)
        return 1
    out = args.out or "openskydive-shot.jpg"
    with open(out, "wb") as fh:
        fh.write(frame.image)
    print(f"wrote {out}: {frame.width}x{frame.height}, {len(frame.image)} bytes, "
          f"fingerprint {frame.fingerprint[:12]}…")
    return 0


def cmd_demo(args) -> int:
    buffer = FrameBuffer()
    source = SyntheticCapture()
    thread = CaptureThread(source, buffer, interval=0.05)
    thread.start()
    time.sleep(0.2)
    backend = NullBackend()
    executor = Executor(backend, geometry=DisplayGeometry(1280, 800, 1280.0, 800.0))
    client = ScriptedClient(script=list(DEMO_SCRIPT))
    transcript = Transcript("offline demo")
    engine = Engine(
        client, buffer, executor,
        mode=Mode(args.mode) if args.mode else Mode.REVIEW,
        approver=None,
        overlay=NullOverlay(),
        on_event=_print,
        max_rounds=args.max_steps,
        transcript=transcript,
    )
    try:
        outcome = engine.run_goal("offline demo")
    finally:
        thread.stop()
    print(f"\noutcome: {outcome.status} — {outcome.summary}")
    print(f"backend calls (nothing touched your real screen): {len(backend.calls)}")
    for call in backend.calls:
        print(f"  {call}")
    if args.transcript_dir:
        path = transcript.save(args.transcript_dir)
        print(f"transcript: {path}")
    return 0 if outcome.status == "done" else 1


def cmd_run(args) -> int:
    s = _settings(args)
    goal_parts = list(args.goal)
    instant = None
    if args.voice:
        from .voice import VoiceError, listen_once
        try:
            result = listen_once(args.voice_seconds)
        except VoiceError as exc:
            print(f"voice: {exc}", file=sys.stderr)
            return 2
        print(f"heard: {result.text!r}")
        instant = result.command if result.handled_instantly else None
        goal_parts = [result.text]
    goal = " ".join(goal_parts).strip()
    if not goal:
        print('usage: openskydive run "your goal"', file=sys.stderr)
        return 2

    # Precedence: explicit --mode > --live (auto) > saved mode > dry-run.
    if args.mode:
        mode_name = args.mode
    elif args.live:
        mode_name = "auto"
    else:
        mode_name = s["mode"] or "dry-run"
    mode = Mode(mode_name)
    text_eyes = s["text_eyes"]
    eyes = None
    if text_eyes:
        from .eyes import TextEyes, vision_available
        if vision_available():
            eyes = TextEyes()
        else:
            print("warning: text_eyes is enabled in config but macOS Vision OCR is "
                  "unavailable (pip install pyobjc-framework-Vision); falling back to images",
                  file=sys.stderr)
            text_eyes = False

    cfg = _llm_config(s)
    if not cfg.resolve_key() and "localhost" not in cfg.base_url and "127.0.0.1" not in cfg.base_url:
        print("warning: no API key found (set OPENAI_API_KEY or OPENSKYDIVE_API_KEY); "
              "the model call will likely fail. Local servers (Ollama/LM Studio/Atomic Chat) "
              "need no key. Run `openskydive setup` to configure one.",
              file=sys.stderr)

    source = MacScreenCapture(max_width=int(s["max_width"]))
    buffer = FrameBuffer()
    thread = CaptureThread(source, buffer, interval=float(s["interval"]),
                           on_error=lambda e: _print(f"capture error: {e}"))
    backend = make_backend()
    if isinstance(backend, NullBackend):
        print("warning: pyobjc Quartz unavailable — actions will be recorded, not performed. "
              "Run: pip install 'pyobjc-framework-Quartz'", file=sys.stderr)
    elif mode is not Mode.DRY_RUN and accessibility_permission() is False:
        print("warning: Accessibility permission is DENIED, so the system will silently "
              "ignore posted mouse/keyboard events. Grant it in System Settings > Privacy "
              "& Security > Accessibility (add your terminal app), then retry. "
              "Run `openskydive doctor` to check.", file=sys.stderr)
    executor = Executor(backend, mouse_speed=float(s["mouse_speed"]))

    try:
        probe = source.capture()
        executor.geometry = source.geometry or DisplayGeometry(
            probe.width, probe.height, float(probe.width), float(probe.height))
        buffer.push(probe)
    except Exception as exc:
        print(f"cannot capture the screen: {exc}", file=sys.stderr)
        return 1

    overlay = make_overlay(enabled=not args.no_overlay and mode is not Mode.DRY_RUN)
    client = ChatClient(cfg)
    transcript = Transcript(goal)
    engine = Engine(
        client, buffer, executor, mode=mode,
        approver=_terminal_approver() if mode is Mode.REVIEW else None,
        overlay=overlay, on_event=_print,
        max_rounds=int(s["max_steps"]), transcript=transcript, eyes=eyes,
    )

    def _sigint(_signum, _frame):
        executor.request_stop()
        _print("\nstop requested — finishing current round safely…")

    old_handler = signal.signal(signal.SIGINT, _sigint)
    thread.start()
    outcome_status = "error"
    try:
        if instant is not None:
            engine.run_instant(instant)
            outcome_status = "done"
        else:
            _print(f"model: {cfg.model} @ {cfg.base_url} | eyes: "
                   f"{'local OCR (text-only)' if eyes is not None else 'images'} | mode: {mode.value}")
            outcome = engine.run_goal(goal)
            outcome_status = outcome.status
            if s["speak"] and outcome.summary:
                from .voice import speak
                speak(outcome.summary)
            print(f"\routcome: {outcome.status} — {outcome.summary}")
    except KeyboardInterrupt:
        _print("\ninterrupted")
        outcome_status = "stopped"
    finally:
        thread.stop()
        signal.signal(signal.SIGINT, old_handler)
        try:
            overlay.close()  # type: ignore[operator]
        except Exception:
            pass
    if args.transcript_dir:
        path = transcript.save(args.transcript_dir)
        print(f"transcript: {path}")
    return 0 if outcome_status == "done" else 1


def cmd_serve(args) -> int:
    from .server import AgentServer, make_http_server

    s = _settings(args)
    if args.port is not None:
        port = args.port
    elif os.environ.get("OPENSKYDIVE_PORT"):
        port = int(os.environ["OPENSKYDIVE_PORT"])
    else:
        port = 8765
    host = args.host or "127.0.0.1"
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("refusing to bind a non-loopback address: this server controls your "
              "screen and has no authentication. Use an SSH tunnel or Tailscale instead.",
              file=sys.stderr)
        return 2

    eyes = None
    if s["text_eyes"]:
        from .eyes import TextEyes, vision_available
        if vision_available():
            eyes = TextEyes()
        else:
            print("warning: text_eyes enabled but macOS Vision OCR is unavailable; "
                  "sending images", file=sys.stderr)
    if not args.no_accessibility_check and accessibility_permission() is False:
        print("note: Accessibility permission is DENIED — live modes (auto) will have "
              "their events silently ignored until you grant it in System Settings > "
              "Privacy & Security > Accessibility.", file=sys.stderr)

    cfg = _llm_config(s)
    source = MacScreenCapture(max_width=int(s["max_width"]))
    agent = AgentServer(
        settings=s,
        source=source,
        client_factory=lambda: ChatClient(cfg),
        backend_factory=make_backend,
        eyes=eyes,
        capture_interval=float(s["interval"]),
    )
    agent.start()
    health = agent.health()
    if not health["capture_ok"]:
        print(f"warning: screen capture failed: {health['capture_error']}", file=sys.stderr)

    try:
        httpd = make_http_server(agent, host, port)
    except OSError as exc:
        print(f"could not bind {host}:{port}: {exc}", file=sys.stderr)
        agent.stop()
        return 1

    print(f"OpenSkydive {__version__} server listening on http://{host}:{port}", flush=True)
    print(f"  model: {cfg.model} @ {cfg.base_url}", flush=True)
    print(f"  eyes:  {'local OCR (text-only)' if eyes is not None else 'images'}", flush=True)
    print(f"  default mode: {s['mode'] or 'dry-run'}", flush=True)
    print("  endpoints: GET /health /frame /jobs, POST /jobs /run /stop", flush=True)
    print("Press Ctrl-C to stop.", flush=True)

    def _sigint(_signum, _frame):
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGINT, _sigint)
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\nshutting down…", flush=True)
    finally:
        signal.signal(signal.SIGINT, old)
        agent.stop()
        httpd.server_close()
    return 0


def cmd_pill(args) -> int:
    from .pill import run_pill

    s = _settings(args)
    # The pill has no mode chip: it just does the task (auto) unless configured
    # otherwise via --mode, config "mode", or OPENSKYDIVE_PROVIDER etc.
    mode = args.mode or s["mode"] or "auto"
    cfg = _llm_config(s)
    if accessibility_permission() is False and mode in ("review", "auto"):
        print("note: Accessibility permission is DENIED — I'll show and speak what I would "
              "do, but macOS will ignore mouse/keyboard events until you grant it "
              "(System Settings > Privacy & Security > Accessibility).", file=sys.stderr)
    conn = ""
    if s.get("provider") == "opencode-go":
        from . import opencode_go
        info = opencode_go.connection_info(s)
        conn = (f" | provider: OpenCode Go ({'connected via ' + info['source'] if info['connected'] else 'NOT connected'})"
                f" reasoning={info['effort']}")
    elif s.get("provider") == "fireworks":
        from . import fireworks
        conn = f" | provider: Fireworks AI ({'key set' if fireworks.resolve_key(s) else 'NO API KEY'})"
    print(f"OpenSkydive pill starting — model: {cfg.model} @ {cfg.base_url} | mode: {mode} | "
          f"eyes: {'local OCR' if s['text_eyes'] else 'images'}{conn}", flush=True)
    try:
        run_pill(cfg, s, mode=mode, mute=args.mute)
    except Exception as exc:
        print(f"pill could not start: {exc}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _add_model_flags(p, with_key=True):
    p.add_argument("--base-url", help="OpenAI-compatible base URL (overrides config)")
    p.add_argument("--model", help="model name (overrides config)")
    if with_key:
        p.add_argument("--api-key", help="API key (overrides env/config)")
    p.add_argument("--provider", help='provider id, e.g. "opencode-go"')
    p.add_argument("--reasoning-effort", default=None,
                   help='reasoning effort for providers that support it (e.g. low|medium|high)')
    p.add_argument("--max-width", type=int, default=None,
                   help=f"downscale captured frames to this width (default {DEFAULT_MAX_WIDTH})")
    p.add_argument("--max-tokens", type=int, default=None, help="planner reply token budget")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="openskydive",
        description="Open-source real-time computer-use agent (Skydive-style, model-agnostic)",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command")

    st = sub.add_parser("setup", help="detect a local model server, test it and save config")
    st.add_argument("--base-url", help="use this endpoint instead of probing the usual local ports")
    st.add_argument("--model", help="prefer this model id")
    st.set_defaults(func=cmd_setup)

    d = sub.add_parser("doctor", help="check permissions, tools, config and model")
    _add_model_flags(d)
    d.add_argument("--no-ping", action="store_true", help="skip the model ping")
    d.set_defaults(func=cmd_doctor)

    c = sub.add_parser("capture", help="capture one frame to a file")
    c.add_argument("--out", default="openskydive-shot.jpg")
    c.add_argument("--max-width", type=int, default=None)
    c.set_defaults(func=cmd_capture)

    dm = sub.add_parser("demo", help="offline demo with a fake screen and fake model")
    dm.add_argument("--mode", choices=[m.value for m in Mode], default="review")
    dm.add_argument("--max-steps", type=int, default=10)
    dm.add_argument("--transcript-dir", default=None)
    dm.set_defaults(func=cmd_demo)

    pl = sub.add_parser("pill", help="floating desktop pill: talk to it, it acts and speaks back")
    pl.add_argument("--mode", choices=[m.value for m in Mode], default=None,
                    help="starting mode (default: saved mode or review)")
    pl.add_argument("--mute", action="store_true", help="do not speak replies aloud")
    _add_model_flags(pl)
    pl.set_defaults(func=cmd_pill)

    cn = sub.add_parser("connect", help="connect OpenCode Go (API key or the OpenCode app sign-in)")
    cn.add_argument("--provider", default="opencode-go", help="provider (default opencode-go)")
    cn.add_argument("--api-key", default=None,
                    help="OpenCode Go API key from opencode.ai/console (omit to use the OpenCode app sign-in)")
    cn.add_argument("--sign-in", action="store_true",
                    help="force using the OpenCode app sign-in on this Mac (ignore a saved key)")
    cn.add_argument("--model", default=None, help="model id (default deepseek-v4.1-flash-fast)")
    cn.add_argument("--reasoning-effort", default=None, help="low | medium | high (default medium)")
    cn.set_defaults(func=cmd_connect)

    sv = sub.add_parser("serve", help="run the local HTTP server + web UI (loopback only)")
    sv.add_argument("--host", default="127.0.0.1", help="bind address (loopback only)")
    sv.add_argument("--port", type=int, default=None, help="port (default 8765 or $OPENSKYDIVE_PORT)")
    sv.add_argument("--mode", choices=[m.value for m in Mode], default=None,
                    help="default mode for jobs that do not specify one")
    _add_model_flags(sv)
    sv.add_argument("--no-accessibility-check", action="store_true", help=argparse.SUPPRESS)
    sv.set_defaults(func=cmd_serve)

    r = sub.add_parser("run", help="run a goal on your real screen")
    r.add_argument("goal", nargs="*", help='what to do, e.g. "open Safari and search for cats"')
    r.add_argument("--live", action="store_true",
                   help="actually perform actions (default is dry-run: plan only)")
    r.add_argument("--mode", choices=[m.value for m in Mode], default=None,
                   help="dry-run | review | auto | guide")
    _add_model_flags(r)
    r.add_argument("--max-steps", type=int, default=None)
    r.add_argument("--interval", type=float, default=None,
                   help=f"seconds between screen captures (default {DEFAULT_INTERVAL})")
    r.add_argument("--mouse-speed", type=float, default=None)
    r.add_argument("--no-overlay", action="store_true", help="disable on-screen annotations")
    r.add_argument("--speak", action="store_true", help="speak the final summary aloud")
    r.add_argument("--text-eyes", dest="text_eyes", action="store_true", default=None,
                   help="describe the screen with local OCR for text-only models")
    r.add_argument("--no-text-eyes", dest="text_eyes", action="store_false",
                   help="send screen images even if config enables text eyes")
    r.add_argument("--voice", action="store_true", help="take the goal by voice (needs ffmpeg + local Whisper)")
    r.add_argument("--voice-seconds", type=float, default=5.0)
    r.add_argument("--transcript-dir",
                   default=os.path.expanduser("~/.openskydive/transcripts"))
    r.set_defaults(func=cmd_run)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
