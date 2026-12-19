"""Command line interface.

Usage:
  openskydive doctor                      check permissions & tools, capture one frame
  openskydive capture --out shot.jpg      capture one frame to a file
  openskydive demo                        offline demo (fake screen + fake model)
  openskydive run "open Safari and search for cats" --live
  openskydive run "scroll down"           dry-run by default: plans, touches nothing

Models: any OpenAI-compatible chat endpoint. Set OPENSKYDIVE_BASE_URL,
OPENSKYDIVE_MODEL and OPENSKYDIVE_API_KEY (or OPENAI_API_KEY), e.g.
  - OpenAI:        https://api.openai.com/v1            gpt-4o
  - OpenRouter:    https://openrouter.ai/api/v1         <vendor/model>
  - Ollama:        http://127.0.0.1:11434/v1            llama3.2-vision
  - LM Studio:     http://127.0.0.1:1234/v1             <local model>
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time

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


def _load_config(args) -> LLMConfig:
    cfg = LLMConfig.from_env()
    if getattr(args, "base_url", None):
        cfg.base_url = args.base_url.rstrip("/")
    if getattr(args, "model", None):
        cfg.model = args.model
    if getattr(args, "api_key", None):
        cfg.api_key = args.api_key
    elif getattr(args, "api_key_env", None):
        cfg.api_key = os.environ.get(args.api_key_env)
    return cfg


def cmd_doctor(args) -> int:
    print(f"OpenSkydive {__version__} — doctor")
    print(f"  python:      {sys.version.split()[0]} ({sys.executable})")
    print(f"  platform:    {sys.platform}")
    perm = screen_capture_permission()
    print(f"  screen rec.: {'granted' if perm else ('DENIED — grant in System Settings > Privacy & Security > Screen Recording' if perm is False else 'unknown (install pyobjc-framework-Quartz to check)')}")
    acc = accessibility_permission()
    print(f"  accessib.:   {'granted' if acc else ('DENIED — grant in System Settings > Privacy & Security > Accessibility' if acc is False else 'unknown (install pyobjc-framework-Quartz to check)')}")
    cfg = _load_config(args)
    key = cfg.resolve_key()
    masked = (key[:4] + "…" + key[-2:]) if key and len(key) > 6 else ("(none)" if not key else "***")
    print(f"  model:       {cfg.model} @ {cfg.base_url}  key={masked}")
    backend = make_backend()
    print(f"  backend:     {type(backend).__name__}" + (" (real input!)" if type(backend).__name__ == "QuartzBackend" else " (recording only — pyobjc missing)"))
    # One real capture attempt.
    src = MacScreenCapture(max_width=args.max_width)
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
    print("  ready. Try: openskydive run \"what is on my screen?\"  (dry-run by default)")
    return 0


def cmd_capture(args) -> int:
    src = MacScreenCapture(max_width=args.max_width)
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
    time.sleep(0.2)  # let a few frames arrive
    backend = NullBackend()
    executor = Executor(backend, geometry=DisplayGeometry(1280, 800, 1280.0, 800.0))
    client = ScriptedClient(script=list(DEMO_SCRIPT))
    transcript = Transcript("offline demo")
    engine = Engine(
        client, buffer, executor,
        mode=Mode(args.mode) if args.mode else Mode.REVIEW,
        approver=None,  # sensitive actions are denied without an approver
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
    goal_parts = list(args.goal)
    if args.voice:
        from .voice import VoiceError, instant_command, listen_once
        try:
            result = listen_once(args.voice_seconds)
        except VoiceError as exc:
            print(f"voice: {exc}", file=sys.stderr)
            return 2
        print(f"heard: {result.text!r}")
        if result.command is not None and result.handled_instantly:
            # Fast path needs a backend/executor; fall through with instant run.
            goal_parts = [result.text]
            args._instant = result.command  # type: ignore[attr-defined]
        else:
            goal_parts = [result.text]
    goal = " ".join(goal_parts).strip()
    if not goal:
        print("usage: openskydive run \"your goal\"", file=sys.stderr)
        return 2

    mode = Mode(args.mode) if args.mode else (Mode.AUTO if args.live else Mode.DRY_RUN)
    cfg = _load_config(args)
    if not cfg.resolve_key() and "localhost" not in cfg.base_url and "127.0.0.1" not in cfg.base_url:
        print("warning: no API key found (set OPENAI_API_KEY or OPENSKYDIVE_API_KEY); "
              "the model call will likely fail. Local servers (Ollama/LM Studio) need no key.",
              file=sys.stderr)

    source = MacScreenCapture(max_width=args.max_width)
    buffer = FrameBuffer()
    thread = CaptureThread(source, buffer, interval=args.interval,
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
    executor = Executor(backend, mouse_speed=args.mouse_speed)

    # Fail fast with a clear message if we cannot see the screen.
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
        max_rounds=args.max_steps, transcript=transcript,
    )

    def _sigint(_signum, _frame):
        executor.request_stop()
        _print("\nstop requested — finishing current round safely…")

    old_handler = signal.signal(signal.SIGINT, _sigint)
    thread.start()
    try:
        instant = getattr(args, "_instant", None)
        if instant is not None:
            engine.run_instant(instant)
            outcome_status = "done"
        else:
            outcome = engine.run_goal(goal)
            outcome_status = outcome.status
            if args.speak and outcome.summary:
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
    return 0 if outcome_status in ("done",) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="openskydive",
        description="Open-source real-time computer-use agent (Skydive-style, model-agnostic)",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command")

    d = sub.add_parser("doctor", help="check permissions, tools and capture one frame")
    d.add_argument("--base-url"); d.add_argument("--model"); d.add_argument("--api-key")
    d.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    d.set_defaults(func=cmd_doctor)

    c = sub.add_parser("capture", help="capture one frame to a file")
    c.add_argument("--out", default="openskydive-shot.jpg")
    c.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    c.set_defaults(func=cmd_capture)

    dm = sub.add_parser("demo", help="offline demo with a fake screen and fake model")
    dm.add_argument("--mode", choices=[m.value for m in Mode], default="review")
    dm.add_argument("--max-steps", type=int, default=10)
    dm.add_argument("--transcript-dir", default=None)
    dm.set_defaults(func=cmd_demo)

    r = sub.add_parser("run", help="run a goal on your real screen")
    r.add_argument("goal", nargs="*", help="what to do, e.g. \"open Safari and search for cats\"")
    r.add_argument("--live", action="store_true",
                   help="actually perform actions (default is dry-run: plan only)")
    r.add_argument("--mode", choices=[m.value for m in Mode], default=None,
                   help="dry-run | review | auto | guide (overridden by --live/auto)")
    r.add_argument("--base-url", help="OpenAI-compatible base URL (default: env or OpenAI)")
    r.add_argument("--model", help="model name (default: env or gpt-4o)")
    r.add_argument("--api-key", help="API key (default: env OPENAI_API_KEY)")
    r.add_argument("--api-key-env", help="name of env var holding the API key")
    r.add_argument("--max-steps", type=int, default=25)
    r.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                   help="seconds between screen captures (default 0.5)")
    r.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    r.add_argument("--mouse-speed", type=float, default=1.0)
    r.add_argument("--no-overlay", action="store_true", help="disable on-screen annotations")
    r.add_argument("--speak", action="store_true", help="speak the final summary aloud")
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
