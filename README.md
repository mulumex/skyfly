# OpenSkydive

**An open-source, model-agnostic real-time computer-use agent in the spirit of
OpenAI's Skydive.** Tell it what you want by typing; watch it see your screen,
click, type and annotate while you stay in control.

> Independent project. Not affiliated with or endorsed by OpenAI. It follows
> the *publicly described design* of Skydive (live screen feed, streaming
> actions, user-first interruption, on-screen drawings) and shares no code
> with it. See [RESEARCH.md](RESEARCH.md) for the survey of prior art.

## Highlights

- **Continuous screen feed** — a background thread captures the display and
  keeps only changed frames, each timestamped; the model always reasons about
  the newest screen.
- **Acts while the model is still writing** — the planner replies with one
  command per line, and every line is parsed, safety-checked and executed the
  moment it completes.
- **You always win** — move the mouse and the current batch is abandoned and
  re-observed; `Ctrl-C` stops at the next safe point.
- **Draws on your screen** — `point`, `box`, `arrow` and `say` render on a
  transparent overlay (guide mode explains without ever clicking).
- **Deterministic safety gate** — a plain classifier runs in front of every
  action; modes: `dry-run` (default), `review` (approve sensitive steps),
  `auto`, `guide`. Sensitive typing (send/delete/pay/password/…) and
  `cmd+q`-style chords wait for you.
- **Any model** — one stdlib OpenAI-compatible streaming client: OpenAI,
  OpenRouter, Ollama, LM Studio, vLLM, llama.cpp-server…
- **Instant commands** — "scroll down", "copy", "new tab", "open Safari" run
  with no model call.
- **Tiny footprint** — Python 3.9+, no framework, no Electron, no vendor SDK.

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[macos,test]'

openskydive doctor          # check permissions, model config, time a real capture
openskydive demo            # fully offline demo: fake screen + fake model
```

`doctor` should report `screen rec.: granted`. For live control macOS also
needs **Accessibility** for your terminal app (System Settings → Privacy &
Security → Accessibility). Without it, clicks and keypresses are silently
ignored by the OS — `doctor` and `run` both warn you.

### Permissions

| Permission | Used for | If missing |
| --- | --- | --- |
| Screen Recording | `screencapture` frames | `capture failed: could not create image from display` |
| Accessibility | posting mouse/keyboard events (Quartz CGEvent) | events are silently dropped; the live run warns |

`pyobjc-framework-Quartz` is optional: without it the tool still plans, but
actions are recorded instead of performed.

## Use it

```bash
# Dry-run (default): the model plans, nothing on your screen is touched.
openskydive run "open Safari and search for red pandas"

# Live, with a human in the loop for risky steps:
openskydive run "..." --mode review

# Live, fully autonomous:
openskydive run "..." --live

# Guide only: point/annotate, never act:
openskydive run "where do I change the chart type?" --mode guide

# Any OpenAI-compatible endpoint:
openskydive run "..." --live \
  --base-url http://127.0.0.1:11434/v1 --model llama3.2-vision   # Ollama

export OPENAI_API_KEY=...            # or OPENSKYDIVE_API_KEY
export OPENSKYDIVE_BASE_URL=...      # default https://api.openai.com/v1
export OPENSKYDIVE_MODEL=gpt-4o      # default gpt-4o
```

Other commands:

```bash
openskydive capture --out shot.jpg   # one frame to a file
openskydive doctor                   # diagnostics
openskydive run "scroll down" --voice --live   # needs ffmpeg + local Whisper
```

Every session writes a text transcript to `~/.openskydive/transcripts/`
(override with `--transcript-dir`). Screen frames and audio are never saved.

## The command language

The model writes plain text; one command per line. Coordinates are normalized
to `0..1000` on each axis so a plan is independent of display size or Retina
scale.

```text
click X Y [left|right|middle] [count]     double_click X Y
move X Y                                  drag X1 Y1 X2 Y2
scroll up|down|left|right [amount]        wait 500ms | 2s
type "text"                               key [cmd+ctrl+alt+shift+]key
open_app Safari                           open_url https://example.com
point X Y "label"                         box X Y W H "label"   arrow X1 Y1 X2 Y2
say "message"                             clear_overlay
done "summary"                            fail "reason"
```

Prose lines are ignored. A known verb with bad arguments is rejected and fed
back to the model, never guessed.

## How it works

```
 capture thread ──changed frames, timestamped──▶ FrameBuffer
                                                   │
               goal + history + last frames ◀─────┘
                          │
                    planner model (streams one command per line)
                          │ line complete
                          ▼
            parse ─▶ safety gate ─▶ approve? ─▶ executor (CGEvent) ─▶ desktop
                          │                            │
                          └──── overlay (point/box/say)└─ user moved mouse? abort batch
```

| Module | Role |
| --- | --- |
| `openskydive/frames.py` | Display geometry, normalized→point mapping, `FrameBuffer` with change gating and condition-variable wakeups |
| `openskydive/capture.py` | `screencapture` + `sips` capture, continuous `CaptureThread`, `SyntheticCapture` for tests, permission probes |
| `openskydive/commands.py` | Command grammar, streaming line splitter, strict argument validation |
| `openskydive/safety.py` | Risk classifier, modes, gate with optional approver (fail-closed) |
| `openskydive/executor.py` | Quartz CGEvent backend, `NullBackend` for tests, user-mouse-movement detection, stop flag |
| `openskydive/llm.py` | Stdlib OpenAI-compatible SSE client yielding complete lines; `ScriptedClient` for offline runs |
| `openskydive/planner.py` | System prompt and message builder (frames with relative ages, history, change feedback) |
| `openskydive/engine.py` | Observe → plan → act loop with interruption and annotation handling |
| `openskydive/overlay.py` | Tkinter transparent overlay + recording `NullOverlay`; CLI (`doctor`, `run`, `capture`, `demo`) |
| `openskydive/voice.py` | Instant spoken commands, optional record/transcribe, `say` speech output |
| `openskydive/transcript.py` | Markdown session transcripts |

## Testing

```bash
pytest                       # 68 offline tests, no display/key/network needed
openskydive demo             # scripted end-to-end run through the real engine
```

The offline suite covers: command parsing (valid, malformed, prose, fenced,
bulleted), geometry mapping and clamping, change-gated buffering and wakeups,
risk classification and every mode, the engine (coordinates, streaming,
gating, dry-run, guide annotations, fail/max-step, user interruption), prompt
construction, SSE stream chunking and auth/headers, instant commands, and the
CLI demo.

An end-to-end check against the real machine is also possible without an API
key: point `--base-url` at a local server that returns canned SSE chunks. In
dry-run, the log shows the planned click blocked by the gate and the pointer
never moves. Live input needs Accessibility; verify posting with
`openskydive doctor` first.

## Limitations (honest)

- **Not Skydive's speed.** Skydive streams live video, audio tokens and uses a
  dedicated model stack. This tool sends the changed-frame sequence per model
  round to an ordinary vision model, sampled at ~2 fps by default. Model
  round-trips dominate latency.
- **No realtime voice.** Voice input is record-then-transcribe with a local
  Whisper; replies by text or macOS `say`. No barge-in.
- **Classifiers, not semantics.** The safety gate is substring/pattern based.
  Use `review` or `dry-run` on anything you care about.
- **macOS first.** Capture (`screencapture`/`sips`) and input (Quartz CGEvent)
  are macOS implementations behind small interfaces; ports are welcome.
- **Weak vision models mis-ground clicks.** The gate and change-feedback
  catch some no-ops, not bad judgement. A strong vision model matters.

## License

MIT — see [LICENSE](LICENSE).
