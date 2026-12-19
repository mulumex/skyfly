# Research: what Skydive is, and how open source rebuilt it

*Researched 18 Dec 2026, two days after launch. Sources: OpenAI's "Meet
Skydive" (14 Dec 2026), the ChatGPT Learn and Help Center pages, Reuters, and
the public repositories listed below.*

## What Skydive actually is

OpenAI's Skydive is a mode inside the ChatGPT desktop app (macOS first,
Windows from 18 Dec 2026) that turns typed or spoken requests into real-time
desktop actions. The public descriptions agree on the architecture:

| Piece | Skydive's approach (per OpenAI) |
| --- | --- |
| Vision | A **live video feed of the whole desktop** streamed to the model, including while actions run — not "screenshot → ask → act" loops |
| Voice | Microphone audio streamed as audio tokens; the model can start acting mid-sentence |
| Output | Commands executed as they are produced; on-screen text, drawings and annotations ("circle where to click") |
| Interruption | User input always wins: moving the mouse pauses it, Esc-Esc or the same hotkey stops it |
| Safety | Real-time probes on model activations; a pause for review before sending messages or permanent deletes |
| Speed | Reported 17×–26× faster than prior computer use; ~2 min vs ~11 min per OSWorld task |
| Privacy | Screen video and audio are not stored; a text transcript may be kept |
| Model | GPT-6 family, dedicated stack — not accessible to outside projects |

None of this is reproducible with public APIs at Skydive's latency: the
"live video + audio tokens + activation probes" channel is proprietary. What
*can* be rebuilt is the **loop around a normal vision model**: continuous
capture with change gating, streamed commands executed line-by-line,
interruptibility, annotations, and a deterministic safety gate.

## How other open source projects did it

A wave of projects appeared within 24–72 hours of launch. The ones worth
learning from:

| Project | Stack | Notable ideas |
| --- | --- | --- |
| [walidboulanouar/freefall](https://github.com/walidboulanouar/freefall) (MIT) | native macOS app + CLI | Changed-frame capture (ScreenCaptureKit, downscaled, timestamped); one command per line executed as it streams; a *fast decision model* for bounded yes/no questions; safety gate + review/dry-run/background/guide modes; realtime providers (OpenAI Realtime, Gemini Live); instant commands with no model call |
| [deongdion/OpenSkydive](https://github.com/deongdion/OpenSkydive) (MIT) | Python | H.264 screen stream over WebSocket; user-first interruption; safety check by a second model call; annotations (boxes, arrows, labels); local Whisper |
| [lymvista/DeskDive](https://github.com/lymvista/DeskDive) (Apache-2.0) | Rust, ~17 MB | Sub-6 ms capture; any OpenAI-compatible or local model; MCP server mode; Confirm gate for destructive clicks |
| [BOT-HARI-01/opendive](https://github.com/BOT-HARI-01/opendive) (MIT) | TypeScript/Electron | Realtime voice+screen sessions (Gemini Live / OpenAI Realtime), changed JPEG frames, barge-in, tool-call cancellation |
| [EschatiaLabs/localdive](https://github.com/EschatiaLabs/localdive) (Apache-2.0) | local models | Fully local decision loop; "Show me" mode that points but never clicks; MCP tools |
| [ReallyFloppyPenguin/OpenSkydive](https://github.com/ReallyFloppyPenguin/OpenSkydive) (MIT) | Python | Changed-frame *sequence* since last look with relative timestamps; local Whisper captions; transcript per session; `SCREEN CHANGED` / `SCREEN UNCHANGED` feedback |
| [Valen-Team/open-skydive](https://github.com/Valen-Team/open-skydive) (Apache-2.0) | cross-platform | Voice/text steering, local ASR/OCR, per-click approval, modes |
| [WilShi/canopy](https://github.com/WilShi/canopy) (MIT) | Rust | Tiny command grammar, deterministic policy classifier, streaming line execution, MCP server, honest benchmark notes |
| [okyssta/opendive](https://github.com/okyssta/opendive) (MIT) | Python stdlib core | Latest-frame queue, batched actions, user-input-wins abort, normalized 0..1000 coordinates, overlay narration |
| [kaanarici/computah-live](https://github.com/kaanarici/computah-live) (MIT) | Swift + Rust driver | Driver refuses password managers/password fields; stale-context check rejects clicks after the window moved; Esc stop |
| [JulianRjz/AutoSky](https://github.com/JulianRjz/AutoSky) (MIT) | Swift/SwiftUI | ScreenCaptureKit + Accessibility tree with Set-of-Mark numbering; fast-action vs slow-planning split |

### Patterns that recur (and that we adopted)

1. **Continuous, change-gated frame capture.** A background thread captures
   the screen; only frames whose pixels changed are kept; each frame is
   timestamped so the model can reason about time. Unchanged frames cost
   nothing.
2. **One command per line, executed as the model streams.** The planner writes
   plain text; a parser turns each completed line into an action immediately.
   This hides most of the model latency and keeps the planner simple.
3. **Normalized coordinates (0..1000).** Resolution-independent plans that
   survive Retina scaling and monitor changes.
4. **A deterministic safety gate.** Substring/pattern classification in front
   of every action, with modes (`dry-run`, `review`, `auto`, `guide`) and
   human approval for sensitive steps. Never trust the model to judge itself.
5. **User input wins.** Any pointer movement from the human aborts the current
   batch and starts a fresh observation.
6. **Feedback in the next prompt.** `SCREEN CHANGED` / `SCREEN UNCHANGED` and
   the action history tell the model whether its last step worked.
7. **Drawings as output.** `point` / `box` / `arrow` annotations on a
   transparent overlay — the "guide me" mode — are cheap and delightful.
8. **Text transcripts only.** Never persist screen frames or audio unless an
   explicit debug/trace flag is passed.
9. **Model-agnostic.** One OpenAI-compatible HTTP client reaches OpenAI,
   OpenRouter, Ollama, LM Studio, vLLM, etc. No vendor SDKs.
10. **Honest limits.** Changed frames are sampled, not video; public APIs are
    far from Skydive's speed; a weak vision model mis-grounds clicks.

## What we deliberately did differently

- **Small and dependency-light.** Python 3.9+, standard library for the core
  (HTTP streaming, capture via system `screencapture`/`sips`), one optional
  dependency (`pyobjc-framework-Quartz`) for CGEvent input. No Electron, no
  Swift toolchain, no Swift/Node runtime.
- **Offline-testable.** A scripted fake model, a synthetic capture source, a
  recording backend and a recording overlay let the entire loop — including
  safety gating and interruption — be tested with `pytest` and demonstrated
  with `openskydive demo` without a display, permissions or API key.
- **Fast-path instant commands.** Trivial phrases ("scroll down", "copy",
  "open Safari") run with no model call, as in Freefall and Canopy.
- **Explicit permission diagnostics.** `openskydive doctor` reports Screen
  Recording and Accessibility state and times a real capture. (Accessibility
  denial makes macOS silently drop posted events — a classic time sink.)

## Known gaps vs. Skydive

- No live video/audio token streaming (public APIs don't expose it). The
  planner sees the sequence of changed frames per round, sampled at ~2 fps by
  default.
- No native activation-probe safety; the gate is a deterministic classifier.
- No Always-on push-to-talk: voice input is a record-and-transcribe turn
  (`--voice`, needs `ffmpeg` + local Whisper), and speech output uses `say`.
- macOS only in this version; the capture/executor interfaces are small enough
  to port to Windows/Linux.
