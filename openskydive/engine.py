"""The observe -> plan -> act loop.

This is the heart of the Skydive idea, rebuilt with public APIs:

1. A capture thread streams frames continuously (changed frames only).
2. Each round, the planner sees the newest frames, the goal, and what has
   already happened — including whether the screen changed after its last
   action.
3. The planner streams one command per line; each line is parsed, gated for
   safety, and executed the moment it completes — while the model is still
   writing the next one.
4. Moving the mouse (or Ctrl-C) interrupts instantly: the current batch is
   abandoned and the next round starts from a fresh look, with the
   interruption recorded in the history so the model can adapt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .commands import Command, CommandError, parse_line
from .executor import Executor
from .frames import DisplayGeometry, FrameBuffer
from . import planner as planner_mod
from .safety import Mode, gate
from .transcript import Transcript


@dataclass
class RunOutcome:
    goal: str
    status: str  # done | failed | stopped | max_steps | error
    summary: str = ""
    rounds: int = 0
    actions: int = 0
    history: List[str] = field(default_factory=list)


class Engine:
    def __init__(
        self,
        client,
        buffer: FrameBuffer,
        executor: Executor,
        mode: Mode = Mode.DRY_RUN,
        approver: Optional[Callable] = None,
        overlay=None,
        on_event: Optional[Callable[[str], None]] = None,
        max_rounds: int = 25,
        settle_seconds: float = 0.4,
        transcript: Optional[Transcript] = None,
        eyes=None,
        wait_fresh: bool = False,
    ) -> None:
        self.client = client
        self.buffer = buffer
        self.executor = executor
        self.mode = mode
        self.approver = approver
        self.overlay = overlay
        self.on_event = on_event or (lambda _msg: None)
        self.max_rounds = max_rounds
        self.settle_seconds = settle_seconds
        self.transcript = transcript
        # When True (real capture feed), wait after each acting round for a
        # frame captured *after* the actions had time to land before looking.
        self.wait_fresh = wait_fresh
        # Optional TextEyes: when set, the screen is described with local OCR
        # and the model is prompted as text-only (no image parts).
        self.eyes = eyes

    # -- helpers -----------------------------------------------------------
    def _say(self, text: str) -> None:
        self.on_event(text)
        if self.transcript is not None:
            self.transcript.log(text)

    def _adopt_geometry(self, frame) -> None:
        if self.executor.geometry is None and frame is not None:
            self.executor.geometry = DisplayGeometry(
                frame.width, frame.height, float(frame.width), float(frame.height)
            )

    def _fresh_frames(self, last_index: int) -> List:
        frames = self.buffer.since(last_index)
        if frames:
            return frames
        latest = self.buffer.latest
        if latest is not None:
            return [latest]
        waited = self.buffer.wait_for_change(last_index, timeout=5.0)
        if waited is not None:
            return self.buffer.since(last_index) or [waited]
        latest = self.buffer.latest
        return [latest] if latest is not None else []

    # -- instant (no-model) commands ---------------------------------------
    def run_instant(self, cmd: Command) -> str:
        """Run one command through the gate right now (used by voice fast path)."""
        decision = gate(cmd, self.mode, self.approver)
        if not decision.allowed:
            msg = f"blocked: {cmd.describe()} — {decision.reason}"
            self._say(msg)
            return msg
        result = self.executor.execute(cmd)
        msg = f"{cmd.describe()} -> {result.detail}"
        if result.interrupted_by_user:
            msg += " (interrupted by user)"
        self._say(msg)
        return msg

    # -- main loop -----------------------------------------------------------
    def run_goal(self, goal: str) -> RunOutcome:
        history: List[str] = []
        outcome = RunOutcome(goal=goal, status="max_steps")
        last_index = -1
        last_fingerprint: Optional[str] = None
        wait_since: Optional[float] = None

        self._say(f"goal: {goal} (mode={self.mode.value})")

        for round_no in range(1, self.max_rounds + 1):
            outcome.rounds = round_no
            if self.executor.stop_requested:
                outcome.status = "stopped"
                outcome.summary = "stopped by user"
                break

            if wait_since is not None:
                if self.settle_seconds > 0:
                    time.sleep(self.settle_seconds)
                if self.wait_fresh:
                    # Look at a capture taken after our actions had time to land.
                    self.buffer.wait_for_frame_after(wait_since, timeout=1.5)
                wait_since = None

            frames = self._fresh_frames(last_index)
            if not frames:
                outcome.status = "error"
                outcome.summary = (
                    "no screen frames available — check Screen Recording "
                    "permission (see `openskydive doctor`)"
                )
                self._say(outcome.summary)
                break
            self._adopt_geometry(frames[-1])
            newest = frames[-1]
            last_index = newest.index

            if last_fingerprint is not None and newest.fingerprint == last_fingerprint:
                screen_note = (
                    "SCREEN UNCHANGED since your last commands — they had no "
                    "visible effect. Try a different location or approach."
                )
            else:
                screen_note = "SCREEN CHANGED since your last commands." \
                    if last_fingerprint is not None else None
            last_fingerprint = newest.fingerprint

            if self.eyes is not None:
                try:
                    seen = self.eyes.look(newest)
                except Exception as exc:
                    outcome.status = "error"
                    outcome.summary = f"local vision (OCR) failed: {exc}"
                    self._say(outcome.summary)
                    break
                messages = planner_mod.build_text_messages(
                    goal, seen.render(), history, screen_note)
                self._say(
                    f"[round {round_no}] frame #{newest.index}, OCR {len(seen.items)} text "
                    f"items ({seen.elapsed_ms} ms)"
                    f"{' (' + screen_note.split('—')[0].strip() + ')' if screen_note else ''}"
                )
            else:
                messages = planner_mod.build_messages(goal, frames, history, screen_note)
                self._say(f"[round {round_no}] frames {frames[0].index}..{newest.index}"
                          f"{' (' + screen_note.split('—')[0].strip() + ')' if screen_note else ''}")

            terminal = None
            interrupted = False
            try:
                stream = self.client.stream_lines(
                    messages, stop=lambda: self.executor.stop_requested)
                for line in stream:
                    if self.executor.stop_requested:
                        interrupted = True
                        break
                    try:
                        cmd = parse_line(line)
                    except CommandError as exc:
                        history.append(f"rejected malformed command: {exc}")
                        self._say(f"  ! {exc}")
                        continue
                    if cmd is None:
                        continue

                    if cmd.kind in ("done", "fail"):
                        terminal = cmd
                        break

                    if cmd.kind in ("point", "box", "arrow", "clear_overlay", "say"):
                        self._annotate(cmd)
                        history.append(cmd.describe())
                        continue

                    decision = gate(cmd, self.mode, self.approver)
                    if not decision.allowed:
                        msg = f"blocked {cmd.describe()}: {decision.reason}"
                        history.append(msg)
                        self._say(f"  ✗ {msg}")
                        continue

                    result = self.executor.execute(cmd)
                    outcome.actions += 1 if result.performed else 0
                    entry = f"{cmd.describe()} -> {result.detail}"
                    history.append(entry)
                    self._say(f"  ▶ {entry}")
                    if result.interrupted_by_user:
                        history.append(
                            "The user interrupted by taking control of the "
                            "mouse/keyboard. Re-observe and adapt; do not "
                            "repeat the interrupted action blindly."
                        )
                        self._say("  ⏸ interrupted by user — re-observing")
                        interrupted = True
                        break
            except Exception as exc:
                outcome.status = "error"
                outcome.summary = f"planner error: {exc}"
                self._say(outcome.summary)
                history.append(outcome.summary)
                break

            if terminal is not None:
                outcome.status = "done" if terminal.kind == "done" else "failed"
                outcome.summary = terminal.args[0] if terminal.args else ""
                self._say(f"{terminal.kind}: {outcome.summary}")
                break

            if self.executor.stop_requested:
                outcome.status = "stopped"
                outcome.summary = "stopped by user"
                break

            # The screen needs a moment to react; the next round waits for a
            # frame captured after this point before planning again.
            wait_since = time.monotonic()
            _ = interrupted  # handled via history above

        outcome.history = history
        if self.transcript is not None:
            self.transcript.finish(outcome.status)
        return outcome

    def _annotate(self, cmd: Command) -> None:
        if self.overlay is None:
            self._say(f"  ✎ {cmd.describe()}")
            return
        try:
            if cmd.kind == "point":
                x, y, label = cmd.args
                self.overlay.point(x, y, label)
            elif cmd.kind == "box":
                x, y, w, h, label = cmd.args
                self.overlay.box(x, y, w, h, label)
            elif cmd.kind == "arrow":
                self.overlay.arrow(*cmd.args)
            elif cmd.kind == "clear_overlay":
                self.overlay.clear()
            elif cmd.kind == "say":
                self.overlay.say(cmd.args[0])
        except Exception:
            pass
        self._say(f"  ✎ {cmd.describe()}")
