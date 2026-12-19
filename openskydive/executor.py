"""Mouse/keyboard execution and user-activity monitoring.

On macOS this uses Quartz CGEvent (via pyobjc) — the same mechanism cliclick
and enigo use, without needing either binary installed. Every event is
performed through a single backend interface so tests (and Linux/Windows
ports) can substitute a fake.

User input wins: before each action the executor checks whether the user has
moved the mouse or typed since the last check. If so, the action is skipped
and the engine is told to stop and re-observe — interruptions are how the
human steers.
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from .commands import Command
from .frames import DisplayGeometry


class Backend(Protocol):
    def move_to(self, x_pt: float, y_pt: float) -> None: ...
    def click(self, x_pt: float, y_pt: float, button: str, count: int) -> None: ...
    def drag(self, x1: float, y1: float, x2: float, y2: float) -> None: ...
    def scroll(self, direction: str, amount: int) -> None: ...
    def type_text(self, text: str) -> None: ...
    def press_key(self, chord: str) -> None: ...
    def mouse_location(self) -> tuple: ...
    def open_app(self, name: str) -> None: ...
    def open_url(self, url: str) -> None: ...


class NullBackend:
    """Records actions without touching the screen. Used in tests and dry-run."""

    def __init__(self) -> None:
        self.calls: list = []
        self._loc = (0.0, 0.0)

    def move_to(self, x_pt, y_pt):
        self.calls.append(("move_to", x_pt, y_pt)); self._loc = (x_pt, y_pt)

    def click(self, x_pt, y_pt, button, count):
        self.calls.append(("click", x_pt, y_pt, button, count)); self._loc = (x_pt, y_pt)

    def drag(self, x1, y1, x2, y2):
        self.calls.append(("drag", x1, y1, x2, y2)); self._loc = (x2, y2)

    def scroll(self, direction, amount):
        self.calls.append(("scroll", direction, amount))

    def type_text(self, text):
        self.calls.append(("type_text", text))

    def press_key(self, chord):
        self.calls.append(("press_key", chord))

    def mouse_location(self):
        return self._loc

    def open_app(self, name):
        self.calls.append(("open_app", name))

    def open_url(self, url):
        self.calls.append(("open_url", url))


try:
    import Quartz  # type: ignore
    _HAS_QUARTZ = True
except Exception:  # pragma: no cover
    Quartz = None  # type: ignore
    _HAS_QUARTZ = False

_KEY_MAP = {
    "enter": 0x24, "return": 0x24, "tab": 0x30, "space": 0x31,
    "escape": 0x35, "esc": 0x35, "backspace": 0x33, "delete": 0x33,
    "forward_delete": 0x75, "up": 0x7e, "down": 0x7d, "left": 0x7b,
    "right": 0x7c, "home": 0x73, "end": 0x77, "pageup": 0x74,
    "pagedown": 0x79, "insert": 0x72,
    **{f"f{i}": 0x6a + i - 1 for i in range(1, 13)},
}
_CHAR_MAP = {
    "a": 0x00, "b": 0x0b, "c": 0x08, "d": 0x02, "e": 0x0e, "f": 0x03,
    "g": 0x05, "h": 0x04, "i": 0x22, "j": 0x26, "k": 0x28, "l": 0x25,
    "m": 0x2e, "n": 0x2d, "o": 0x1f, "p": 0x23, "q": 0x0c, "r": 0x0f,
    "s": 0x01, "t": 0x11, "u": 0x20, "v": 0x09, "w": 0x0d, "x": 0x07,
    "y": 0x10, "z": 0x06,
    "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15, "5": 0x17, "6": 0x16,
    "7": 0x1a, "8": 0x1c, "9": 0x19, "0": 0x1d,
    "-": 0x18, "=": 0x18, "[": 0x21, "]": 0x1e, ";": 0x29, "'": 0x27,
    ",": 0x2b, ".": 0x2f, "/": 0x2c, "\\": 0x2a, "`": 0x32,
}
_MOD_FLAGS = {
    "cmd": Quartz.kCGEventFlagMaskCommand if _HAS_QUARTZ else 0,
    "ctrl": Quartz.kCGEventFlagMaskControl if _HAS_QUARTZ else 0,
    "alt": Quartz.kCGEventFlagMaskAlternate if _HAS_QUARTZ else 0,
    "shift": Quartz.kCGEventFlagMaskShift if _HAS_QUARTZ else 0,
}


class QuartzBackend:
    """CGEvent-based backend for macOS."""

    def __init__(self) -> None:
        if not _HAS_QUARTZ:
            raise RuntimeError("pyobjc Quartz is not available; pip install pyobjc-framework-Quartz")

    # -- helpers ---------------------------------------------------------
    def _post(self, event) -> None:
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def _mouse_event(self, kind, x, y, button):
        return Quartz.CGEventCreateMouseEvent(
            None, kind, Quartz.CGPointMake(x, y),
            {"left": Quartz.kCGMouseButtonLeft,
             "right": Quartz.kCGMouseButtonRight,
             "middle": Quartz.kCGMouseButtonCenter}[button],
        )

    def _key_event(self, code, down=True, flags=0):
        ev = Quartz.CGEventCreateKeyboardEvent(None, code, down)
        if flags:
            Quartz.CGEventSetFlags(ev, flags)
        return ev

    # -- Backend protocol -------------------------------------------------
    def move_to(self, x_pt, y_pt):
        self._post(self._mouse_event(Quartz.kCGEventMouseMoved, x_pt, y_pt, "left"))

    def click(self, x_pt, y_pt, button, count):
        down = {"left": Quartz.kCGEventLeftMouseDown, "right": Quartz.kCGEventRightMouseDown,
                "middle": Quartz.kCGEventOtherMouseDown}[button]
        up = {"left": Quartz.kCGEventLeftMouseUp, "right": Quartz.kCGEventRightMouseUp,
              "middle": Quartz.kCGEventOtherMouseUp}[button]
        for _ in range(max(1, count)):
            self.move_to(x_pt, y_pt)
            time.sleep(0.02)
            self._post(self._mouse_event(down, x_pt, y_pt, button))
            time.sleep(0.03)
            self._post(self._mouse_event(up, x_pt, y_pt, button))
            time.sleep(0.02)

    def drag(self, x1, y1, x2, y2):
        self.move_to(x1, y1)
        time.sleep(0.03)
        self._post(self._mouse_event(Quartz.kCGEventLeftMouseDown, x1, y1, "left"))
        steps = 12
        for i in range(1, steps + 1):
            t = i / steps
            self.move_to(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
            time.sleep(0.01)
        self._post(self._mouse_event(Quartz.kCGEventLeftMouseUp, x2, y2, "left"))

    def scroll(self, direction, amount):
        wheel = amount * 4
        if direction in ("up", "down"):
            if direction == "up":
                wheel = -wheel
            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, wheel)
        else:
            horiz = amount * 4 if direction == "right" else -amount * 4
            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, 0, horiz)
        self._post(ev)

    def type_text(self, text):
        for ch in text:
            if ch == "\n":
                self.press_key("enter"); continue
            if ch == "\t":
                self.press_key("tab"); continue
            code = _CHAR_MAP.get(ch.lower())
            if code is None:
                # Fall back to Unicode text event for anything unusual.
                ev = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
                Quartz.CGEventKeyboardSetUnicodeString(
                    ev, 1, Quartz.CFStringCreateWithCharacters(None, ch, 1))
                self._post(ev)
                ev2 = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
                self._post(ev2)
                continue
            flags = _MOD_FLAGS["shift"] if ch.isupper() else 0
            self._post(self._key_event(code, True, flags))
            self._post(self._key_event(code, False, flags))
        time.sleep(0.01)

    def press_key(self, chord):
        parts = chord.lower().split("+")
        mods, key = parts[:-1], parts[-1]
        flags = 0
        for m in mods:
            flags |= _MOD_FLAGS.get(m, 0)
        code = _KEY_MAP.get(key, _CHAR_MAP.get(key))
        if code is None:
            raise ValueError(f"unknown key {key!r}")
        self._post(self._key_event(code, True, flags))
        time.sleep(0.03)
        self._post(self._key_event(code, False, flags))

    def mouse_location(self):
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (float(loc.x), float(loc.y))

    def open_app(self, name):
        proc = subprocess.run(["open", "-a", name], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", "replace").strip() or f"could not open app {name!r}"
            raise RuntimeError(detail)

    def open_url(self, url):
        proc = subprocess.run(["open", url], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", "replace").strip() or f"could not open {url!r}"
            raise RuntimeError(detail)


def make_backend() -> Backend:
    try:
        return QuartzBackend()
    except Exception:
        return NullBackend()


@dataclass
class ExecutionResult:
    command: Command
    performed: bool
    detail: str = ""
    interrupted_by_user: bool = False


# Commands that post synthetic input events (CGEvent) and therefore need
# macOS Accessibility permission. `open_app` / `open_url` use LaunchServices
# (`open`) and work without it.
_NEEDS_ACCESSIBILITY = {
    "click", "double_click", "move", "drag", "scroll", "type", "key",
}
_ACCESSIBILITY_HELP = (
    "Accessibility permission not granted — macOS ignores synthetic clicks and "
    "key presses until it is enabled in System Settings > Privacy & Security > "
    "Accessibility"
)


class Executor:
    """Runs commands through the backend, honouring user interruption."""

    def __init__(
        self,
        backend: Backend,
        geometry: Optional[DisplayGeometry] = None,
        mouse_speed: float = 1.0,
        accessibility_check=None,
    ) -> None:
        self.backend = backend
        self.geometry = geometry
        self.mouse_speed = max(0.1, mouse_speed)
        self._last_known_mouse: tuple = backend.mouse_location()
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        if accessibility_check is not None:
            self._accessibility_ok = accessibility_check
        elif type(backend).__name__ == "QuartzBackend":
            from .capture import accessibility_permission

            self._accessibility_ok = lambda: accessibility_permission() is not False
        else:
            # Recording backends (tests, dry runs) never touch the real screen.
            self._accessibility_ok = lambda: True

    # -- interruption -----------------------------------------------------
    def request_stop(self) -> None:
        self._stop_requested.set()

    def clear_stop(self) -> None:
        self._stop_requested.clear()

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested.is_set()

    def user_moved_mouse(self, threshold: float = 3.0) -> bool:
        """True if the pointer moved beyond what we last commanded.

        Always re-baselines to the current pointer position: one real mouse
        movement should interrupt once, not reject every later command for
        the rest of the task (which looked like endless "you interrupted me").
        """
        try:
            x, y = self.backend.mouse_location()
        except Exception:
            return False
        lx, ly = self._last_known_mouse
        moved = abs(x - lx) > threshold or abs(y - ly) > threshold
        self._last_known_mouse = (x, y)
        return moved

    def note_mouse(self, x: float, y: float) -> None:
        self._last_known_mouse = (x, y)

    # -- execution ---------------------------------------------------------
    def execute(self, cmd: Command, interruptible: bool = True) -> ExecutionResult:
        if self.stop_requested:
            return ExecutionResult(cmd, False, "stopped by user", interrupted_by_user=True)
        if interruptible and self.user_moved_mouse():
            return ExecutionResult(cmd, False, "user moved the mouse", interrupted_by_user=True)
        if cmd.kind in _NEEDS_ACCESSIBILITY and not self._accessibility_ok():
            # Fail honestly: posting events without Accessibility is a silent
            # no-op in macOS, which would make the agent believe it acted.
            return ExecutionResult(cmd, False, _ACCESSIBILITY_HELP)

        geo = self.geometry
        try:
            if cmd.kind == "click":
                x, y, button, count = cmd.args
                sx, sy = geo.to_screen(x, y) if geo else (x, y)
                self.backend.click(sx, sy, button, count)
                self.note_mouse(sx, sy)
                return ExecutionResult(cmd, True, f"clicked ({x}, {y}) {button} x{count}")
            if cmd.kind == "double_click":
                x, y = cmd.args
                sx, sy = geo.to_screen(x, y) if geo else (x, y)
                self.backend.click(sx, sy, "left", 2)
                self.note_mouse(sx, sy)
                return ExecutionResult(cmd, True, f"double-clicked ({x}, {y})")
            if cmd.kind == "move":
                x, y = cmd.args
                sx, sy = geo.to_screen(x, y) if geo else (x, y)
                self.backend.move_to(sx, sy)
                self.note_mouse(sx, sy)
                return ExecutionResult(cmd, True, f"moved to ({x}, {y})")
            if cmd.kind == "drag":
                x1, y1, x2, y2 = cmd.args
                if geo:
                    a = geo.to_screen(x1, y1); b = geo.to_screen(x2, y2)
                else:
                    a, b = (x1, y1), (x2, y2)
                self.backend.drag(a[0], a[1], b[0], b[1])
                self.note_mouse(b[0], b[1])
                return ExecutionResult(cmd, True, f"dragged ({x1},{y1}) -> ({x2},{y2})")
            if cmd.kind == "scroll":
                direction, amount = cmd.args
                self.backend.scroll(direction, amount)
                return ExecutionResult(cmd, True, f"scrolled {direction} x{amount}")
            if cmd.kind == "type":
                self.backend.type_text(cmd.args[0])
                return ExecutionResult(cmd, True, f"typed {len(cmd.args[0])} chars")
            if cmd.kind == "key":
                self.backend.press_key(cmd.args[0])
                return ExecutionResult(cmd, True, f"pressed {cmd.args[0]}")
            if cmd.kind == "wait":
                ms = cmd.args[0]
                self._stop_requested.wait(min(ms / 1000.0, 60.0))
                if self.stop_requested:
                    return ExecutionResult(cmd, False, "wait interrupted", interrupted_by_user=True)
                return ExecutionResult(cmd, True, f"waited {ms}ms")
            if cmd.kind == "open_app":
                self.backend.open_app(cmd.args[0])
                return ExecutionResult(cmd, True, f"opened {cmd.args[0]}")
            if cmd.kind == "open_url":
                self.backend.open_url(cmd.args[0])
                return ExecutionResult(cmd, True, f"opened {cmd.args[0]}")
        except Exception as exc:
            return ExecutionResult(cmd, False, f"error: {exc}")
        return ExecutionResult(cmd, False, f"non-acting kind: {cmd.kind}")
