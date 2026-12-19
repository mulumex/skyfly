"""The desktop pill: a tiny always-on-top overlay, top-right of the screen.

Start it with ``openskydive pill`` (or double-click the app bundle). Click the
round button and talk:

- While you speak it shows "Listening…" and pulses; click again to finish.
- The words appear on the pill as they are transcribed (on-device).
- The agent runs your request with the saved local model + OCR eyes.
- Every action is shown on the pill and spoken aloud; a new action replaces
  the current phrase so it never falls behind.
- Click the button while it works to stop. Click the chevron to expand a log,
  a mode cycler (dry-run / review / auto / guide) and a text box for typing
  requests when the microphone is not available.

The window is a native AppKit borderless window (via pyobjc) at status level,
joining all Spaces and full-screen auxiliary, so it floats above other apps
including a full-screen editor. It is drawn by hand with AppKit primitives
and needs no UI framework.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from typing import Any, Dict, Optional

from .capture import (
    CaptureThread,
    MacScreenCapture,
    accessibility_permission,
    geometry_for_frame,
)
from .engine import Engine
from .executor import Executor, make_backend
from .frames import DisplayGeometry, FrameBuffer
from .llm import ChatClient, LLMConfig
from .narration import humanize, mode_cycle, should_speak, visible_in_log
from .overlay import NullOverlay
from .safety import Mode
from .speech_io import (
    MicRecorder,
    Speaker,
    delete_file,
    request_mic_access,
    request_speech_access,
    speech_status,
    transcribe_file,
)

try:  # AppKit is available on macOS through pyobjc-framework-Quartz/Cocoa
    import objc  # type: ignore
    import AppKit  # type: ignore
    from AppKit import (  # type: ignore
        NSAlert,
        NSApplication,
        NSApplicationActivationPolicyAccessory,
        NSBackingStoreBuffered,
        NSBezierPath,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSGraphicsContext,
        NSMakePoint,
        NSMakeRect,
        NSEvent,
        NSObject,
        NSScreen,
        NSScreenSaverWindowLevel,
        NSStatusWindowLevel,
        NSTextField,
        NSTimer,
        NSURL,
        NSView,
        NSWindow,
        NSWindowCollectionBehaviorCanJoinAllSpaces,
        NSWindowCollectionBehaviorFullScreenAuxiliary,
        NSWindowCollectionBehaviorIgnoresCycle,
        NSWindowCollectionBehaviorStationary,
        NSWindowStyleMaskBorderless,
        NSWorkspace,
        NSWorkspaceDidActivateApplicationNotification,
    )
    from Foundation import NSString  # type: ignore

    _HAS_APPKIT = True
except Exception:  # pragma: no cover - only on non-macOS
    AppKit = None  # type: ignore
    _HAS_APPKIT = False


# -- palette ----------------------------------------------------------------
# Pure black + bright white monochrome
BG_PILL = "#000000"
BG_PANEL = "#000000"
LINE = "#3a3a3a"
TEXT = "#ffffff"
MUTED = "#a6a6a6"
ACCENT = "#ffffff"
AMBER = "#ffffff"
BLUE = "#ffffff"
RED = "#ffffff"
VIOLET = "#ffffff"
ENTRY_BG = "#000000"

W = 280.0
PILL_H = 44.0
PANEL_H = 240.0
ENTRY_Y = 212.0
CONNECT_Y = 186.0
MARGIN = 18.0
TOP = 40.0
FULL_H = PILL_H + PANEL_H

MODE_COLORS = {"dry-run": MUTED, "review": ACCENT, "auto": AMBER, "guide": VIOLET}
MODE_BLURB = {
    "dry-run": "Dry run.",
    "review": "Review mode.",
    "auto": "Auto mode.",
    "guide": "Guide mode.",
}


def _fit(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _color(hex_color: str, alpha: float = 1.0):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, alpha)


def _font(size: float, bold: bool = False, mono: bool = False):
    if mono:
        f = NSFont.fontWithName_size_("Menlo", size)
        if f is not None:
            return f
        return NSFont.userFixedPitchFontOfSize_(size)
    return NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)


if _HAS_APPKIT:

    class PillWindow(NSWindow):
        """Borderless windows refuse key status by default; the text box needs it."""

        def canBecomeKeyWindow(self) -> bool:
            return True

        def canBecomeMainWindow(self) -> bool:
            return True

    class PillView(NSView):
        """Custom drawing + click hit-testing for pill and panel."""

        def initWithFrame_(self, frame):
            self = objc.super(PillView, self).initWithFrame_(frame)
            if self is None:
                return None
            self.app = None
            self._drag_start = None
            self._drag_origin = None
            self._drag_moved = False
            return self

        def isFlipped(self) -> bool:
            return True

        def acceptsFirstMouse_(self, event) -> bool:
            return True

        def acceptsFirstResponder(self) -> bool:
            return True

        # -- drawing helpers ------------------------------------------------
        @objc.python_method
        def _text(self, text, x, y, size, color, bold=False, mono=False, center=False):
            attrs = {
                NSFontAttributeName: _font(size, bold=bold, mono=mono),
                NSForegroundColorAttributeName: _color(color),
            }
            s = NSString.stringWithString_(str(text))
            if center:
                sz = s.sizeWithAttributes_(attrs)
                x = x - sz.width / 2.0
            s.drawAtPoint_withAttributes_((x, y), attrs)

        @objc.python_method
        def _pill_rect(self, x, y, w, h, r, fill, stroke=None, width=1.0):
            path = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSMakeRect(x, y, w, h), r, r)
            _color(fill).setFill()
            path.fill()
            if stroke:
                _color(stroke).setStroke()
                path.setLineWidth_(width)
                path.stroke()

        @objc.python_method
        def _circle(self, cx, cy, r, fill=None, stroke=None, width=1.0, alpha=1.0):
            path = NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r))
            if fill:
                _color(fill).setFill()
                path.fill()
            if stroke:
                _color(stroke, alpha).setStroke()
                path.setLineWidth_(width)
                path.stroke()

        @objc.python_method
        def _stroke(self, points, color, width=1.7, alpha=1.0):
            path = NSBezierPath.bezierPath()
            path.moveToPoint_(points[0])
            for pt in points[1:]:
                path.lineToPoint_(pt)
            path.setLineWidth_(width)
            path.setLineCapStyle_(1)   # round caps
            path.setLineJoinStyle_(1)  # round joins
            _color(color, alpha).setStroke()
            path.stroke()

        @objc.python_method
        def _bars(self, cx, cy, color, phase=0, animate=False):
            """Voice waveform: three rounded bars; animate while listening."""
            offsets = (-5.2, 0.0, 5.2)
            if animate:
                heights = (
                    6.0 + ((phase) % 4) * 2.0,
                    8.0 + ((phase + 2) % 3) * 2.0,
                    6.0 + ((phase + 1) % 4) * 2.0,
                )
            else:
                heights = (6.0, 10.0, 6.0)
            for dx, h in zip(offsets, heights):
                self._pill_rect(cx + dx - 1.15, cy - h / 2.0, 2.3, h, 1.15, color)

        @objc.python_method
        def _chevron(self, cx, cy, color, up=False):
            d = -1.0 if up else 1.0
            self._stroke([(cx - 4.0, cy - 1.6 * d), (cx, cy + 2.2 * d), (cx + 4.0, cy - 1.6 * d)],
                         color, 1.7)

        @objc.python_method
        def _arrow_up(self, cx, cy, color):
            self._stroke([(cx, cy + 4.0), (cx, cy - 4.0)], color, 1.8)
            self._stroke([(cx - 3.4, cy - 0.7), (cx, cy - 4.2), (cx + 3.4, cy - 0.7)], color, 1.8)

        # -- drawRect ---------------------------------------------------------
        def drawRect_(self, rect):
            app = self.app
            if app is None:
                return
            state = app.state
            ph = app.pulse_phase
            DARK = "#000000"

            # pill body: deep charcoal with a soft hairline
            self._pill_rect(2, 2, W - 4, PILL_H - 4, (PILL_H - 4) / 2.0, BG_PILL, LINE, 1.0)

            # left button + state glyph
            cx, cy = 22.0, PILL_H / 2.0
            if state in ("idle", "done"):
                self._circle(cx, cy, 14.0, fill=ACCENT)
                self._bars(cx, cy, DARK, ph, animate=False)
            elif state == "error":
                self._circle(cx, cy, 14.0, fill=AMBER)
                self._bars(cx, cy, DARK, ph, animate=False)
            elif state in ("starting", "listening"):
                self._circle(cx, cy, 18.5, stroke=AMBER, width=1.6, alpha=0.45 if ph % 2 == 0 else 0.18)
                self._circle(cx, cy, 14.0, fill=AMBER)
                self._bars(cx, cy, DARK, ph, animate=True)
            elif state == "transcribing":
                self._circle(cx, cy, 18.5, stroke=BLUE, width=1.6, alpha=0.45 if ph % 2 == 0 else 0.18)
                self._circle(cx, cy, 14.0, fill="#000000", stroke="#ffffff", width=1.3)
                self._bars(cx, cy, "#ffffff", ph, animate=True)
            else:  # working
                self._circle(cx, cy, 18.5, stroke=BLUE, width=1.5, alpha=0.42 if ph % 2 == 0 else 0.14)
                self._circle(cx, cy, 14.0, fill="#000000", stroke="#ffffff", width=1.3)
                self._pill_rect(cx - 3.8, cy - 3.8, 7.6, 7.6, 2.2, "#ffffff")

            # single status line
            if state == "idle":
                text, color = "Talk or type…", MUTED
            elif state == "starting":
                text, color = "Starting mic…", TEXT
            elif state == "listening":
                text, color = "Listening…", TEXT
            elif state == "transcribing":
                text, color = (app.subtitle or "Transcribing…"), TEXT
            elif state == "working":
                text, color = (app.subtitle or "Working…"), "#d6d6d6"
            elif state == "done":
                text, color = (app.subtitle or "Done."), TEXT
            else:
                text, color = (app.subtitle or "Something went wrong."), AMBER
            self._text(_fit(text, 29), 46, 13.5, 12.5, color)
            self._chevron(W - 20.0, cy, MUTED, up=app.expanded)

            if not app.expanded:
                return

            # -- expanded panel ---------------------------------------------
            top = PILL_H + 6
            self._pill_rect(2, top, W - 4, PANEL_H - 8, 16, BG_PANEL, LINE, 1.0)

            lines = [ln for ln in app.log if ln.strip()][-7:]
            y = top + 15
            if not lines:
                self._text("No events yet.", 18, y, 11, MUTED)
            for line in lines:
                color = MUTED
                if line.startswith("You:"):
                    color = TEXT
                elif ("blocked" in line or "denied" in line or "✗" in line
                      or "error" in line.lower() or "not connected" in line.lower()):
                    color = AMBER
                elif line.startswith("Goal:") or line.startswith("goal:"):
                    color = ACCENT
                self._text(_fit(line, 41), 18, y, 11, color)
                y += 16

            # provider row with status dot and a compact Connect button
            status, need_connect, connected = app.provider_status()
            self._circle(20.0, CONNECT_Y + 7.5, 3.2, fill=ACCENT if connected else AMBER)
            self._text(_fit(status, 27), 29, CONNECT_Y, 10.5, TEXT if connected else AMBER)
            self._pill_rect(W - 78, CONNECT_Y - 3, 64, 22, 11, "#ffffff", None, 0.0)
            self._text("Connect", W - 46, CONNECT_Y + 2.5, 10, "#000000", bold=True, center=True)

            # input capsule + circular send button
            self._pill_rect(12, ENTRY_Y - 3, W - 12 - 44, 34, 17, "#000000", "#4a4a4a", 1.0)
            self._circle(W - 24, ENTRY_Y + 14, 13.5, fill="#ffffff")
            self._arrow_up(W - 24, ENTRY_Y + 14, "#000000")

            # footer
            self._text("Esc to hide  ·  drag to move", 18, FULL_H - 21, 9.5, "#8f8f8f")
            self._text("Quit", W - 28, FULL_H - 21, 10, "#ffffff", bold=True, center=True)

        # -- clicks + dragging --------------------------------------------------
        def mouseDown_(self, event):
            app = self.app
            if app is None:
                return
            self._drag_start = NSEvent.mouseLocation()
            self._drag_origin = (app.win_x, app.win_y_top)
            self._drag_moved = False

        def mouseDragged_(self, event):
            app = self.app
            if app is None or self._drag_start is None:
                return
            cur = NSEvent.mouseLocation()
            dx = float(cur.x) - float(self._drag_start.x)
            dy = float(cur.y) - float(self._drag_start.y)
            if not self._drag_moved and (abs(dx) + abs(dy)) < 3.0:
                return
            self._drag_moved = True
            ox, oy = self._drag_origin
            app.drag_to(ox + dx, oy - dy)

        def mouseUp_(self, event):
            app = self.app
            if app is None:
                return
            moved = self._drag_moved
            self._drag_start = None
            self._drag_moved = False
            if moved:
                return  # it was a drag, not a click
            loc = event.locationInWindow()
            h = self.bounds().size.height
            x, y = float(loc.x), float(h - loc.y)
            app.handle_click(x, y)

        def keyDown_(self, event):
            app = self.app
            if app is None:
                return
            if event.keyCode() == 53:  # Escape
                if app.expanded:
                    app._set_expanded(False)
                return
            objc.super(PillView, self).keyDown_(event)


class PillApp(NSObject):
    """Controller: owns the window, capture feed, voice I/O and job worker."""

    @objc.python_method
    def configure(self, llm_config, settings, mode="review", mute=False, source=None,
                  backend_factory=make_backend, client_factory=None, eyes=None,
                  capture_interval=0.5):
        if not _HAS_APPKIT:
            raise RuntimeError("the pill needs pyobjc AppKit (macOS): pip install pyobjc-framework-Quartz")

        self.cfg = llm_config
        self.settings = settings
        self.mode = mode if mode in MODE_COLORS else "review"
        self.max_steps = int(settings.get("max_steps") or 25)
        self.capture_interval = capture_interval
        self.backend_factory = backend_factory
        self.client_factory = client_factory or (lambda: ChatClient(self.cfg))
        self.eyes = eyes
        self.source = source or MacScreenCapture(max_width=int(settings.get("max_width") or 1280))
        self.buffer = FrameBuffer()
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.speaker = Speaker(enabled=not mute)

        self.state = "idle"
        self.subtitle = ""
        self.log: list = []
        self.expanded = os.environ.get("OPENSKYDIVE_PILL_EXPANDED") == "1"
        self.pulse_phase = 0
        self._executor: Optional[Executor] = None
        self._recorder: Optional[MicRecorder] = None
        self._auto_stop_at = 0.0
        self._capture_error = ""
        self._capture_thread: Optional[CaptureThread] = None
        self._quitting = False
        self._entry = None
        self._window = None
        self._view = None

        # -- app + window ----------------------------------------------------
        nsapp = NSApplication.sharedApplication()
        nsapp.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

        screen = NSScreen.mainScreen().frame()
        screen_w, screen_h = float(screen.size.width), float(screen.size.height)
        self._screen_w = screen_w
        self.win_x = max(0.0, screen_w - W - MARGIN)
        self.win_y_top = TOP  # top-left corner, points from the top of the screen
        self._screen_h = screen_h

        self._window = PillWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            self._frame_for(FULL_H if self.expanded else PILL_H), NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False)
        win = self._window
        win.setLevel_(NSStatusWindowLevel)
        behavior = (
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorIgnoresCycle
        )
        win.setCollectionBehavior_(behavior)
        win.setOpaque_(False)
        win.setBackgroundColor_(NSColor.clearColor())
        win.setHasShadow_(True)
        win.setReleasedWhenClosed_(False)
        win.setHidesOnDeactivate_(False)
        win.setCanHide_(False)
        win.setIgnoresMouseEvents_(False)
        win.setMovableByWindowBackground_(False)

        self._view = PillView.alloc().initWithFrame_(NSMakeRect(0, 0, W, FULL_H if self.expanded else PILL_H))
        self._view.app = self
        win.setContentView_(self._view)

        # native text field for typed requests (shown when expanded)
        self._entry = NSTextField.alloc().initWithFrame_(NSMakeRect(24, ENTRY_Y, W - 76, 28))
        self._entry.setEditable_(True)
        self._entry.setSelectable_(True)
        self._entry.setBezeled_(False)
        self._entry.setDrawsBackground_(False)
        self._entry.setTextColor_(_color(TEXT))
        self._entry.setFont_(_font(12.5))
        self._entry.setFocusRingType_(1)  # none
        self._entry.setPlaceholderString_("Type a goal…")
        self._entry.setTarget_(self)
        self._entry.setAction_("submitTyped:")
        self._view.addSubview_(self._entry)
        self._entry.setHidden_(not self.expanded)

        # -- capture feed ----------------------------------------------------
        self._start_capture()
        return self

    # ------------------------------------------------------------------ helpers
    @objc.python_method
    def _frame_for(self, height: float):
        return NSMakeRect(self.win_x, self._screen_h - self.win_y_top - height, W, height)

    @objc.python_method
    def drag_to(self, x: float, y_top: float) -> None:
        """Move the pill window (drag), keeping it on screen."""
        h = FULL_H if self.expanded else PILL_H
        x = max(0.0, min(self._screen_w - W, x))
        y_top = max(0.0, min(self._screen_h - h, y_top))
        self.win_x, self.win_y_top = x, y_top
        try:
            self._window.setFrameOrigin_(NSMakePoint(x, self._screen_h - y_top - h))
        except Exception:
            pass

    @objc.python_method
    def _apply_geometry(self) -> None:
        h = FULL_H if self.expanded else PILL_H
        if self._window is not None:
            self._window.setFrame_display_(self._frame_for(h), True)
            self._view.setFrame_(NSMakeRect(0, 0, W, h))
            if self._entry is not None:
                if self.expanded:
                    self._entry.setFrame_(NSMakeRect(24, ENTRY_Y, W - 76, 28))
                    self._entry.setHidden_(False)
                else:
                    self._entry.setHidden_(True)
                    try:
                        self._window.makeFirstResponder_(None)
                    except Exception:
                        pass
            self._view.setNeedsDisplay_(True)

    @objc.python_method
    def _redraw(self) -> None:
        if self._view is not None:
            self._view.setNeedsDisplay_(True)

    @objc.python_method
    def _append_log(self, text: str) -> None:
        self.log.append(text)
        if len(self.log) > 80:
            self.log = self.log[-80:]

    @objc.python_method
    def _set_state(self, state: str, subtitle: Optional[str] = None) -> None:
        self.state = state
        if subtitle is not None:
            self.subtitle = subtitle
        self._redraw()

    @objc.python_method
    def provider_status(self):
        """(text, needs_connect, connected) shown in the expanded panel."""
        from . import opencode_go

        if opencode_go.is_opencode_go(self.settings):
            info = opencode_go.connection_info(self.settings)
            model = str(info["model"])
            short = "DeepSeek V4.1 Fast" if "deepseek-v4.1-flash-fast" in model else model
            if info["connected"]:
                return f"{short} · {info['effort']}", False, True
            return "OpenCode Go · not connected", True, False
        return _fit(str(self.cfg.model), 26), False, True

    @objc.python_method
    def _set_eyes_from_settings(self, s) -> None:
        if not s.get("text_eyes"):
            self.eyes = None
            return
        try:
            from .eyes import TextEyes, vision_available

            if vision_available():
                self.eyes = TextEyes()
        except Exception:
            self.eyes = None

    @objc.python_method
    def _apply_saved_config(self) -> None:
        """Reload settings from disk and rebuild the model client in place."""
        from .cli import _llm_config, _settings
        from .llm import ChatClient

        class _NoFlags:
            pass

        try:
            s = _settings(_NoFlags())
        except Exception as exc:
            self._append_log(f"could not reload config: {exc}")
            return
        self.settings = s
        self.max_steps = int(s.get("max_steps") or 25)
        self.cfg = _llm_config(s)
        self.client_factory = lambda: ChatClient(self.cfg)
        self._set_eyes_from_settings(s)

    @objc.python_method
    def _open_connect_dialog(self) -> None:
        """Connect OpenCode Go: paste an API key, use OpenCode sign-in, or open the console."""
        from . import opencode_go
        from .config import load_config, save_config

        try:
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            self._window.makeKeyAndOrderFront_(None)
        except Exception:
            pass
        alert = NSAlert.alloc().init()
        alert.setMessageText_("Connect OpenCode Go")
        alert.setInformativeText_(
            "Paste an OpenCode Go API key below, or use the OpenCode app sign-in on this Mac. "
            "Get a key at opencode.ai/console.")
        field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 340, 24))
        field.setPlaceholderString_("OpenCode Go API key (optional)")
        alert.setAccessoryView_(field)
        alert.addButtonWithTitle_("Use OpenCode sign-in")   # 1000, default
        alert.addButtonWithTitle_("Save key")               # 1001
        alert.addButtonWithTitle_("Open console")           # 1002 (browser)
        alert.addButtonWithTitle_("Cancel")                 # 1003
        try:
            response = alert.runModal()
        except Exception as exc:
            self._append_log(f"connect dialog failed: {exc}")
            self._redraw()
            return

        if response == 1002:
            try:
                NSWorkspace.sharedWorkspace().openURL_(
                    NSURL.URLWithString_(opencode_go.CONSOLE_URL))
            except Exception:
                pass
            self._append_log("Opened opencode.ai/console in your browser — copy a key, then click Connect.")
            self._redraw()
            return
        if response == 1001:
            key = str(field.stringValue()).strip()
            if not key:
                self._append_log("No key entered — nothing changed.")
                self._redraw()
                return
            existing = load_config()
            existing.update(opencode_go.connect_config(api_key=key))
            save_config(existing)
            self._apply_saved_config()
            self._append_log("Connected to OpenCode Go with your API key.")
            self.speaker.say("Connected to OpenCode Go.")
            self._redraw()
            return
        if response == 1000:
            local = opencode_go.local_signin()
            if local is None:
                self._append_log("No OpenCode sign-in found on this Mac — paste an API key instead.")
                self._redraw()
                return
            existing = load_config()
            existing.update(opencode_go.connect_config(api_key=None))
            existing.pop("api_key", None)
            save_config(existing)
            self._apply_saved_config()
            who = local.get("email") or "your OpenCode account"
            self._append_log(f"Connected to OpenCode Go via OpenCode sign-in ({who}).")
            self.speaker.say("Connected to OpenCode Go.")
            self._redraw()
            return

    @objc.python_method
    def _prompt_accessibility(self) -> None:
        """Ask macOS to show its "grant Accessibility" prompt (once)."""
        try:
            from ApplicationServices import (  # type: ignore
                AXIsProcessTrustedWithOptions,
                kAXTrustedCheckOptionPrompt,
            )

            AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
        except Exception:
            pass

    @objc.python_method
    def _start_capture(self) -> None:
        try:
            first = self.source.capture()
            self.buffer.push(first)
        except Exception as exc:
            self._capture_error = str(exc)
            return
        self._capture_thread = CaptureThread(
            self.source, self.buffer, interval=self.capture_interval,
            on_error=lambda e: self.q.put(("capture_error", str(e))),
        )
        self._capture_thread.start()

    # ------------------------------------------------------------------- start
    def start_(self, timer) -> None:
        # show without stealing focus from the app the user is in
        self._window.orderFrontRegardless()
        self._apply_geometry()

        from . import opencode_go
        go_not_connected = False
        if opencode_go.is_opencode_go(self.settings):
            info = opencode_go.connection_info(self.settings)
            if not info["connected"]:
                go_not_connected = True
                self._append_log("OpenCode Go is not connected — click Connect to paste an API key or use the OpenCode sign-in.")

        if accessibility_permission() is False and self.mode in ("review", "auto"):
            self._append_log(
                "Accessibility permission is off: I can open apps, but clicking and typing "
                "need Settings > Privacy & Security > Accessibility.")
            note = "  ·  accessibility off"
            self._prompt_accessibility()
        else:
            note = ""
        if self._capture_error:
            self.subtitle = "Screen capture failed — check Screen Recording"
            self._append_log(self._capture_error)
        elif go_not_connected:
            self.subtitle = "Click Connect to link OpenCode Go"
        else:
            self.subtitle = f"Click ● and speak{note}"
        self._redraw()
        self.speaker.say("OpenSkydive ready.")

        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.06, self, b"pumpQueue:", None, True)
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.42, self, b"tick:", None, True)

    # --------------------------------------------------------------- UI events
    @objc.python_method
    def handle_click(self, x: float, y: float) -> None:
        # mic / stop button (round target)
        if (x - 22.0) ** 2 + (y - PILL_H / 2.0) ** 2 <= 20.0 ** 2:
            self._on_mic()
            return
        # expand chevron (right end of the pill)
        if x >= W - 44 and 2 <= y <= PILL_H - 2:
            self._set_expanded(not self.expanded)
            return
        if not self.expanded:
            return
        # connect button
        if W - 80 <= x <= W - 12 and CONNECT_Y - 6 <= y <= CONNECT_Y + 22:
            self._open_connect_dialog()
            return
        # send button
        if x >= W - 44 and ENTRY_Y - 6 <= y <= ENTRY_Y + 34:
            self._submit_typed()
            return
        # quit
        if x >= W - 60 and y >= FULL_H - 34:
            self.quit_(None)
            return
        # click on log area gives keyboard focus to the entry
        if y >= PILL_H + 6:
            self._focus_entry()

    def _focus_entry(self) -> None:
        try:
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            self._window.makeKeyAndOrderFront_(None)
            self._window.makeFirstResponder_(self._entry)
        except Exception:
            pass

    @objc.python_method
    def _set_expanded(self, value: bool) -> None:
        self.expanded = bool(value)
        self._apply_geometry()
        if self.expanded:
            self._focus_entry()
        self._redraw()

    @objc.python_method
    def _on_mode(self) -> None:
        if self.state == "working":
            return
        self.mode = mode_cycle(self.mode)
        self._append_log(f"Mode: {self.mode}")
        note = ""
        if self.mode == "auto" and accessibility_permission() is False:
            note = " (accessibility still denied)"
        self.subtitle = f"Mode: {self.mode}{note}"
        self.speaker.say(MODE_BLURB[self.mode])
        self._redraw()

    def submitTyped_(self, sender) -> None:
        self._submit_typed()

    @objc.python_method
    def _submit_typed(self) -> None:
        if self._entry is None:
            return
        text = str(self._entry.stringValue()).strip()
        if not text:
            return
        self._entry.setStringValue_("")
        if self.state == "working":
            self._append_log("Still working — click ■ to stop first.")
            self._redraw()
            return
        self._append_log(f"You: {text}")
        self._start_job(text)

    @objc.python_method
    def _on_mic(self) -> None:
        if self.state in ("idle", "done", "error"):
            self._begin_listen()
        elif self.state == "listening":
            self._end_listen()
        elif self.state == "working":
            self._stop_job()

    # ---------------------------------------------------------------- listening
    @objc.python_method
    def _begin_listen(self) -> None:
        if self.state in ("starting", "listening", "transcribing", "working"):
            return
        self.speaker.stop()
        self._set_state("starting", "Checking microphone…")
        threading.Thread(target=self._prepare_mic, daemon=True,
                         name="openskydive-mic-prep").start()

    @objc.python_method
    def _prepare_mic(self) -> None:
        try:
            if not request_mic_access(timeout=45.0):
                self.q.put(("mic_denied", "Microphone permission not granted. Allow it in "
                            "System Settings > Privacy & Security > Microphone, or type below."))
                return
            if speech_status() != 3 and not request_speech_access(timeout=25.0):
                self.q.put(("mic_denied", "Speech Recognition permission not granted. Allow it "
                            "in System Settings > Privacy & Security > Speech Recognition, or type below."))
                return
            recorder = MicRecorder()
            recorder.start()
            self._recorder = recorder
            self.q.put(("mic_started",))
        except Exception as exc:
            self.q.put(("mic_error", str(exc)))

    @objc.python_method
    def _handle_mic_started(self) -> None:
        if self.state != "starting":
            return
        self.state = "listening"
        self.subtitle = "Speak now — click ■ when done"
        self._auto_stop_at = time.time() + 8.0
        self._redraw()

    @objc.python_method
    def _end_listen(self) -> None:
        if self.state != "listening":
            return
        self._auto_stop_at = 0.0
        recorder, self._recorder = self._recorder, None
        self.state = "transcribing"
        self.subtitle = "Transcribing…"
        self._redraw()
        threading.Thread(target=self._finish_recording, args=(recorder,), daemon=True,
                         name="openskydive-transcribe").start()

    @objc.python_method
    def _finish_recording(self, recorder: Optional[MicRecorder]) -> None:
        path = None
        try:
            path = recorder.stop() if recorder is not None else None
            if not path:
                self.q.put(("transcript", ""))
                return
            text = transcribe_file(
                path, on_partial=lambda t: self.q.put(("partial", t)), timeout=25.0)
            self.q.put(("transcript", text))
        except Exception as exc:
            print(f"[pill] transcription error: {exc}", flush=True)
            self.q.put(("transcript_failed",))
        finally:
            delete_file(path)

    @objc.python_method
    def _handle_transcript(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            self._set_state("idle", "Didn't catch that — click ● and try again")
            self.speaker.say("I didn't catch that. Try again.")
            return
        self._append_log(f"You: {text}")
        self._start_job(text)

    # -------------------------------------------------------------------- jobs
    @objc.python_method
    def _start_job(self, goal: str) -> None:
        if self.state == "working":
            return
        self.state = "working"
        self.subtitle = "Working…"
        self._redraw()
        mode = self.mode
        threading.Thread(target=self._run_job, args=(goal, mode), daemon=True,
                         name="openskydive-pill-job").start()

    @objc.python_method
    def _run_job(self, goal: str, mode: str) -> None:
        try:
            latest = self.buffer.latest
            if latest is None:
                self.q.put(("finished", "error",
                            "No screen frames — check Screen Recording permission"))
                return
            # Map 0..1000 coordinates with the REAL display size (points),
            # never the downscaled screenshot size.
            geo = geometry_for_frame(self.source, latest)
            executor = Executor(self.backend_factory(), geometry=geo)
            self._executor = executor
            engine = Engine(
                self.client_factory(), self.buffer, executor,
                mode=Mode(mode), approver=None, overlay=NullOverlay(),
                on_event=lambda t: self.q.put(("event", t)),
                max_rounds=self.max_steps, settle_seconds=0.6, eyes=self.eyes,
                wait_fresh=True,
            )
            outcome = engine.run_goal(goal)
            self.q.put(("finished", outcome.status, outcome.summary,
                        outcome.rounds, outcome.actions))
        except Exception as exc:
            self.q.put(("finished", "error", f"planner error: {exc}", 0, 0))
        finally:
            self._executor = None

    @objc.python_method
    def _stop_job(self) -> None:
        executor = self._executor
        if executor is not None:
            executor.request_stop()
            self.subtitle = "Stopping…"
            self._redraw()

    # --------------------------------------------------------------- timers/queue
    def pumpQueue_(self, timer) -> None:
        if self._quitting:
            return
        try:
            while True:
                self._handle_message(self.q.get_nowait())
        except queue.Empty:
            pass
        # auto-stop the recording after 8 seconds
        if self.state == "listening" and self._auto_stop_at and time.time() >= self._auto_stop_at:
            self._end_listen()

    @objc.python_method
    def _handle_message(self, msg: tuple) -> None:
        kind = msg[0]
        if kind == "event":
            raw = msg[1]
            sraw = raw.strip()
            phrase = humanize(raw)
            print(f"[pill] {phrase or sraw}", flush=True)
            if visible_in_log(raw):
                self._append_log(phrase or sraw)
            if phrase:
                if sraw.startswith("goal:"):
                    # Quiet while working: no "Working on…" narration.
                    self.subtitle = "Working…"
                else:
                    self.subtitle = _fit(phrase, 27)
                if should_speak(raw):
                    self.speaker.say(phrase)
            if ("Accessibility permission not granted" in raw
                    and not getattr(self, "_prompted_accessibility_live", False)):
                # First blocked action this session: show macOS's own prompt so
                # the user can jump straight to the Accessibility toggle.
                self._prompted_accessibility_live = True
                self._prompt_accessibility()
            self._redraw()
        elif kind == "partial":
            if self.state == "transcribing":
                self.subtitle = _fit(msg[1], 38)
                self._redraw()
        elif kind == "transcript":
            self._handle_transcript(msg[1])
        elif kind == "transcript_failed":
            self._set_state("idle", "Didn't catch that — try again or type below")
            self._append_log("voice: didn't catch that — try again or type below")
            self.speaker.say("I didn't catch that. Try again, or type below.")
        elif kind == "mic_started":
            self._handle_mic_started()
        elif kind == "mic_denied":
            self._set_state("idle", "Mic unavailable — type below")
            self._append_log(msg[1])
            if not self.expanded:
                self._set_expanded(True)
            self.speaker.say("I can't use the microphone yet. Type your request below.")
        elif kind == "mic_error":
            self._set_state("idle", "Voice unavailable — type below")
            self._append_log(f"voice: {msg[1]}")
            if not self.expanded:
                self._set_expanded(True)
        elif kind == "capture_error":
            self._capture_error = msg[1]
            self._append_log(f"capture error: {msg[1]}")
            self._redraw()
        elif kind == "finished":
            status, summary = msg[1], msg[2] or ""
            rounds = msg[3] if len(msg) > 3 else 0
            actions = msg[4] if len(msg) > 4 else 0
            if status == "done":
                self.state = "done"
                self.subtitle = summary or "Done."
            elif status == "failed":
                self.state = "error"
                self.subtitle = summary or "I couldn't do that."
            elif status == "stopped":
                self.state = "idle"
                self.subtitle = "Stopped."
                self.speaker.say("Stopped.")
            elif status == "max_steps":
                self.state = "error"
                self.subtitle = "Step limit reached."
                self.speaker.say("I reached the step limit.")
            else:
                self.state = "error"
                low = (summary or "").lower()
                if "401" in low or "unauthorized" in low or "invalid api key" in low:
                    self.subtitle = "Not connected — click Connect"
                    self._append_log("not connected to OpenCode Go — click Connect in the panel")
                    self.speaker.say("I'm not connected to OpenCode Go yet. "
                                     "Open the panel and click Connect.")
                else:
                    self.subtitle = _fit(summary or "Something went wrong.", 38)
                    self.speaker.say(summary or "Something went wrong.")
            extra = []
            if actions:
                extra.append(f"{actions} action(s)")
            if rounds:
                extra.append(f"{rounds} round(s)")
            self._append_log(f"[{status}{', ' + ', '.join(extra) if extra else ''}]")
            self._redraw()

    def tick_(self, timer) -> None:
        if self._quitting:
            return
        self.pulse_phase += 1
        if self.state in ("starting", "listening", "transcribing", "working"):
            self._redraw()

    # --------------------------------------------------------------------- quit
    def quit_(self, sender) -> None:
        if self._quitting:
            return
        self._quitting = True
        try:
            self._stop_job()
        except Exception:
            pass
        try:
            if self._recorder is not None:
                path = self._recorder.stop()
                delete_file(path)
        except Exception:
            pass
        try:
            self.speaker.close()
        except Exception:
            pass
        if self._capture_thread is not None:
            self._capture_thread.stop()
        try:
            NSApplication.sharedApplication().terminate_(None)
        except Exception:
            pass

    @objc.python_method
    def run(self) -> None:
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.05, self, b"start:", None, False)
        NSApplication.sharedApplication().run()


def run_pill(llm_config: LLMConfig, settings: Dict[str, Any], mode: str = "review",
             mute: bool = False, eyes=None, backend_factory=make_backend) -> None:
    from .eyes import TextEyes, vision_available

    if eyes is None and settings.get("text_eyes") and vision_available():
        eyes = TextEyes()
    app = PillApp.alloc().init()
    app.configure(llm_config, settings, mode=mode, mute=mute, eyes=eyes,
                  backend_factory=backend_factory, capture_interval=0.5)
    app.run()
