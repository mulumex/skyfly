"""On-screen overlay: rings, boxes, arrows and status text.

Skydive draws on top of the screen to show what it is doing and to guide the
user. Ours is a transparent Tkinter canvas. Tk is part of Python on macOS, so
this needs no third-party dependency. In headless/test environments a
recording overlay stands in.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional


class NullOverlay:
    """Records annotations instead of drawing them."""

    def __init__(self) -> None:
        self.annotations: List[tuple] = []
        self.messages: List[str] = []
        self.cleared = 0

    def point(self, x: int, y: int, label: str = "") -> None:
        self.annotations.append(("point", x, y, label))

    def box(self, x: int, y: int, w: int, h: int, label: str = "") -> None:
        self.annotations.append(("box", x, y, w, h, label))

    def arrow(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.annotations.append(("arrow", x1, y1, x2, y2))

    def say(self, text: str) -> None:
        self.messages.append(text)

    def clear(self) -> None:
        self.cleared += 1
        self.annotations.clear()

    def close(self) -> None:
        pass


class TkOverlay:
    """A fullscreen click-through canvas (best effort; needs a display)."""

    def __init__(self, hold_seconds: float = 4.0) -> None:
        self.hold_seconds = hold_seconds
        self._annotations: List[tuple] = []
        self._message = ""
        self._lock = threading.Lock()
        self._root = None
        self._canvas = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._width = 0
        self._height = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="openskydive-overlay")
        self._thread.start()
        # Give Tk a moment to create the window.
        for _ in range(50):
            if self._root is not None:
                return
            time.sleep(0.02)

    def _run(self) -> None:
        try:
            import tkinter as tk
        except Exception:
            return
        root = tk.Tk()
        root.overrideredirect(True)
        try:
            root.attributes("-topmost", True)
            root.attributes("-alpha", 0.9)
        except Exception:
            pass
        self._width = root.winfo_screenwidth()
        self._height = root.winfo_screenheight()
        root.geometry(f"{self._width}x{self._height}+0+0")
        canvas = tk.Canvas(root, width=self._width, height=self._height, bg="black")
        # Transparent-ish dark wash; on macOS true transparency needs a
        # private API, so we keep the window subtle and click-through-ish
        # by making it small enough not to block work for long.
        canvas.pack()
        self._canvas = canvas
        self._root = root
        root.update_idletasks()
        while not self._stop.is_set():
            try:
                self._redraw()
                root.update()
            except Exception:
                break
            self._stop.wait(0.05)
        try:
            root.destroy()
        except Exception:
            pass

    def _redraw(self) -> None:
        if self._canvas is None:
            return
        canvas = self._canvas
        canvas.delete("all")
        with self._lock:
            anns = list(self._annotations)
            message = self._message
        for ann in anns:
            kind = ann[0]
            if kind == "point":
                _, x, y, label = ann
                cx, cy = x / 1000 * self._width, y / 1000 * self._height
                canvas.create_oval(cx - 18, cy - 18, cx + 18, cy + 18, outline="cyan", width=4)
                if label:
                    canvas.create_text(cx, cy - 30, text=label, fill="cyan", font=("Helvetica", 14, "bold"))
            elif kind == "box":
                _, x, y, w, h, label = ann
                x0, y0 = x / 1000 * self._width, y / 1000 * self._height
                x1, y1 = x0 + w / 1000 * self._width, y0 + h / 1000 * self._height
                canvas.create_rectangle(x0, y0, x1, y1, outline="lime", width=4)
                if label:
                    canvas.create_text(x0, y0 - 12, text=label, fill="lime", anchor="w",
                                       font=("Helvetica", 14, "bold"))
            elif kind == "arrow":
                _, x1n, y1n, x2n, y2n = ann
                canvas.create_line(x1n / 1000 * self._width, y1n / 1000 * self._height,
                                   x2n / 1000 * self._width, y2n / 1000 * self._height,
                                   fill="orange", width=4, arrow="last")
        if message:
            canvas.create_text(self._width // 2, 40, text=message, fill="white",
                               font=("Helvetica", 18, "bold"))

    # -- API (same surface as NullOverlay) --------------------------------
    def point(self, x: int, y: int, label: str = "") -> None:
        with self._lock:
            self._annotations.append(("point", x, y, label))

    def box(self, x: int, y: int, w: int, h: int, label: str = "") -> None:
        with self._lock:
            self._annotations.append(("box", x, y, w, h, label))

    def arrow(self, x1: int, y1: int, x2: int, y2: int) -> None:
        with self._lock:
            self._annotations.append(("arrow", x1, y1, x2, y2))

    def say(self, text: str) -> None:
        with self._lock:
            self._message = text

    def clear(self) -> None:
        with self._lock:
            self._annotations.clear()
            self._message = ""

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def make_overlay(enabled: bool = True) -> object:
    if not enabled:
        return NullOverlay()
    overlay = TkOverlay()
    try:
        overlay.start()
        if overlay._root is None:
            return NullOverlay()
        return overlay
    except Exception:
        return NullOverlay()
