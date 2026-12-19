"""Frames, display geometry and the changed-frame buffer.

The core idea borrowed from Skydive's public description: the model should
see a *stream* of screen frames with timestamps, not one screenshot per
request/response round-trip. We keep every frame that changed since the model
last looked, and each frame carries the time it was captured so the model can
reason about the passage of time.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Deque, Iterable, List, Optional
from collections import deque


@dataclass(frozen=True)
class DisplayGeometry:
    """The display the agent acts on.

    ``width_px``/``height_px`` are physical pixels of the captured image,
    ``width_pt``/``height_pt`` are logical points as used by the window server
    (what mouse events take). Retina displays have ``scale == 2``.
    """

    width_px: int
    height_px: int
    width_pt: float
    height_pt: float

    @property
    def scale(self) -> float:
        if self.width_pt <= 0:
            return 1.0
        return self.width_px / self.width_pt

    def to_screen(self, x_norm: float, y_norm: float) -> tuple:
        """Map model coordinates (0..1000 on each axis) to screen points.

        Resolution-independent coordinates mean the same plan works on a
        Retina laptop and an external monitor.
        """
        x = max(0.0, min(1000.0, float(x_norm))) / 1000.0 * self.width_pt
        y = max(0.0, min(1000.0, float(y_norm))) / 1000.0 * self.height_pt
        return (x, y)


@dataclass(frozen=True)
class Frame:
    """One captured screen image."""

    index: int
    image: bytes
    mime: str
    width: int
    height: int
    captured_at: float  # wall clock, seconds
    captured_mono: float  # monotonic clock, seconds
    fingerprint: str

    @property
    def age(self) -> float:
        return max(0.0, time.monotonic() - self.captured_mono)


def fingerprint(data: bytes) -> str:
    """Stable content hash used for change detection."""
    return hashlib.sha1(data).hexdigest()


class FrameBuffer:
    """Thread-safe store of recent frames with change gating.

    The capture thread pushes frames; the engine asks for everything that
    changed since it last looked. Unchanged frames are dropped (only the
    newest timestamp is kept as the "latest frame"), which is what keeps the
    model's context small while it still sees motion.
    """

    def __init__(self, max_frames: int = 8) -> None:
        self._lock = threading.Lock()
        self._frames: Deque[Frame] = deque(maxlen=max_frames)
        self._latest: Optional[Frame] = None
        self._last_fingerprint: Optional[str] = None
        self._changed = threading.Condition(self._lock)
        self._count = 0

    def push(self, frame: Frame) -> bool:
        """Store a frame. Returns True when it differed from the previous one."""
        with self._lock:
            self._latest = frame
            if frame.fingerprint == self._last_fingerprint:
                # Even unchanged captures refresh ``latest``; wake waiters so
                # they can observe the new capture timestamp.
                self._changed.notify_all()
                return False
            self._last_fingerprint = frame.fingerprint
            self._frames.append(frame)
            self._count += 1
            self._changed.notify_all()
            return True

    def wait_for_frame_after(self, mono: float, timeout: float) -> Optional[Frame]:
        """Wait until a capture newer than ``mono`` (monotonic) exists.

        Used after actions to make sure the next look is at a frame captured
        *after* the action had time to take effect, not a stale buffered one.
        Returns that frame, or the latest frame on timeout, or None if empty.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._changed:
            while True:
                if self._latest is not None and self._latest.captured_mono > mono:
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self._latest
                self._changed.wait(remaining)

    @property
    def latest(self) -> Optional[Frame]:
        with self._lock:
            return self._latest

    @property
    def received(self) -> int:
        with self._lock:
            return self._count

    def since(self, last_index: int) -> List[Frame]:
        """All changed frames with ``index > last_index``, oldest first."""
        with self._lock:
            return [f for f in self._frames if f.index > last_index]

    def wait_for_change(self, last_index: int, timeout: float) -> Optional[Frame]:
        """Block until a changed frame newer than ``last_index`` exists."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._changed:
            while True:
                newer = [f for f in self._frames if f.index > last_index]
                if newer:
                    return newer[-1]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._changed.wait(remaining)

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()


def relative_times(frames: Iterable[Frame]) -> List[tuple]:
    """Pair frames with their time offset from the newest frame, in seconds."""
    frames = list(frames)
    if not frames:
        return []
    newest = frames[-1].captured_mono
    return [(f, round(newest - f.captured_mono, 2)) for f in frames]
