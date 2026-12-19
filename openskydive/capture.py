"""Screen capture on macOS.

``screencapture`` is a system tool that needs the Screen Recording
permission; ``sips`` downscales the image so each frame stays cheap to send to
a model. Both are ordinary subprocesses, so this module has no third-party
dependencies. Display geometry comes from Quartz when pyobjc is available
(points vs. pixels matters for Retina displays) and falls back to the captured
image size otherwise.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from typing import Callable, Optional

from .frames import DisplayGeometry, Frame, FrameBuffer, fingerprint

DEFAULT_MAX_WIDTH = 1280
DEFAULT_INTERVAL = 0.5


class CaptureError(RuntimeError):
    """Raised when the screen cannot be captured."""


def _run(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
    )


def screen_capture_permission() -> Optional[bool]:
    """Best-effort Screen Recording permission check (None = unknown)."""
    try:
        from Quartz import CGPreflightScreenCaptureAccess  # type: ignore

        return bool(CGPreflightScreenCaptureAccess())
    except Exception:
        return None


def accessibility_permission() -> Optional[bool]:
    """Best-effort Accessibility permission check (None = unknown)."""
    try:
        from ApplicationServices import AXIsProcessTrusted  # type: ignore

        return bool(AXIsProcessTrusted())
    except Exception:
        return None


def display_geometry(image_width: int, image_height: int) -> DisplayGeometry:
    """Geometry of the main display, in pixels and points."""
    try:
        from Quartz import (  # type: ignore
            CGDisplayBounds,
            CGDisplayPixelsHigh,
            CGDisplayPixelsWide,
            CGMainDisplayID,
        )

        main = CGMainDisplayID()
        bounds = CGDisplayBounds(main)
        w_px = int(CGDisplayPixelsWide(main)) or image_width
        h_px = int(CGDisplayPixelsHigh(main)) or image_height
        w_pt = float(bounds.size.width) or float(image_width)
        h_pt = float(bounds.size.height) or float(image_height)
        return DisplayGeometry(w_px, h_px, w_pt, h_pt)
    except Exception:
        return DisplayGeometry(
            image_width, image_height, float(image_width), float(image_height)
        )


def geometry_for_frame(source, frame) -> DisplayGeometry:
    """The display geometry to use for coordinate mapping.

    Frames are downscaled (e.g. 1280×832) but mouse events are posted in
    screen points (e.g. 1470×956). Mapping normalized 0..1000 coordinates
    with the frame's pixel size instead of the real display size would send
    every click ~13% up-and-left of its target. Prefer the capture source's
    real display geometry, falling back to Quartz and then the frame size.
    """
    geo = getattr(source, "geometry", None)
    if isinstance(geo, DisplayGeometry) and geo.width_pt > 0 and geo.height_pt > 0:
        return geo
    try:
        return display_geometry(frame.width, frame.height)
    except Exception:
        return DisplayGeometry(frame.width, frame.height, float(frame.width), float(frame.height))


class MacScreenCapture:
    """Captures the main display as a downscaled JPEG."""

    def __init__(self, max_width: int = DEFAULT_MAX_WIDTH) -> None:
        self.max_width = max_width
        self._lock = threading.Lock()
        self._counter = 0
        self._geometry: Optional[DisplayGeometry] = None

    def _screencapture(self, path: str) -> None:
        proc = _run(["screencapture", "-x", "-t", "jpg", path])
        if proc.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) == 0:
            stderr = proc.stderr.decode("utf-8", "replace").strip()
            raise CaptureError(
                "could not capture the screen"
                + (f": {stderr}" if stderr else "")
                + ". Grant Screen Recording permission to your terminal/app in "
                "System Settings > Privacy & Security > Screen Recording."
            )

    def _downscale(self, path: str) -> None:
        proc = _run(["sips", "-Z", str(self.max_width), path])
        if proc.returncode != 0:
            raise CaptureError(
                "could not downscale the screenshot: "
                + proc.stderr.decode("utf-8", "replace").strip()
            )

    def capture(self) -> Frame:
        with self._lock:
            self._counter += 1
            index = self._counter
        fd, path = tempfile.mkstemp(suffix=".jpg", prefix="openskydive-")
        os.close(fd)
        try:
            self._screencapture(path)
            self._downscale(path)
            with open(path, "rb") as fh:
                data = fh.read()
            if not data:
                raise CaptureError("captured an empty screenshot")
            width, height = _image_size(path)
            if self._geometry is None:
                self._geometry = display_geometry(width, height)
            return Frame(
                index=index,
                image=data,
                mime="image/jpeg",
                width=width,
                height=height,
                captured_at=time.time(),
                captured_mono=time.monotonic(),
                fingerprint=fingerprint(data),
            )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    @property
    def geometry(self) -> Optional[DisplayGeometry]:
        return self._geometry


def _image_size(path: str) -> tuple:
    """Read image dimensions with sips (no image library needed)."""
    proc = _run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", path])
    width = height = 0
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if line.startswith("pixelWidth:"):
            width = int(line.split(":")[1])
        elif line.startswith("pixelHeight:"):
            height = int(line.split(":")[1])
    if not width or not height:
        raise CaptureError("could not read screenshot dimensions")
    return width, height


class CaptureThread(threading.Thread):
    """Continuously captures frames into a buffer, in the background.

    This is what makes the feed continuous: the model always reasons about the
    newest frame, and slow model calls never freeze the screen stream.
    """

    def __init__(
        self,
        source: MacScreenCapture,
        buffer: FrameBuffer,
        interval: float = DEFAULT_INTERVAL,
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        super().__init__(daemon=True, name="openskydive-capture")
        self.source = source
        self.buffer = buffer
        self.interval = interval
        self.on_error = on_error
        self._stop = threading.Event()
        self.last_error: Optional[Exception] = None
        self.captures = 0

    def run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                frame = self.source.capture()
                self.buffer.push(frame)
                self.captures += 1
            except Exception as exc:  # keep the thread alive, report once
                self.last_error = exc
                if self.on_error is not None:
                    self.on_error(exc)
                    self.on_error = None
            elapsed = time.monotonic() - started
            self._stop.wait(max(0.05, self.interval - elapsed))

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()


class SyntheticCapture:
    """A capture source that draws simple deterministic images.

    Used by the offline demo and by tests so the whole pipeline can run
    without screen-recording permission or a real display.
    """

    def __init__(self, width: int = 1280, height: int = 800) -> None:
        self.width = width
        self.height = height
        self._counter = 0
        self._palette = [(30, 30, 40), (40, 34, 60), (28, 44, 52), (52, 40, 34)]

    def capture(self) -> Frame:
        self._counter += 1
        color = self._palette[self._counter % len(self._palette)]
        data = _solid_jpeg(self.width, self.height, color)
        return Frame(
            index=self._counter,
            image=data,
            mime="image/jpeg",
            width=self.width,
            height=self.height,
            captured_at=time.time(),
            captured_mono=time.monotonic(),
            fingerprint=fingerprint(data),
        )


def _solid_jpeg(width: int, height: int, color: tuple) -> bytes:
    """A minimal solid-colour JPEG, using Pillow when present.

    Without Pillow we fall back to a tiny 1x1 PNG that sips-less consumers can
    still treat as an image; tests only rely on bytes changing, not content.
    """
    try:
        from PIL import Image  # type: ignore
        import io

        img = Image.new("RGB", (width, height), color)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=70)
        return out.getvalue()
    except Exception:
        # 1x1 PNG with the colour's first byte in a comment-free minimal form.
        return _MINIMAL_PNG


# 1x1 transparent PNG.
_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)
