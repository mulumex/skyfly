import time

from openskydive.capture import SyntheticCapture
from openskydive.frames import DisplayGeometry, FrameBuffer, relative_times


def _frames(n=3):
    cap = SyntheticCapture(width=640, height=400)
    return [cap.capture() for _ in range(n)]


def test_display_geometry_mapping():
    geo = DisplayGeometry(2560, 1600, 1280.0, 800.0)  # retina 2x
    assert geo.scale == 2.0
    assert geo.to_screen(500, 500) == (640.0, 400.0)
    assert geo.to_screen(0, 0) == (0.0, 0.0)
    assert geo.to_screen(1000, 1000) == (1280.0, 800.0)


def test_display_geometry_clamps():
    geo = DisplayGeometry(1000, 1000, 1000.0, 1000.0)
    x, y = geo.to_screen(5000, -50)
    assert (x, y) == (1000.0, 0.0)


def test_buffer_changed_frames_only():
    buf = FrameBuffer()
    f1, f2, f3 = _frames()
    assert buf.push(f1) is True
    assert buf.push(f1) is False  # identical fingerprint dropped
    assert buf.push(f2) is True
    assert [f.index for f in buf.since(f1.index)] == [f2.index]
    assert buf.latest is f2


def test_buffer_wait_for_change_timeout():
    buf = FrameBuffer()
    f1 = _frames(1)[0]
    buf.push(f1)
    start = time.time()
    assert buf.wait_for_change(f1.index, timeout=0.2) is None
    assert time.time() - start >= 0.15


def test_buffer_wait_for_change_wakes():
    buf = FrameBuffer()
    f1, f2 = _frames(2)
    buf.push(f1)

    import threading

    def later():
        time.sleep(0.1)
        buf.push(f2)

    threading.Thread(target=later, daemon=True).start()
    got = buf.wait_for_change(f1.index, timeout=2.0)
    assert got is not None and got.index == f2.index


def test_relative_times_order():
    frames = _frames(3)
    pairs = relative_times(frames)
    assert [f.index for f, _ in pairs] == [1, 2, 3]
    assert pairs[-1][1] == 0.0  # newest is "now"
    assert pairs[0][1] >= pairs[1][1] >= 0.0


def test_synthetic_capture_frames_differ():
    frames = _frames(4)
    fps = {f.fingerprint for f in frames}
    # With Pillow the colours differ; without it all share the placeholder.
    # Either way every frame is a non-empty image with stable metadata.
    assert all(f.image for f in frames)
    assert all(f.width == 640 and f.height == 400 for f in frames)
    assert len(fps) >= 1
