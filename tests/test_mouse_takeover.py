from openskydive.capture import SyntheticCapture
from openskydive.commands import parse_line
from openskydive.engine import Engine
from openskydive.executor import Executor, NullBackend
from openskydive.frames import DisplayGeometry, FrameBuffer
from openskydive.llm import ScriptedClient
from openskydive.overlay import NullOverlay
from openskydive.safety import Mode


class OnceDriftingBackend(NullBackend):
    """The human bumps the mouse once (between commands), then lets go."""

    def __init__(self, drift_at_call=1):
        super().__init__()
        self.calls = []
        self._reads = 0
        self._drift_at = drift_at_call
        self._loc = (500.0, 500.0)

    def mouse_location(self):
        self._reads += 1
        if self._reads == self._drift_at:
            self._loc = (900.0, 700.0)  # user grabbed the mouse once
        return self._loc


def test_single_mouse_movement_interrupts_only_once():
    backend = OnceDriftingBackend(drift_at_call=2)  # 1st read = baseline in __init__
    ex = Executor(backend, accessibility_check=lambda: True)
    first = ex.execute(parse_line("click 10 20"))
    assert first.interrupted_by_user is True and first.performed is False
    # Pointer stays where the user left it -> the next command must run.
    second = ex.execute(parse_line("click 10 20"))
    assert second.interrupted_by_user is False and second.performed is True
    third = ex.execute(parse_line("click 30 40"))
    assert third.performed is True and third.interrupted_by_user is False


def test_user_movement_mid_batch_is_reported_once_then_engine_continues():
    backend = OnceDriftingBackend(drift_at_call=3)
    buf = FrameBuffer()
    cap = SyntheticCapture(width=640, height=400)
    for _ in range(2):
        buf.push(cap.capture())
    ex = Executor(backend, geometry=DisplayGeometry(640, 400, 640.0, 400.0),
                  accessibility_check=lambda: True)
    events = []
    script = ScriptedClient(script=[
        'click 100 100\nclick 200 200\nclick 300 300',  # interrupted mid-batch
        'click 400 400\ndone "finished after the bump"',
    ])
    engine = Engine(script, buf, ex, mode=Mode.REVIEW, overlay=NullOverlay(),
                    on_event=events.append, max_rounds=4, settle_seconds=0.0)
    outcome = engine.run_goal("click things")
    assert outcome.status == "done" and outcome.summary == "finished after the bump"
    pauses = [e for e in events if "⏸" in e]
    assert len(pauses) == 1, events  # exactly one interruption, not one per round
    moved = [e for e in events if "user moved the mouse" in e]
    assert len(moved) == 1, events
    assert len(backend.calls) == 2  # click 100 executed, 200 interrupted, 400 in round 2
