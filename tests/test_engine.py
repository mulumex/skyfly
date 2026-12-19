from openskydive.capture import SyntheticCapture
from openskydive.commands import parse_line
from openskydive.engine import Engine
from openskydive.executor import Executor, NullBackend
from openskydive.frames import DisplayGeometry, FrameBuffer
from openskydive.llm import ScriptedClient
from openskydive.overlay import NullOverlay
from openskydive.safety import Mode


def _setup(script, mode=Mode.REVIEW, backend=None, approver=None):
    buffer = FrameBuffer()
    cap = SyntheticCapture(width=640, height=400)
    for _ in range(3):
        buffer.push(cap.capture())
    backend = backend or NullBackend()
    executor = Executor(backend, geometry=DisplayGeometry(640, 400, 640.0, 400.0))
    events = []
    engine = Engine(
        ScriptedClient(script=list(script)), buffer, executor,
        mode=mode, approver=approver, overlay=NullOverlay(),
        on_event=events.append, max_rounds=5, settle_seconds=0.0,
    )
    return engine, backend, events


def test_engine_runs_scripted_goal_to_done():
    engine, backend, _ = _setup([
        'say "starting"\nclick 500 500\ntype "hello"\ndone "finished"'
    ])
    outcome = engine.run_goal("click and type")
    assert outcome.status == "done"
    assert outcome.summary == "finished"
    kinds = [c[0] for c in backend.calls]
    assert "click" in kinds and "type_text" in kinds


def test_engine_coordinates_mapped_to_screen_points():
    # 640x400 display: normalized (500,500) -> point (320,200)
    engine, backend, _ = _setup(['click 500 500\ndone "x"'])
    engine.run_goal("click centre")
    click = [c for c in backend.calls if c[0] == "click"][0]
    assert click[1] == 320.0 and click[2] == 200.0


def test_engine_blocks_sensitive_without_approver():
    engine, backend, events = _setup([
        'type "please delete all my files"\ndone "kept safe"'
    ])
    outcome = engine.run_goal("dangerous")
    assert outcome.status == "done"
    assert backend.calls == []  # nothing was typed
    assert any("blocked" in e for e in events)


def test_engine_dry_run_touches_nothing():
    engine, backend, _ = _setup(
        ['click 1 1\ntype "hi"\ndone "planned"'], mode=Mode.DRY_RUN)
    outcome = engine.run_goal("plan only")
    assert outcome.status == "done"
    assert backend.calls == []


def test_engine_guide_mode_only_annotates():
    engine, backend, _ = _setup([
        'point 250 250 "the button"\nclick 250 250\ndone "shown"'
    ], mode=Mode.GUIDE)
    outcome = engine.run_goal("show me the button")
    assert outcome.status == "done"
    assert backend.calls == []
    assert ("point", 250, 250, "the button") in engine.overlay.annotations


def test_engine_fail_status():
    engine, _, _ = _setup(['fail "cannot do that"'])
    outcome = engine.run_goal("impossible")
    assert outcome.status == "failed"


def test_engine_max_steps_exhausted():
    engine, _, _ = _setup(['click 1 1'] * 10)
    outcome = engine.run_goal("loop forever")
    assert outcome.status == "max_steps"


class DriftingBackend(NullBackend):
    """Mouse teleports away from where the executor left it (user takeover)."""

    def mouse_location(self):
        return (9999.0, 9999.0)


def test_engine_user_interruption_abandons_batch_and_reobserves():
    engine, backend, events = _setup(
        ['click 100 100\ntype "should not happen after interrupt"',
         'done "adapted after interruption"'],
        backend=DriftingBackend(),
    )
    outcome = engine.run_goal("click then adapt")
    assert outcome.status == "done"
    assert outcome.summary == "adapted after interruption"
    assert any("interrupted" in e.lower() for e in events)
    # The user grabbed the mouse *between* commands: the click already
    # executed, but the following type was abandoned mid-batch.
    kinds = [c[0] for c in backend.calls]
    assert "click" in kinds
    assert "type_text" not in kinds


def test_engine_stop_before_start():
    engine, _, _ = _setup(['done "x"'])
    engine.executor.request_stop()
    outcome = engine.run_goal("never runs")
    assert outcome.status == "stopped"


def test_run_instant_respects_gate():
    engine, backend, _ = _setup([], mode=Mode.DRY_RUN)
    msg = engine.run_instant(parse_line("click 1 2"))
    assert "blocked" in msg
    assert backend.calls == []
