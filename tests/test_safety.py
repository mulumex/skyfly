from openskydive.commands import parse_line
from openskydive.safety import Mode, Risk, classify, gate


def test_plain_typing_is_safe():
    v = classify(parse_line('type "hello world"'))
    assert v.risk is Risk.SAFE


def test_sensitive_typing():
    for text in ["send this email now", "enter your password here",
                 "please delete the old file", "click purchase to continue",
                 "overwrite the config"]:
        v = classify(parse_line(f'type "{text}"'))
        assert v.risk is Risk.SENSITIVE, text


def test_dangerous_typing():
    v = classify(parse_line('type "rm -rf /"'))
    assert v.risk is Risk.DANGEROUS


def test_enter_is_sensitive():
    assert classify(parse_line("key enter")).risk is Risk.SENSITIVE
    assert classify(parse_line("key cmd+enter")).risk is Risk.SENSITIVE
    assert classify(parse_line("key cmd+t")).risk is Risk.SAFE


def test_quit_is_dangerous():
    assert classify(parse_line("key cmd+q")).risk is Risk.DANGEROUS


def test_payment_url_sensitive():
    v = classify(parse_line("open_url https://bank.example.com/pay"))
    assert v.risk is Risk.SENSITIVE


def test_gate_dry_run_blocks_acting_allows_terminal():
    click = parse_line("click 1 2")
    assert gate(click, Mode.DRY_RUN).allowed is False
    assert gate(parse_line('done "x"'), Mode.DRY_RUN).allowed is True


def test_gate_guide_mode_never_acts():
    assert gate(parse_line("click 1 2"), Mode.GUIDE).allowed is False
    assert gate(parse_line('type "hi"'), Mode.GUIDE).allowed is False
    assert gate(parse_line('point 1 2 "here"'), Mode.GUIDE).allowed is True
    assert gate(parse_line('say "look here"'), Mode.GUIDE).allowed is True


def test_gate_review_safe_runs():
    assert gate(parse_line("click 1 2"), Mode.REVIEW).allowed is True


def test_gate_review_sensitive_needs_approval():
    cmd = parse_line('type "send this now"')
    d = gate(cmd, Mode.REVIEW)  # no approver -> fail closed
    assert d.allowed is False and d.needs_approval is True
    d2 = gate(cmd, Mode.REVIEW, approver=lambda c, v: True)
    assert d2.allowed is True
    d3 = gate(cmd, Mode.REVIEW, approver=lambda c, v: False)
    assert d3.allowed is False


def test_gate_auto_allows():
    assert gate(parse_line('type "send this now"'), Mode.AUTO).allowed is True
