import os

from openskydive.cli import build_parser, main


def test_demo_runs_offline_and_saves_transcript(tmp_path, capsys):
    rc = main(["demo", "--transcript-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "outcome: done" in out
    assert "blocked" in out  # the dangerous demo line was gated
    files = os.listdir(tmp_path)
    assert len(files) == 1 and files[0].endswith(".md")
    body = open(tmp_path / files[0], encoding="utf-8").read()
    assert "offline demo" in body


def test_parser_defaults_to_dry_run(capsys):
    args = build_parser().parse_args(["run", "scroll", "down"])
    assert args.live is False and args.mode is None
    assert args.func.__name__ == "cmd_run"


def test_run_without_goal_is_usage_error(capsys):
    rc = main(["run"])
    assert rc == 2


def test_no_subcommand_prints_help(capsys):
    rc = main([])
    assert rc == 2
    assert "openskydive" in capsys.readouterr().out.lower()
