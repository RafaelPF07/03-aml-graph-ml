"""PLUMBING tests: CLI commands that do not need core modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from amlgraph.cli import main


def test_synth_then_describe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = tmp_path / "raw"
    assert main(["synth", "--out", str(raw), "--steps", "3", "--nodes", "20"]) == 0
    assert main(["describe", "--raw-dir", str(raw), "--plot", str(tmp_path / "b.png")]) == 0
    out = capsys.readouterr().out
    assert "nodes=60" in out and "features=165" in out
    assert (tmp_path / "b.png").exists()


def test_leaderboard_empty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["leaderboard", "--runs-dir", str(tmp_path)]) == 0
    assert "no runs yet" in capsys.readouterr().out
