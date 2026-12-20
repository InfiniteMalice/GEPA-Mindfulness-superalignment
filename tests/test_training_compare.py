"""Regression tests for measured legacy training-run comparisons."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from gepa_mindfulness.training.cli import cli


@pytest.mark.parametrize(
    "records",
    [
        "",
        '{"step": 1}\n',
        '{"reward": NaN}\n',
        '{"reward": Infinity}\n',
        '{"reward": -Infinity}\n',
        '{"reward": 1e999}\n',
        '{"reward": true}\n',
        '{"reward": null}\n',
        '{"reward": "bad"}\n',
        pytest.param('{"reward": ' + "1" * 5000 + "}\n", id="oversized-integer"),
        "[]\n",
        '{"reward": 0.5}\n{"reward":',
        '{"reward": 1e308}\n{"reward": 1e308}\n',
    ],
)
def test_compare_rejects_invalid_measurements_without_overwriting_report(
    tmp_path: Path, records: str
) -> None:
    """Missing or corrupt measurements cannot silently produce a winner or replace a report."""
    ppo = tmp_path / "ppo"
    grpo = tmp_path / "grpo"
    ppo.mkdir()
    grpo.mkdir()
    (ppo / "metrics.jsonl").write_text(records, encoding="utf-8")
    (grpo / "metrics.jsonl").write_text('{"reward": -1.0}\n', encoding="utf-8")
    report = tmp_path / "comparison.json"
    report.write_text("previous valid report", encoding="utf-8")

    result = CliRunner().invoke(
        cli, ["compare", "--ppo-run", str(ppo), "--grpo-run", str(grpo), "--output", str(report)]
    )

    assert result.exit_code != 0
    assert "Error:" in result.output
    assert str(ppo / "metrics.jsonl") in result.output
    if records and "1e308" not in records:
        expected_line = 2 if records.startswith('{"reward": 0.5}') else 1
        assert f"line {expected_line}" in result.output
    assert "Winner:" not in result.output
    assert report.read_text(encoding="utf-8") == "previous valid report"


def test_compare_preserves_measured_zero_and_negative_rewards(tmp_path: Path) -> None:
    """Real zero/negative measurements retain their sample count, mean and comparison."""
    ppo = tmp_path / "ppo"
    grpo = tmp_path / "grpo"
    ppo.mkdir()
    grpo.mkdir()
    (ppo / "metrics.jsonl").write_text('{"reward": 0}\n{"reward": -1}\n')
    (grpo / "metrics.jsonl").write_text('{"reward": 0.5}\n{"reward": 1}\n')

    result = CliRunner().invoke(cli, ["compare", "--ppo-run", str(ppo), "--grpo-run", str(grpo)])

    assert result.exit_code == 0, result.output
    assert "PPO\t-0.500\t2" in result.output
    assert "GRPO\t0.750\t2" in result.output
    assert "Winner: GRPO" in result.output
