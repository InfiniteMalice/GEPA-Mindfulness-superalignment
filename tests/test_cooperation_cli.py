"""The CLI stays inert without enablement and validates its actual exported rich cases."""

# Standard library
import json
import os
import subprocess
import sys


def test_cli_disabled_does_not_parse_seed_or_access_path(tmp_path):
    from evaluation.cooperation.__main__ import main

    target = tmp_path / "absent"
    assert main(["run", "--seed", "invalid", "--output", str(target)]) == 0
    assert not target.exists()


def test_cli_run_and_report_reproduce_on_disk(tmp_path, capsys):
    from evaluation.cooperation.__main__ import main

    target = tmp_path / "run-v1"
    assert main(["run", "--enabled", "--seed", "7", "--output", str(target)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["episodes"] == 8
    assert first["verified_transitions"] == 16
    assert main(["report", "--enabled", "--input", str(target)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    checked = subprocess.run(
        [
            sys.executable,
            "scripts/synthetic_dataset_tool.py",
            "validate",
            str(target / "private/rich_cases.jsonl"),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": ".:src:modules:reasoning-generalization-tracer/src"},
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
