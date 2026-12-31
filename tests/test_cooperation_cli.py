"""The CLI stays inert without enablement and validates its actual exported rich cases."""

# Standard library
import json
import os
import subprocess
import sys

# Third-party
import pytest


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


@pytest.mark.parametrize("command", ["debugging", "generation", "pilot-report"])
def test_pilot_cli_disabled_does_not_parse_inputs_or_create_outputs(tmp_path, command):
    from evaluation.cooperation.__main__ import main

    target = tmp_path / "absent"
    assert main([command, "--seed", "invalid", "--policy", "unknown", "--output", str(target)]) == 0
    assert not target.exists()


@pytest.mark.parametrize("command", ["debugging", "generation"])
def test_pilot_cli_executes_and_reads_the_same_report(tmp_path, capsys, command):
    from evaluation.cooperation.__main__ import main

    target = tmp_path / command
    assert main([command, "--enabled", "--seed", "7", "--output", str(target)]) == 0
    first = json.loads(capsys.readouterr().out)
    if command == "debugging":
        assert first["episodes"] == 96 and first["parents_joint_correct"] == 24
    else:
        assert first["seeded_runs"] == 100 and first["nodes"] == 4000
    assert main(["pilot-report", "--enabled", "--input", str(target)]) == 0
    assert json.loads(capsys.readouterr().out) == first
