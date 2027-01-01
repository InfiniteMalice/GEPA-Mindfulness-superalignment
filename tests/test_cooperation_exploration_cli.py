"""Exploration CLI is opt-in and charges capture and both independent validations."""

# Standard library
import importlib
import json

# Third-party
import pytest

# Local
from evaluation.cooperation.__main__ import main


@pytest.mark.parametrize("command", ["exploration", "exploration-report"])
def test_disabled_commands_do_no_work_or_path_validation(command, tmp_path, capsys):
    target = tmp_path / "absent"
    assert main([command, "--seed", "invalid", "--output", str(target)]) == 0
    assert not target.exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kind", ["existing", "missing_parent"])
def test_invalid_output_rejected_before_native_work(tmp_path, monkeypatch, kind, capsys):
    study = importlib.import_module("evaluation.cooperation.exploration_study")

    def unexpected(*args, **kwargs):
        pytest.fail("invalid output dispatched exploration work")

    monkeypatch.setattr(study, "_capture", unexpected)
    target = tmp_path if kind == "existing" else tmp_path / "missing" / "fresh"
    with pytest.raises(SystemExit):
        main(["exploration", "--enabled", "--output", str(target)])
    message = "fresh output directory" if kind == "existing" else "existing real parent"
    assert message in capsys.readouterr().err


def test_real_cli_capture_write_read_and_explicit_reread_count_every_pass(
    tmp_path, monkeypatch, capsys
):
    study = importlib.import_module("evaluation.cooperation.exploration_study")
    original = study._capture_episode
    executions = []

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        executions.append(result["work"]["native_simulation_calls"])
        return result

    monkeypatch.setattr(study, "_capture_episode", counted)
    output = tmp_path / "bundle"
    assert main(["exploration", "--enabled", "--output", str(output)]) == 0
    run = json.loads(capsys.readouterr().out)
    assert len(executions) == 216 * 3
    work = run["invocation_work"]
    assert work["new_captures"] == 1
    assert work["new_report_verifications"] == 2
    assert work["audited_study_passes"] == 3
    assert work["native_simulation_calls"] == sum(executions)
    assert work["native_simulation_cap"] == 41472
    assert work["calibration_fits"] == 3
    assert work["bank_generations"] == 6
    files = [file for file in output.rglob("*") if file.is_file()]
    size = sum(file.stat().st_size for file in files)
    assert work["artifact_files_written"] == len(files) == 222
    assert work["artifact_bytes_written"] == size
    assert work["artifact_files_read"] == 2 * len(files)
    assert work["artifact_bytes_read"] == 2 * size
    assert "worlds" not in json.dumps(run)
    executions.clear()
    assert main(["exploration-report", "--enabled", "--input", str(output)]) == 0
    reread = json.loads(capsys.readouterr().out)
    assert reread["report"] == run["report"]
    work = reread["invocation_work"]
    assert work["new_captures"] == 0
    assert work["new_report_verifications"] == work["audited_study_passes"] == 1
    assert len(executions) == 216
    assert work["native_simulation_calls"] == sum(executions)
    assert work["native_simulation_cap"] == 13824
    assert work["artifact_files_written"] == work["artifact_bytes_written"] == 0
    assert work["artifact_files_read"] == 444
    assert work["artifact_bytes_read"] == 2 * size
