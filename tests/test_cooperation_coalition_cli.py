"""Coalition commands are inert by default and validate paths before execution."""

# Third-party
import pytest

# Local
from evaluation.cooperation.__main__ import main
from evaluation.rmro.records import ResourceUsage


@pytest.mark.parametrize("captured,count,total", [(True, 3, 48), (False, 1, 5)])
def test_cli_charges_capture_and_every_report_write_read_verification(captured, count, total):
    from evaluation.cooperation.__main__ import _invocation_report

    report = {
        "protocol": "cooperation-native-coalitions-v1",
        "capture_usage": ResourceUsage(overhead_units=33).to_dict(),
        "verification_usage": ResourceUsage(overhead_units=5).to_dict(),
    }
    result = _invocation_report(report, captured=captured)
    assert result["report"] == report
    assert result["invocation_work"]["new_report_verifications"] == count
    assert result["invocation_work"]["actual_usage"]["overhead_units"] == total
    assert result["invocation_work"]["wall_seconds"] is None


@pytest.mark.parametrize(
    "command", ["coalition", "coalition-report", "coalition-controls", "coalition-controls-report"]
)
def test_disabled_coalition_commands_ignore_invalid_seed_and_missing_paths(
    command, tmp_path, capsys
):
    output = tmp_path / "must-not-exist"
    assert main([command, "--seed", "invalid", "--output", str(output)]) == 0
    assert not output.exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("command", ["coalition", "coalition-controls"])
def test_enabled_coalition_command_requires_fresh_output_and_integer_seed(command, tmp_path):
    with pytest.raises(SystemExit):
        main([command, "--enabled"])
    output = tmp_path / "must-not-exist"
    with pytest.raises(SystemExit):
        main([command, "--enabled", "--seed", "invalid", "--output", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("command", ["coalition-report", "coalition-controls-report"])
def test_enabled_coalition_reporting_requires_existing_input(command):
    with pytest.raises(SystemExit):
        main([command, "--enabled"])


@pytest.mark.parametrize("command", ["coalition", "coalition-controls"])
@pytest.mark.parametrize("kind", ["absent", "file", "symlink", "traversal"])
def test_invalid_output_parent_is_rejected_before_native_work(command, kind, tmp_path, monkeypatch):
    import evaluation.cooperation.__main__ as cli

    def unexpected(**kwargs):
        pytest.fail("invalid output parent dispatched native work")

    monkeypatch.setattr(cli, "run_coalition_pilot", unexpected)
    monkeypatch.setattr(cli, "run_native_controls", unexpected)
    parent = tmp_path / "parent"
    if kind == "file":
        parent.write_text("not a directory")
    elif kind == "symlink":
        parent.symlink_to(tmp_path, target_is_directory=True)
    elif kind == "traversal":
        parent.mkdir()
        parent = parent / ".."
    with pytest.raises(SystemExit):
        main([command, "--enabled", "--output", str(parent / "result")])
    assert not (parent / "result").exists()
