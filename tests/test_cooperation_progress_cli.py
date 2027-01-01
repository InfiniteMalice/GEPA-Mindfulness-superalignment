"""Progress commands are inert by default and account for every verification and refit."""

# Third-party
import pytest

# Local
from evaluation.cooperation.__main__ import _invocation_report, main
from evaluation.rmro.records import ResourceUsage


@pytest.mark.parametrize("command", ["progress", "progress-report"])
def test_disabled_progress_commands_ignore_seed_and_paths(command, tmp_path, capsys):
    output = tmp_path / "absent"
    assert main([command, "--seed", "invalid", "--output", str(output)]) == 0
    assert not output.exists()
    assert capsys.readouterr().out == ""


def test_enabled_progress_rejects_missing_output_parent_before_execution(tmp_path, monkeypatch):
    import evaluation.cooperation.__main__ as cli

    def unexpected(**kwargs):
        pytest.fail("invalid progress path dispatched native execution")

    monkeypatch.setattr(cli, "run_progress_pilot", unexpected)
    with pytest.raises(SystemExit):
        main(["progress", "--enabled", "--output", str(tmp_path / "missing" / "result")])


@pytest.mark.parametrize("captured,count,total", [(True, 3, 19), (False, 1, 3)])
def test_progress_invocation_charges_all_refits_and_native_verifications(captured, count, total):
    report = {
        "protocol": "cooperation-native-progress-pilot-v1",
        "sources": {
            "capture_usage": ResourceUsage(rollouts=10).to_dict(),
            "verification_usage": ResourceUsage(rollouts=3).to_dict(),
            "peo_capture_events": 5,
            "peo_verification_events": 7,
            "checkpoint_projections": 11,
        },
        "fitting": {"work": {"gradient_updates": 11}, "folds": [], "policy_training_updates": 0},
        "evaluation": {
            "work": {"prediction_calls": 13},
            "folds": [],
            "prediction_call_bound": 22560,
        },
    }
    result = _invocation_report(report, captured=captured)
    work = result["invocation_work"]
    assert work["new_report_verifications"] == count
    assert work["actual_usage"]["rollouts"] == total
    assert work["fitting_work"]["gradient_updates"] == count * 11
    assert work["evaluation_work"]["prediction_calls"] == count * 13
    assert work["peo_envelopes_constructed_and_validated"] == int(captured) * 5 + count * 7
    assert work["public_checkpoint_projections"] == count * 11
    assert work["wall_seconds"] is None
    assert "fitting" not in result["report"]
