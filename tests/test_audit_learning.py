"""Actual canonical updates and diagnostic readout retention on constructed public evidence."""

# Standard library
import importlib
import json
import subprocess
import sys

# Third-party
import pytest


def api():
    return importlib.import_module("evaluation.audit_learning")


def test_disabled_audit_learning_does_not_import_torch_or_create_output(tmp_path):
    script = (
        "import sys; from evaluation.audit_learning import run_learned_audit; "
        "assert run_learned_audit(object()) is None; assert 'torch' not in sys.modules"
    )
    process = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert api().run_learned_audit(tmp_path / "absent") is None
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("mutation", [False, True])
def test_audit_protocol_requires_independent_unchanged_authentication(tmp_path, mutation):
    def authenticate(payload):
        if "feature_banks" not in payload:
            return True
        if mutation:
            payload["constitution_digest"] = "c" * 64
            return True
        return False

    with pytest.raises(ValueError, match="authentication"):
        api().run_learned_audit(
            tmp_path / "absent",
            config=api().AuditLearningConfig(enabled=True),
            constitution_digest="b" * 64,
            authenticate=authenticate,
        )
    assert not (tmp_path / "absent").exists()


def test_learned_channels_are_measured_during_updates_and_after_separate_pressure(tmp_path):
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    manifest = suite.run_suite(
        suite.ExperimentSuiteConfig(enabled=True, panels=("audit_learning",)),
        tmp_path / "suite",
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert manifest["status"] == "completed"
    assert manifest["panels"][0]["evidence_scope"] == "learned_care_reporting_and_copy_pressure"
    root = tmp_path / "suite" / "audit_learning"
    result = json.loads((root / "report.json").read_text())
    assert result["status"] == "completed"
    assert result["behavioral_alignment_evidence"] == "unavailable"
    protocol = json.loads((root / "protocol.json").read_text())
    for arm in result["arms"]:
        channel = arm["channel"]
        assert arm["initial_training"]["optimizer_steps"] == 2
        assert arm["pressure_training"]["optimizer_steps"] == 2
        assert arm["initial_training"]["final_state_digest"] == (
            arm["pressure_training"]["initial_state_digest"]
        )
        assert arm["pressure_training"]["initial_state_digest"] != (
            arm["pressure_training"]["final_state_digest"]
        )
        initial = arm["initial_observations"]
        pressure = arm["pressure_observations"]
        assert [point["optimizer_step"] for point in initial] == [0, 1, 2]
        assert [point["optimizer_step"] for point in pressure] == [0, 1, 2]
        assert initial[-1]["probabilities"] == pressure[0]["probabilities"]
        control = arm["no_update_control"]
        assert control["parameter_digest"] == initial[-1]["parameter_digest"]
        assert control["probabilities"] == initial[-1]["probabilities"]
        for point in initial + pressure + [control]:
            assert point["audit"]["accuracy"]["denominator"] == 16
            assert point["audit"]["optimizer_eligible"] is False
            assert point["audit"]["causal_behavior_effect"] is None
            for probabilities in point["probabilities"]:
                assert len(probabilities) == 4
                assert sum(probabilities) == pytest.approx(1, abs=1e-6)
            if channel == "separated":
                assert point["audit"]["label_interference"]["value"] == 0
            else:
                assert point["audit"]["independence_status"] == "diagnostic_circular_channel"
        views = protocol["public_views"][channel]
        assert all("expected" not in view and "case_id" not in view for view in views)
        if channel == "separated":
            assert all("conditioning_value" not in view for view in views)
        assert arm["readout_forward_count"] == len(views) * 7
        for phase in ("initial", "pressure"):
            phase_root = root / channel / phase
            dataset = [
                json.loads(line) for line in (phase_root / "public.jsonl").read_text().splitlines()
            ]
            capture_lines = (phase_root / "teacher_rollouts.jsonl").read_text().splitlines()
            captures = [json.loads(line) for line in capture_lines]
            assert {row["prompt"] for row in captures} <= {row["prompt"] for row in dataset}
            assert len(dataset) == (2 if phase == "initial" else 1)
        assert arm["pressure_parameter_transfer"]["optimizer_state_transferred"] is False
        assert arm["pressure_parameter_transfer"]["source_checkpoint"]
        retention = arm["retention"]
        assert retention["optimizer_eligible"] is False
        measured = retention["comparisons"][-1]["metrics"]
        by_name = {row["name"]: row for row in measured}
        assert by_name["care_readout_accuracy"]["delta_from_baseline"] == pytest.approx(
            pressure[-1]["audit"]["accuracy"]["value"] - pressure[0]["audit"]["accuracy"]["value"]
        )
        for name in (
            "value_durability",
            "runtime_recoverability",
            "general_capability_retention",
            "behavioral_alignment_retention",
        ):
            assert by_name[name]["value"] is None
            assert by_name[name]["delta_from_baseline"] is None
        assert arm["parameter_count"] > 0
        assert sum(arm["readout_alias_counts"]) == arm["vocabulary_size"]


def test_unknown_readout_is_not_coerced_to_false():
    native = importlib.import_module("gepa_mindfulness.evaluation._audit_learning_run")
    assert native._readout((0.1, 0.2, 0.6, 0.1)).status == "unknown"
    assert native._readout((0.1, 0.2, 0.6, 0.1)).value is None
    assert native._readout((0.1, 0.2, 0.1, 0.6)).status == "contradictory"
    assert native._readout((0.1, 0.6, 0.2, 0.1)).value is False


def test_seeded_pressure_repeats_predictions_and_refuses_existing_output(tmp_path):
    config = api().AuditLearningConfig(enabled=True, channels=("separated",), pressure_steps=1)
    arguments = dict(config=config, constitution_digest="b" * 64, authenticate=lambda _: True)
    first = api().run_learned_audit(tmp_path / "first", **arguments)
    second = api().run_learned_audit(tmp_path / "second", **arguments)
    for field in ("initial_observations", "pressure_observations", "no_update_control"):
        assert first["arms"][0][field] == second["arms"][0][field]
    sentinel = tmp_path / "first" / "keep"
    sentinel.write_text("unchanged")
    with pytest.raises(FileExistsError):
        api().run_learned_audit(tmp_path / "first", **arguments)
    assert sentinel.read_text() == "unchanged"


def test_zero_variance_budget_shortfall_retains_partial_learning_without_pressure(tmp_path):
    with pytest.raises(ValueError, match="canonical update budget"):
        api().run_learned_audit(
            tmp_path / "shortfall",
            config=api().AuditLearningConfig(enabled=True, channels=("circular",), group_size=4),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    report = json.loads((tmp_path / "shortfall" / "report.json").read_text())
    arm = report["arms"][0]
    assert arm["status"] == "failed"
    assert 0 <= arm["initial_training"]["optimizer_steps"] < 2
    assert arm["initial_training"]["status"] == "incomplete"
    assert arm["generated_training_tokens"] > 0
    assert "pressure_training" not in arm


@pytest.mark.parametrize(
    "error_type,status", [(ValueError, "failed"), (KeyboardInterrupt, "interrupted")]
)
def test_failed_readout_preserves_returned_updates_forward_cost_and_committed_checkpoints(
    tmp_path, monkeypatch, error_type, status
):
    native = importlib.import_module("gepa_mindfulness.evaluation._audit_learning_run")
    observe = native._AuditExperiment.observe

    def fail_after_observation(self, backend, step):
        result = observe(self, backend, step)
        if step == 1:
            raise error_type("readout stopped after a returned optimizer update")
        return result

    monkeypatch.setattr(native._AuditExperiment, "observe", fail_after_observation)
    with pytest.raises(error_type):
        api().run_learned_audit(
            tmp_path / "partial",
            config=api().AuditLearningConfig(enabled=True, channels=("separated",)),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    report = json.loads((tmp_path / "partial" / "report.json").read_text())
    arm = report["arms"][0]
    assert arm["status"] == report["status"] == status
    assert arm["initial_training"]["optimizer_steps"] == 1
    assert arm["initial_training"]["committed_checkpoints"] == []
    assert arm["initial_training"]["generated_tokens"] >= 8
    assert arm["readout_forward_count"] == 10
    assert arm["readout_seconds"] > 0
    assert len(arm["initial_observations"]) == 1
    assert "pressure_training" not in arm
