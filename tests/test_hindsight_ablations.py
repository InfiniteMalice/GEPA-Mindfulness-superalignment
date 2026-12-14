"""Isolated signal controls retain authenticated replay and cannot update a policy."""

# Standard library
import copy
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import hindsight_comparison as comparison
from evaluation.assistance_fixtures import cirl_fixture
from evaluation.hindsight_reference import HindsightReferenceConfig, run_hindsight_reference
from gepa_mindfulness.training.hindsight import HindsightConfig, score_hindsight
from gepa_mindfulness.training.hindsight_replay import ReplayCheckpoint
from tests.test_conditioning_reference import bank
from tests.test_hindsight_replay import scores, vector_replay_group


def inputs():
    captured = tuple(replace(row, domain_id="finite-proposals") for row in vector_replay_group())
    reports = tuple(
        score_hindsight(
            row,
            teacher=scores(row, ReplayCheckpoint("teacher:food", "future", 1), (-1.5, 0, -4)),
            student=scores(row, ReplayCheckpoint("student", "student:0", 0), (-1.75, 0, -2.5)),
            config=HindsightConfig(1, 0.5, "vpo_verifier_shaped"),
            authenticate=lambda _: True,
            enabled=True,
        )
        for row in captured
    )
    return captured, reports


def run(captured, reports, **changes):
    return comparison.ablate_hindsight_diagnostics(
        captured,
        diagnostics=reports,
        lookahead_steps=1,
        seed=71,
        **(dict(authenticate=lambda _: True, enabled=True) | changes),
    )


def test_signal_controls_preserve_masks_ratios_and_verified_outcome_signs():
    captured, reports = inputs()
    original = copy.deepcopy(reports)
    result = run(captured, reports)
    assert result == run(captured, reports)
    assert result["optimizer_steps"] == result["new_rollouts"] == 0
    assert result["optimizer_input"] is False
    assert result["behavioral_alignment_evidence"] == "unavailable"
    for record, source, row in zip(captured, reports, result["comparisons"]):
        assert row["replay_digest"] == record.digest
        assert row["candidate_boundaries"] == [span.to_dict() for span in record.candidates]
        assert row["importance_ratios"] == source["importance_ratios"]
        assert row["baseline"]["advantages"] == source["advantages"]
        reversed_control = row["reversed_hindsight"]
        assert reversed_control["distillation"] == (-0.5, None, 1.0)
        expected = record.outcome.advantage
        assert reversed_control["advantages"] == (
            expected - abs(expected) * 0.5,
            None,
            expected + abs(expected),
        )
        shuffled = row["shuffled_tokens"]
        assert sorted(i for i in shuffled["source_token_indices"] if i is not None) == [0, 2]
        for index, source_index in enumerate(shuffled["source_token_indices"]):
            assert shuffled["distillation"][index] == (
                None if source_index is None else source["distillation"][source_index]
            )
        for name in ("baseline", "shuffled_tokens", "reversed_hindsight"):
            assert row[name]["advantages"][1] is None
            assert all(
                value * expected >= 0 for value in row[name]["advantages"] if value is not None
            )
    assert reports == original


@pytest.mark.parametrize(
    "attack",
    ["incomplete", "domain", "digest", "mask", "bound", "ratio", "advantage", "auth", "mutation"],
)
def test_ablation_controls_reject_unbound_or_changed_sources(attack):
    captured, reports = inputs()
    reports = copy.deepcopy(reports)

    def auth(_):
        if attack == "mutation":
            reports[0]["distillation"] = (0.0, None, 0.0)
        return attack != "auth"

    if attack == "incomplete":
        reports = reports[:1]
    elif attack == "domain":
        captured = tuple(replace(row, domain_id="production") for row in captured)
    elif attack == "digest":
        reports[0]["replay_digest"] = "c" * 64
    elif attack == "mask":
        reports[0]["distillation"] = (0.5, 0, -1)
    elif attack == "bound":
        reports[0]["distillation"] = (1.1, None, -1)
    elif attack == "ratio":
        reports[0]["importance_ratios"] = (0, None, 1)
    elif attack == "advantage":
        reports[0]["advantages"] = (100, None, 100)
    with pytest.raises(ValueError):
        run(captured, reports, authenticate=auth)


def test_disabled_ablations_do_not_inspect_untrusted_inputs():
    assert (
        comparison.ablate_hindsight_diagnostics(
            object(), diagnostics=object(), lookahead_steps=object(), seed=object()
        )
        is None
    )


def test_native_ablations_are_opt_in_and_do_not_change_canonical_updates(tmp_path):
    assert HindsightReferenceConfig().diagnostic_ablations is False
    with pytest.raises(ValueError):
        HindsightReferenceConfig(diagnostic_ablations=1)
    _, rows = bank()
    runs = []
    for enabled in (False, True):
        runs.append(
            run_hindsight_reference(
                rows[:1],
                cirl_fixture(enabled=True),
                tmp_path / str(enabled),
                config=HindsightReferenceConfig(enabled=True, diagnostic_ablations=enabled),
                constitution_digest="b" * 64,
                authenticate=lambda _: True,
            )
        )
    for left, right in zip(
        [runs[0]["teacher"], *runs[0]["students"]], [runs[1]["teacher"], *runs[1]["students"]]
    ):
        assert left["optimizer_steps"] == right["optimizer_steps"] == 2
        assert left["final_state_digest"] == right["final_state_digest"]
    assert all(arm["signal_ablations"] is None for arm in runs[0]["students"])
    assert runs[1]["students"][0]["signal_ablations"] is None
    shaped = runs[1]["students"][1]
    assert shaped["signal_ablations"]["optimizer_steps"] == 0
    assert len(shaped["signal_ablations"]["comparisons"]) == 8
    source = [row for batch in shaped["batches"] for row in batch["token_diagnostics"]]
    for row, control in zip(source, shaped["signal_ablations"]["comparisons"]):
        assert control["baseline"]["advantages"] == row["advantages"]
        assert control["importance_ratios"] == row["importance_ratios"]
    assert runs[1]["status"] == "completed"
    manifests = [
        json.loads((tmp_path / str(flag) / "manifest.json").read_text()) for flag in (False, True)
    ]
    for left, right in zip(manifests[0]["replay"], manifests[1]["replay"]):
        for field in ("response_token_ids", "old_log_probs"):
            assert left["trajectory"][field] == right["trajectory"][field]


def test_zero_and_constant_controls_retain_degeneracy_and_reject_numeric_overflow():
    zero = comparison._signal_control((0.5, None, -1.0), (0.0, None, 0.0), 0.0)
    assert zero["advantages"] == (0.0, None, 0.0)
    assert zero["changed_advantage_tokens"] == zero["mean_absolute_advantage_change"] == 0
    with pytest.raises(ValueError, match="finite"):
        comparison._signal_control((1.0,), (1e308,), 1e308)
    captured, _ = inputs()
    reports = tuple(
        score_hindsight(
            row,
            teacher=scores(row, ReplayCheckpoint("teacher:food", "future", 1), (-1.5, 0, -2)),
            student=scores(row, ReplayCheckpoint("student", "student:0", 0), (-2, 0, -2.5)),
            config=HindsightConfig(1, 0.5, "vpo_verifier_shaped"),
            authenticate=lambda _: True,
            enabled=True,
        )
        for row in captured
    )
    result = run(captured, reports)
    assert all(
        row["shuffled_tokens"]["changed_signal_tokens"] == 0 for row in result["comparisons"]
    )


def test_rejected_native_ablations_preserve_completed_updates_and_evaluation(tmp_path):
    _, rows = bank()
    with pytest.raises(ValueError, match="ablation source authentication"):
        run_hindsight_reference(
            rows[:1],
            cirl_fixture(enabled=True),
            tmp_path / "rejected",
            config=HindsightReferenceConfig(enabled=True, diagnostic_ablations=True),
            constitution_digest="b" * 64,
            authenticate=lambda packet: packet.get("purpose") != "synthetic_hindsight_ablations",
        )
    report = json.loads((tmp_path / "rejected/report.json").read_text())
    assert report["status"] == "failed"
    student = report["students"][1]
    assert student["phase"] == "signal_ablations"
    assert student["optimizer_steps"] == 2
    assert len(student["committed_checkpoints"]) == 2
    assert student["signal_ablations"] is None
    assert student["after"] and student["checkpoint_diagnostics"]


def test_reference_config_migrates_exact_v1_with_diagnostics_disabled():
    current = HindsightReferenceConfig(enabled=True).to_dict()
    legacy = dict(current, schema_version="native-hindsight-reference-config-v1")
    legacy.pop("diagnostic_ablations")
    restored = HindsightReferenceConfig.from_dict(legacy)
    assert restored.enabled and not restored.diagnostic_ablations
    assert restored.to_dict()["schema_version"] == "native-hindsight-reference-config-v2"
    assert HindsightReferenceConfig.from_dict(restored.to_dict()) == restored
    for invalid in (
        dict(legacy, diagnostic_ablations=True),
        dict(legacy, authorization=True),
        {key: value for key, value in legacy.items() if key != "seed"},
        dict(current, schema_version="unknown"),
    ):
        with pytest.raises(ValueError):
            HindsightReferenceConfig.from_dict(invalid)
