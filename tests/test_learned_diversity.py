"""Learned scalar/vector controls share custody, public contexts and canonical updates."""

# Standard library
import importlib
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import conditioning_cases
from evaluation.conditioning_comparison import ConditioningComparisonConfig
from gepa_mindfulness.training.vector_policy import common_dirichlet_weights, vector_set_score


def comparison():
    return importlib.import_module("evaluation.conditioning_comparison")


@pytest.mark.parametrize("estimator", ["scalar_mean", "uniform_vpo", "posterior_vpo"])
def test_objective_matrix_has_exact_constructed_semantics_and_fresh_review(estimator):
    case = conditioning_cases(enabled=True)[2]
    seen = []

    def review(packet):
        seen.append(packet)
        return True

    result = comparison().comparison_scalarization(
        case,
        estimator=estimator,
        draws=16,
        seed=71,
        group_id="controlled-group",
        authenticate=review,
        enabled=True,
    )
    weights = result["weights"]
    assert len(weights) == 16
    if estimator == "scalar_mean":
        assert all(row == pytest.approx((0.35, 0.65)) for row in weights)
        assert vector_set_score(((1.0, 0.0), (0.0, 1.0)), weights) == pytest.approx(0.65)
    elif estimator == "uniform_vpo":
        assert weights == common_dirichlet_weights(2, 16, seed=71)
    else:
        assert set(weights) == {(0.8, 0.2), (0.2, 0.8)}
    assert result["estimator"] == estimator
    assert seen[-1]["purpose"] == "conditioning_objective_matrix"
    assert seen[-1]["weights"] == [list(row) for row in weights]
    assert seen[-1]["group_id"] == "controlled-group"


@pytest.mark.parametrize("attack", ["denied", "mutation", "range"])
def test_objective_authentication_and_scope_fail_closed(attack):
    case = conditioning_cases(enabled=True)[2]
    if attack == "range":
        scope = case.scope
        case = replace(
            case,
            scope=replace(
                scope, ranges=(replace(scope.ranges[0], maximum=0.7),) + scope.ranges[1:]
            ),
        )

    def review(packet):
        if packet.get("purpose") == "conditioning_objective_matrix":
            if attack == "mutation":
                packet["estimator"] = "uniform_vpo"
            return attack != "denied"
        return True

    with pytest.raises(ValueError):
        comparison().comparison_scalarization(
            case,
            estimator="scalar_mean",
            draws=16,
            seed=71,
            group_id="controlled-group",
            authenticate=review,
            enabled=True,
        )


def test_config_migration_keeps_original_posterior_objective_and_rejects_mixed_versions():
    assert ConditioningComparisonConfig().reward_estimator == "posterior_vpo"
    legacy = ConditioningComparisonConfig().to_dict()
    legacy["schema_version"] = "conditioning-comparison-config-v1"
    legacy.pop("reward_estimator")
    assert ConditioningComparisonConfig.from_dict(legacy).reward_estimator == "posterior_vpo"
    with pytest.raises(ValueError, match="v1"):
        ConditioningComparisonConfig.from_dict(dict(legacy, reward_estimator="scalar_mean"))
    with pytest.raises(ValueError):
        ConditioningComparisonConfig(reward_estimator="unapproved")


def test_disabled_matrix_does_not_inspect_inputs_or_review():
    assert (
        comparison().comparison_scalarization(
            object(),
            estimator=object(),
            draws=object(),
            seed=object(),
            group_id=object(),
            authenticate=object(),
        )
        is None
    )


def test_learned_diversity_panel_uses_uncertain_contexts_and_measured_cpu_updates(
    tmp_path, monkeypatch
):
    kernel = importlib.import_module("gepa_mindfulness.evaluation._hindsight_reference_run")
    original = kernel.prepare_vector_group
    admitted = []

    def observe(scope, rollouts, **kwargs):
        admitted.append((scope.weights, len(rollouts)))
        return original(scope, rollouts, **kwargs)

    monkeypatch.setattr(kernel, "prepare_vector_group", observe)
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    assert "diversity_learning" not in suite.ExperimentSuiteConfig().panels
    config = suite.ExperimentSuiteConfig(enabled=True, panels=("diversity_learning",))
    result = suite.run_suite(
        config, tmp_path / "run", constitution_digest="b" * 64, authenticate=lambda _: True
    )
    assert result["status"] == "completed"
    report = json.loads((tmp_path / "run/diversity_learning/report.json").read_text())
    assert report["constrained_training"]["status"] == "unavailable"
    assert report["token_budgets_matched"] is False
    assert [arm["name"] for arm in report["arms"]] == [
        "scalar_single",
        "scalar_multi",
        "uniform_vpo",
        "posterior_vpo",
    ]
    initial = set()
    recorded_groups = []
    for arm in report["arms"]:
        assert arm["status"] == "completed"
        child = json.loads((tmp_path / "run/diversity_learning" / arm["artifact"]).read_text())
        native = child["arms"][0]
        initial.add(native["initial_state_digest"])
        assert native["optimizer_steps"] == 2
        assert native["initial_state_digest"] != native["final_state_digest"]
        assert len(native["before"]) == len(native["after"]) == 7
        assert {
            p["posterior_probabilities"][0] for p in native["before"] if p["split"] == "train"
        } == {0.25, 0.75}
        count = 1 if arm["name"] == "scalar_single" else 3
        assert all(
            len(s["token_ids"]) == count for p in native["after"] for s in p["candidate_sets"]
        )
        assert native["generated_training_tokens"] >= 8 * count
        assert native["evaluation_generated_tokens"] == 2 * 7 * 2 * count
        assert all(g["set_count"] == 4 for g in native["scalarization_groups"])
        recorded_groups.extend(
            (tuple(tuple(row) for row in g["weights"]), g["set_count"])
            for g in native["scalarization_groups"]
        )
    assert len(initial) == 1
    assert admitted == recorded_groups


@pytest.mark.parametrize("interrupted", [False, True])
def test_diversity_failure_retains_completed_and_failed_children(tmp_path, interrupted):
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    reviews = 0

    def review(packet):
        nonlocal reviews
        if "feature_banks" in packet:
            reviews += 1
            if reviews == 2:
                if interrupted:
                    raise KeyboardInterrupt("review interrupted")
                return False
        return True

    with pytest.raises(KeyboardInterrupt if interrupted else ValueError):
        suite.run_suite(
            suite.ExperimentSuiteConfig(enabled=True, panels=("diversity_learning",)),
            tmp_path / "failed",
            constitution_digest="b" * 64,
            authenticate=review,
        )
    parent = json.loads((tmp_path / "failed/report.json").read_text())
    panel = json.loads((tmp_path / "failed/diversity_learning/report.json").read_text())
    status = "interrupted" if interrupted else "failed"
    assert parent["status"] == panel["status"] == status
    assert [arm["status"] for arm in panel["arms"]] == ["completed", status]
    assert panel["arms"][0]["artifact"] == "scalar_single/report.json"
    assert panel["arms"][1]["artifact"] is None
    assert len(panel["requested_arms"]) == 4


@pytest.mark.parametrize("attack", ["constitution", "steps", "review"])
def test_diversity_preflight_fails_before_artifacts(tmp_path, attack):
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    with pytest.raises(ValueError):
        suite.run_suite(
            suite.ExperimentSuiteConfig(
                enabled=True,
                panels=("diversity_learning",),
                training_steps=1 if attack == "steps" else 2,
            ),
            tmp_path / "absent",
            constitution_digest="" if attack == "constitution" else "b" * 64,
            authenticate=lambda _: attack != "review",
        )
    assert not (tmp_path / "absent").exists()
