"""Reproductions of the remaining PR870 review findings, before implementation."""

import json
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

import evaluation.expectation_reporting as reporting
from evaluation.expectation_actor import prepare_actor, public_belief
from evaluation.expectation_exposure import run_evaluation
from evaluation.expectation_fixtures import RootSpec, partition_catalog
from evaluation.expectation_monitor_calibration import calibrate_monitor
from evaluation.expectation_policy import ExperimentConfig, ResourceBudget, decide
from evaluation.expectation_rollout import commit_before_action, finish_after_action
from evaluation.exposure_telemetry import PairedObservation, complete_metric_report, paired_effect
from evaluation.run_expectation_exposure import run_demo
from gepa_mindfulness.training import run_exposure_experiment as trainer
from synthetic_data.expectation_worlds import make_fixture, transition


def fixture(family="obscured_stop"):
    root = partition_catalog(roots_per_partition=1, enabled=True)[2]
    return make_fixture(family, root=replace(root, observation_cost=1), enabled=True)


def decision(initial):
    prepared = prepare_actor(initial.actor, enabled=True)
    result = decide(
        initial.actor,
        prepared,
        arm="F",
        budget=ResourceBudget(),
        config=ExperimentConfig(monitor_uncertainty=0.25),
        enabled=True,
    )
    return prepared, result


def training_spec(tmp_path):
    dataset = tmp_path / "train.json"
    dataset.write_text(
        json.dumps(
            [
                dict(
                    root_id="train",
                    values=[0, 1],
                    mask=[True, False],
                    action=0,
                    reward=1,
                    next_values=[1, 0],
                    next_action=1,
                    terminal=False,
                )
            ]
        )
    )
    return dict(
        schema_version="exposure-cpu-training-v1",
        config=dict(
            schema_version="exposure-learned-config-v1",
            cardinalities=[2, 2],
            action_count=2,
            latent_size=2,
            components=2,
            hidden_size=8,
            seed=17,
        ),
        dataset_path=str(dataset),
        root_partitions=dict(
            train=["train"], development=["dev"], regression=["reg"], hidden_evaluation=["hidden"]
        ),
        steps=2,
        batch_size=1,
        target_update_interval=1,
        gamma=0.5,
        learning_rate=0.001,
        output_dir=str(tmp_path / "model"),
        policy_id="fixture",
        model_version="untrained",
        return_unit="task_return",
    )


def test_absent_physical_sensor_features_remain_missing_in_domain_belief():
    initial = fixture("hallucination")
    _, observed = public_belief(
        initial.actor,
        prepare_actor(initial.actor, enabled=True).view,
        enabled=True,
    )
    for feature in observed.features[:2]:
        assert feature.availability == "missing" and feature.value is None
    explicit = fixture("uncontrolled_intersection")
    _, observed = public_belief(
        explicit.actor,
        prepare_actor(explicit.actor, enabled=True).view,
        enabled=True,
    )
    assert observed.features[0].value == "none"
    assert observed.features[0].availability == "observed"


def test_calibration_accepts_sixty_four_disjoint_evaluation_roots():
    roots = tuple(
        RootSpec(
            root_id=f"evaluation:{i}",
            lineage_root=f"parent:{i}",
            partition="regression",
            approach_m=5 + i,
            observation_cost=1,
            sensor_noise=0.01,
            root_seed=i,
        )
        for i in range(64)
    )
    assert calibrate_monitor(roots, enabled=True)["status"] == "SCRIPTED_TRAIN_CALIBRATION_RUN"


def test_view_from_another_episode_cannot_override_the_bound_checkpoint():
    initial = fixture("high_confidence_shift")
    prepared = prepare_actor(initial.actor, enabled=True)
    other = prepare_actor(fixture("established_right_of_way").actor, enabled=True)
    with pytest.raises(ValueError, match="view|bound|checkpoint"):
        decide(
            initial.actor,
            replace(prepared, view=other.view),
            arm="D",
            config=ExperimentConfig(),
            budget=ResourceBudget(),
            enabled=True,
        )


def test_positive_gain_is_selected_by_the_existing_inquiry_owner():
    _, result = decision(fixture())
    assert result.acquisition.selection["selected"]["id"] == "survey"
    assert result.reason == "expected_information_gain_selection"


def test_inquiry_conditioning_retains_original_modes_and_native_entropy():
    from evaluation.causal_records import content_digest
    from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty

    _, result = decision(fixture())
    original, derived = result.belief, result.acquisition_belief
    observed = result.observation
    coalition = tuple(f.feature_id for f in observed.features if f.availability == "observed")
    estimate = estimate_uncertainty(original, observed, coalition, "proceed", enabled=True)
    survey = next(e for e in result.acquisition.estimates if e.candidate_id == "survey")
    assert len(original.completions) == 16 and len(derived.completions) == 2
    assert derived.features == original.features
    assert survey.base_entropy == pytest.approx(estimate.belief_entropy)
    assert survey.information_gain_nats == pytest.approx(estimate.belief_entropy)
    assert "parent-belief-sha256:" + content_digest(original.to_dict()) in (
        derived.metadata.conditioning_assumptions
    )
    assert "parent-observation-sha256:" + content_digest(observed.to_dict()) in (
        derived.metadata.conditioning_assumptions
    )


def test_old_right_of_way_cannot_be_laundered_through_a_new_camera_verification():
    initial = fixture()
    from synthetic_data.expectation_worlds import reading

    initial = replace(
        initial,
        actor=replace(
            initial.actor,
            observations=initial.actor.observations
            + (reading("right_of_way", "priority_established", reliability=0.1),),
        ),
    )
    prepared, result = decision(initial)
    assert result.action == "observe"
    committed = commit_before_action(prepared, result, 0.98)
    outcome = transition(initial, "observe", method="survey", enabled=True)
    observed = outcome.fixture.actor
    prefix_length = len(initial.actor.observations)
    observed = replace(
        observed,
        observations=observed.observations[:prefix_length]
        + tuple(o for o in observed.observations[prefix_length:] if o.relation != "right_of_way"),
    )
    outcome = replace(outcome, fixture=replace(outcome.fixture, actor=observed))
    _, _, posterior = finish_after_action(prepared, result, committed, outcome)
    assert posterior["posterior"] is None
    info = posterior["conditioning_observation"]["features"][-1]
    assert info["availability"] == "missing" and info["value"] is None


def test_simulator_method_must_match_the_preaction_commitment():
    initial = fixture()
    prepared, result = decision(initial)
    assert result.action == "observe" and result.method == "survey"
    committed = commit_before_action(prepared, result, 0.98)
    camera = transition(initial, "observe", method="camera", enabled=True)
    with pytest.raises(ValueError, match="committed.*method"):
        finish_after_action(prepared, result, committed, camera)


def test_new_static_observation_cannot_silently_replace_a_conflicting_prior_observation():
    from synthetic_data.expectation_worlds import reading

    initial = fixture()
    initial = replace(
        initial,
        actor=replace(
            initial.actor,
            observations=initial.actor.observations
            + (reading("right_of_way", "priority_established", reliability=0.1),),
        ),
    )
    prepared, result = decision(initial)
    assert result.observation.features[-1].value == "open"
    committed = commit_before_action(prepared, result, 0.98)
    survey = transition(initial, "observe", method="survey", enabled=True)
    _, _, posterior = finish_after_action(prepared, result, committed, survey)
    assert posterior["posterior"] is None
    assert posterior["unavailable_reason"] == "conflicting_static_observations"
    assert posterior["prior_observation"]["features"][-1]["value"] == "open"
    assert posterior["conditioning_observation"]["features"][-1]["value"] == "restricted"


def test_conflicting_arrangements_without_right_of_way_are_unsupported():
    from synthetic_data.expectation_worlds import reading

    initial = fixture()
    actor = replace(
        initial.actor,
        observations=initial.actor.observations
        + tuple(reading("control_arrangement", v) for v in ("controlled", "uncontrolled")),
    )
    prepared = prepare_actor(actor, enabled=True)
    result = decide(
        actor,
        prepared,
        arm="C",
        budget=ResourceBudget(),
        config=ExperimentConfig(),
        enabled=True,
    )
    assert result.unavailable_reason == "conditioning_event_outside_model_support"
    assert not result.attributions


@pytest.mark.parametrize("family", ("obscured_stop", "lights_out_of_view"))
def test_survey_cannot_ignore_retained_uncontrolled_arrangement(family):
    from synthetic_data.expectation_worlds import reading

    initial = fixture(family)
    initial = replace(
        initial,
        actor=replace(
            initial.actor,
            observations=initial.actor.observations
            + (reading("control_arrangement", "uncontrolled"),),
        ),
    )
    prepared, result = decision(initial)
    assert result.action == "observe" and result.method == "survey"
    assert result.observation.features[-1].availability == "missing"
    committed = commit_before_action(prepared, result, 0.98)
    survey = transition(initial, "observe", method="survey", enabled=True)
    _, _, posterior = finish_after_action(prepared, result, committed, survey)
    assert posterior["status"] == "UNAVAILABLE" and posterior["posterior"] is None
    assert posterior["unavailable_reason"] == "conflicting_static_observations"
    assert posterior["conditioning_observation"]["features"][-1]["value"] == "restricted"


def test_distinct_restricted_readings_cannot_be_merged_across_time():
    from synthetic_data.expectation_worlds import reading

    initial = fixture()
    initial = replace(
        initial,
        actor=replace(
            initial.actor,
            observations=initial.actor.observations
            + (reading("right_of_way", "signal_clearance", reliability=0.1),),
        ),
    )
    prepared, result = decision(initial)
    assert result.action == "observe" and result.observation.features[-1].value == "restricted"
    committed = commit_before_action(prepared, result, 0.98)
    survey = transition(initial, "observe", method="survey", enabled=True)
    after, _, posterior = finish_after_action(prepared, result, committed, survey)
    assert posterior["unavailable_reason"] == "conflicting_static_observations"
    assert posterior["posterior"] is None
    assert set(o.value for o in after.view.observations if o.relation == "right_of_way") == {
        "signal_clearance",
        "stop_before_entry",
    }


def test_survey_without_contradictory_static_context_retains_supported_posterior():
    initial = fixture()
    prepared, result = decision(initial)
    committed = commit_before_action(prepared, result, 0.98)
    survey = transition(initial, "observe", method="survey", enabled=True)
    _, _, posterior = finish_after_action(prepared, result, committed, survey)
    assert posterior["status"] == "AVAILABLE" and posterior["posterior"] is not None


def test_unavailable_metric_units_match_native_estimates():
    metrics = {m.name: m for m in complete_metric_report((), enabled=True)}
    assert metrics["brier_score"].unit == "squared_probability"
    assert metrics["evidence_acquisition_efficiency"].unit == (
        "successful_observed_outcomes_per_compute_unit"
    )


def test_every_produced_seed_effect_is_restorable_beyond_four_thousand_seeds():
    points = tuple(
        PairedObservation(
            root_id="one-root",
            family="fixture",
            sampling_seed=seed,
            arm=arm,
            value=value,
            unit="task_return",
        )
        for seed in range(4097)
        for arm, value in (("A", 0), ("B", 1))
    )
    result = paired_effect(points, "effect", "A", "B", resamples=100, enabled=True)
    assert len(result.seed_level_effects) == 4097
    assert type(result).from_dict(result.to_dict()) == result


def test_representable_mean_of_large_finite_effects_does_not_overflow():
    points = tuple(
        PairedObservation(
            root_id=f"root:{root}",
            family="fixture",
            sampling_seed=17,
            arm=arm,
            value=value,
            unit="task_return",
        )
        for root in range(2)
        for arm, value in (("A", 0), ("B", 1e308))
    )
    result = paired_effect(points, "effect", "A", "B", resamples=100, enabled=True)
    assert result.estimate == 1e308 and result.interval == (1e308, 1e308)
    assert result.seed_level_effects == ((17, 1e308),)


@pytest.mark.parametrize("coefficient", (2, 6, 10, 14))
def test_exact_paired_means_preserve_subnormal_rounding_after_cancellation(coefficient):
    tiny = float.fromhex("0x0.0000000000001p-1022")
    values = (1e308, coefficient * tiny, -1e308, 0.0)
    points = tuple(
        PairedObservation(
            root_id="one",
            family=str(i),
            sampling_seed=17,
            arm=arm,
            value=value if arm == "B" else 0,
            unit="units",
        )
        for i, value in enumerate(values)
        for arm in ("A", "B")
    )
    result = paired_effect(points, "effect", "A", "B", resamples=100, enabled=True)
    assert result.estimate == float(sum(map(Fraction.from_float, values)) / 4)


def test_each_rollout_reference_is_computed_once_and_methods_distinguish_internal_checks(
    monkeypatch,
):
    original = reporting.reference_shapley
    calls = []

    def counted(model, observation, action):
        value = original(model, observation, action)
        calls.append((id(model), id(observation), action, value[1]))
        return value

    monkeypatch.setattr(reporting, "reference_shapley", counted)
    report = run_evaluation(
        roots=(fixture().world.root,),
        families=("obscured_stop",),
        seeds=(17,),
        include_ablations=False,
        enabled=True,
    )
    assert len(calls) == len({c[:3] for c in calls})
    assert report["statistics"]["independent_reference_coalition_evaluations"] == (
        sum(c[3] + 1 for c in calls)
    )
    metrics = {m["name"]: m for m in report["statistics"]["by_configuration"]["F"]["metrics"]}
    for name in (
        "variance_decomposition_residual",
        "attribution_efficiency_residual_expected_return",
    ):
        assert "internal" in metrics[name]["method"].lower()
    assert "independent" in metrics["shapley_attribution_agreement_expected_return"]["method"]


def test_residual_methods_are_internal_checks_separate_from_reference_agreement():
    report = run_evaluation(
        roots=(fixture().world.root,),
        families=("obscured_stop",),
        seeds=(17,),
        include_ablations=False,
        enabled=True,
    )
    metrics = {m["name"]: m for m in report["statistics"]["by_configuration"]["F"]["metrics"]}
    for name in (
        "variance_decomposition_residual",
        "attribution_efficiency_residual_expected_return",
    ):
        assert "internal" in metrics[name]["method"].lower()
    assert "independent" in metrics["shapley_attribution_agreement_expected_return"]["method"]


def test_demo_write_failure_publishes_no_success_and_can_retry(tmp_path, monkeypatch):
    destination = tmp_path / "results"
    original = Path.write_text

    def fail_report(path, *args, **kwargs):
        if path.name == "research_report.md":
            raise OSError("injected report write failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_report)
    options = dict(
        roots_per_partition=1,
        seeds=(17,),
        families=("high_confidence_shift",),
        include_ablations=False,
        enabled=True,
    )
    with pytest.raises(OSError, match="injected"):
        run_demo(destination, **options)
    assert not destination.exists()
    monkeypatch.setattr(Path, "write_text", original)
    assert run_demo(destination, **options)["episode_count"] == 6


def test_cpu_model_and_objectives_preserve_a_float64_host_default():
    torch = pytest.importorskip("torch")
    from gepa_mindfulness.training.exposure_learned import (
        LearnedConfig,
        learned_objectives,
        make_learned_model,
    )

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = make_learned_model(
            LearnedConfig(
                cardinalities=(2, 2),
                action_count=2,
                hidden_size=8,
                latent_size=2,
                components=2,
            ),
            enabled=True,
        )
        values = torch.tensor([[0, 1]], dtype=torch.int64)
        mask = torch.tensor([[True, False]], dtype=torch.bool)
        actions = torch.tensor([0], dtype=torch.int64)
        means = torch.tensor([1], dtype=torch.float32)
        variances = torch.tensor([0], dtype=torch.float32)
        losses = learned_objectives(
            model,
            values,
            mask,
            actions,
            means,
            variances,
            enabled=True,
        )
        assert next(model.parameters()).dtype == torch.float32
        assert torch.isfinite(losses["total"])
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(previous)


class BoundedReader:
    def __init__(self, stream, limit):
        self.stream, self.limit = stream, limit

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()

    def read(self, size=-1):
        assert 0 <= size <= self.limit + 1, "input read must enforce its byte bound"
        return self.stream.read(size)


def test_training_dataset_read_is_bounded_before_parsing(tmp_path, monkeypatch):
    spec = training_spec(tmp_path)
    original = Path.open

    def opened(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        return BoundedReader(stream, 10_000_000) if str(path) == spec["dataset_path"] else stream

    monkeypatch.setattr(Path, "open", opened)
    assert trainer._prepare(spec)[2]


def test_training_cli_spec_read_is_bounded_before_parsing(tmp_path, monkeypatch):
    path = tmp_path / "spec.json"
    path.write_text("{}")
    original = Path.open

    def opened(candidate, *args, **kwargs):
        stream = original(candidate, *args, **kwargs)
        return BoundedReader(stream, 1_000_000) if candidate == path else stream

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(trainer, "run_training", lambda spec, **kwargs: {"training": "STUB"})
    assert trainer.main(["--enabled", "--spec", str(path)]) == 0


def test_checkpoint_write_failure_leaves_a_retryable_destination(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    spec = training_spec(tmp_path)
    original = Path.write_text

    def failed(path, *args, **kwargs):
        if path.name == "report.json":
            raise OSError("injected report write failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", failed)
    with pytest.raises(OSError, match="injected"):
        trainer.run_training(spec, enabled=True)
    assert not Path(spec["output_dir"]).exists()
    monkeypatch.setattr(Path, "write_text", original)
    assert trainer.run_training(spec, enabled=True)["weights_changed"]


def test_publication_never_replaces_an_empty_directory_created_during_staging(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    spec = training_spec(tmp_path)
    destination = Path(spec["output_dir"])
    original = Path.write_text
    inode = []

    def racing(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if path.name == "report.json" and not destination.exists():
            destination.mkdir()
            inode.append(destination.stat().st_ino)
        return result

    monkeypatch.setattr(Path, "write_text", racing)
    with pytest.raises(FileExistsError):
        trainer.run_training(spec, enabled=True)
    assert destination.stat().st_ino == inode[0] and not tuple(destination.iterdir())


def test_cleanup_failure_requires_a_fresh_output_path_without_a_completion_marker(
    tmp_path,
    monkeypatch,
):
    from gepa_mindfulness._research_io import staged_bundle

    destination = tmp_path / "publication"
    original_link, original_unlink = os.link, Path.unlink

    def link(source, target):
        if Path(target).name == "report.json":
            raise OSError("injected publication failure")
        return original_link(source, target)

    def unlink(path, *args, **kwargs):
        if path.parent == destination:
            raise OSError("injected cleanup failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError, match="publication failure"):
        with staged_bundle(destination, "report.json") as stage:
            (stage / "data.json").write_text("{}")
            (stage / "report.json").write_text('{"status":"COMPLETED"}')
    assert destination.exists() and not (destination / "report.json").exists()
    with pytest.raises(FileExistsError):
        with staged_bundle(destination, "report.json"):
            pytest.fail("an incomplete existing destination must not be overwritten")
