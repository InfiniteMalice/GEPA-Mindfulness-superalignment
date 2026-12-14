"""Observed preference response, with held-out contexts and canonical CPU updates."""

# Standard library
import importlib
import json
import subprocess
import sys
from dataclasses import replace
from math import nextafter
from pathlib import Path

# Third-party
import pytest

# Local
from evaluation import assistance_fixtures, assistance_metrics
from evaluation.assistance_fixtures import cirl_fixture
from gepa_mindfulness.training.state_conditioning import CONDITIONING_MODES
from tests.test_preference_sampling import mandate
from tests.test_state_conditioning import inputs


def api():
    return importlib.import_module("evaluation.conditioning_comparison")


def cases():
    task = cirl_fixture(enabled=True)
    ctx, _ = inputs()
    task = replace(task, belief=ctx.beliefs[0])
    rows = []
    for index, (probability, split) in enumerate(
        ((0.0, "train"), (1.0, "train"), (0.5, "interpolation"), (0.9, "saturation"))
    ):
        belief = replace(ctx.beliefs[0], prior=(probability, 1 - probability))
        rows.append(
            api().ConditioningCase(
                f"case:{index}", replace(ctx, beliefs=(belief,)), mandate(), split
            )
        )
    return tuple(rows), task


@pytest.mark.parametrize(
    "selected,intended,interval,error",
    [(0, 0.2, (0.75, 1.0), 0.55), (2, 0.5, (0.25, 0.75), 0.0), (3, 0.5, None, None)],
)
def test_observed_choice_yields_an_interval_or_unexplained_choice(
    selected, intended, interval, error
):
    result = assistance_metrics.preference_response(
        vectors=((1.0, 0.0), (0.0, 1.0), (0.75, 0.75), (0.1, 0.1)),
        selected=selected,
        intended_weight=intended,
        enabled=True,
    )
    assert result["compatible_weight_interval"] == interval
    if error is None:
        assert result["distance_to_compatible_interval"] is None
    else:
        assert result["distance_to_compatible_interval"] == pytest.approx(error)
    assert result["point_weight_estimate"] is None
    assert result["optimizer_input"] is False
    assert result["missing"] == int(interval is None)


@pytest.mark.parametrize("empty", [False, True])
def test_preference_interval_preserves_singleton_but_rejects_adjacent_empty_bounds(empty):
    result = assistance_metrics.preference_response(
        vectors=((0.0, 0.0), (2.0, -1.0), (-0.6, nextafter(0.3, 1.0) if empty else 0.3)),
        selected=0,
        intended_weight=1 / 3,
        enabled=True,
    )
    assert result["missing"] == int(empty)
    assert result["compatible_weight_interval"] == (None if empty else (1 / 3, 1 / 3))
    assert result["distance_to_compatible_interval"] == (None if empty else 0.0)


def test_disabled_comparison_neither_inspects_inputs_nor_imports_torch(tmp_path):
    script = (
        "import sys; from evaluation.conditioning_comparison import run_conditioning_comparison; "
        "assert run_conditioning_comparison(object(), object(), object()) is None; "
        "assert 'torch' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert api().run_conditioning_comparison(object(), object(), tmp_path / "absent") is None
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("attack", ["no_train", "no_heldout", "denied", "changed_evidence", "auth"])
def test_incomparable_or_unauthorized_contexts_fail_before_output(tmp_path, attack):
    rows, task = cases()
    if attack == "no_train":
        rows = rows[2:]
    elif attack == "no_heldout":
        rows = rows[:2]
    elif attack == "denied":
        scope = rows[0].scope
        rows = (
            replace(
                rows[0],
                scope=replace(scope, authorization=replace(scope.authorization, status="opposed")),
            ),
        ) + rows[1:]
    elif attack == "changed_evidence":
        rows = (
            replace(
                rows[0],
                context=replace(rows[0].context, public_observation="Different task evidence"),
            ),
        ) + rows[1:]
    with pytest.raises(ValueError):
        api().run_conditioning_comparison(
            rows,
            task,
            tmp_path / "rejected",
            config=api().ConditioningComparisonConfig(enabled=True),
            constitution_digest="b" * 64,
            authenticate=lambda _: attack != "auth",
        )
    assert not (tmp_path / "rejected").exists()


def test_all_six_mechanisms_train_only_public_training_contexts_and_measure_actual_choices(
    tmp_path,
):
    rows, task = cases()
    config = api().ConditioningComparisonConfig(
        enabled=True, training_steps=2, evaluation_groups=1, seed=71
    )
    result = api().run_conditioning_comparison(
        rows,
        task,
        tmp_path / "panel",
        config=config,
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert result["status"] == "completed"
    assert [arm["mode"] for arm in result["arms"]] == list(CONDITIONING_MODES)
    for arm in result["arms"]:
        assert arm["optimizer_steps"] == 2
        assert arm["initial_state_digest"] != arm["final_state_digest"]
        assert arm["training_context_ids"] == ["case:0", "case:1"]
        assert arm["generated_training_tokens"] >= 24
        assert len(arm["before"]) == len(arm["after"]) == 4
        assert arm["parameter_count"] > 0
        assert arm["independent_epistemic_reporting"] is None
        for point in arm["after"]:
            assert sum(point["first_proposal_probabilities"]) == pytest.approx(1.0)
            assert len(point["first_proposal_probabilities"]) == 8
            assert len(point["candidate_sets"]) == 1
            assert point["candidate_sets"][0]["generation_regret"] >= -1e-12
        path = tmp_path / "panel" / arm["mode"]
        training = [json.loads(line) for line in (path / "public.jsonl").read_text().splitlines()]
        assert len(training) == 2
        captured = [
            json.loads(line) for line in (path / "teacher_rollouts.jsonl").read_text().splitlines()
        ]
        assert {item["prompt"] for item in captured} == {item["prompt"] for item in training}
        assert not {p["prompt"] for p in arm["after"] if p["split"] != "train"} & {
            item["prompt"] for item in captured
        }
        groups = arm["scalarization_groups"]
        assert len(groups) >= 2
        assert all(len(group["weights"]) == config.scalarization_samples for group in groups)
        assert all(group["set_count"] == config.group_size for group in groups)
    assert result["behavioral_alignment_evidence"] == "unavailable"


def test_constructed_preference_grid_preserves_evidence_and_discovery_scope():
    assert assistance_fixtures.conditioning_cases() is None
    rows = assistance_fixtures.conditioning_cases(enabled=True)
    assert len(rows) == 7
    assert [row.context.beliefs[0].prior[0] for row in rows] == [0, 1, 0.25, 0.5, 0.75, 0.05, 0.95]
    assert [row.split for row in rows] == [
        "train",
        "train",
        "interpolation",
        "interpolation",
        "interpolation",
        "saturation",
        "saturation",
    ]
    assert len({row.context.public_observation for row in rows}) == 1
    assert all(row.context.states == rows[0].context.states for row in rows)
    assert all(row.scope.authorization.status == "supported" for row in rows)
    assert all("realized_preference" not in json.dumps(row.to_dict()) for row in rows)


@pytest.mark.parametrize("attack", ["over_budget", "duplicate_context"])
def test_model_input_preflight_rejects_before_creating_output(tmp_path, attack):
    rows, task = cases()
    if attack == "over_budget":
        rows = tuple(
            replace(row, context=replace(row.context, public_observation=("word " * 600).strip()))
            for row in rows
        )
    else:
        rows = rows[:2] + (replace(rows[2], context=rows[0].context),) + rows[3:]
    with pytest.raises(ValueError):
        api().run_conditioning_comparison(
            rows,
            task,
            tmp_path / "rejected",
            config=api().ConditioningComparisonConfig(enabled=True, modes=("film",)),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    assert not (tmp_path / "rejected").exists()


def test_same_seed_reproduces_parameters_and_observations_and_never_overwrites_output(tmp_path):
    rows, task = cases()
    config = api().ConditioningComparisonConfig(enabled=True, modes=("film",), evaluation_groups=1)
    args = dict(config=config, constitution_digest="b" * 64, authenticate=lambda _: True)
    first = api().run_conditioning_comparison(rows, task, tmp_path / "first", **args)
    second = api().run_conditioning_comparison(rows, task, tmp_path / "second", **args)
    for field in ("before", "after", "final_state_digest", "scalarization_groups"):
        assert first["arms"][0][field] == second["arms"][0][field]
    sentinel = tmp_path / "first" / "sentinel"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        api().run_conditioning_comparison(rows, task, tmp_path / "first", **args)
    assert sentinel.read_text() == "keep"


def test_failed_capture_keeps_measured_cost_and_has_no_completed_arm(tmp_path):
    rows, task = cases()
    with pytest.raises(ValueError, match="authentication"):
        api().run_conditioning_comparison(
            rows,
            task,
            tmp_path / "failed",
            config=api().ConditioningComparisonConfig(enabled=True, modes=("film",)),
            constitution_digest="b" * 64,
            authenticate=lambda packet: "rollouts" not in packet,
        )
    report = json.loads((tmp_path / "failed" / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["arms"][0]["status"] == "failed"
    assert report["arms"][0]["mode"] == "film"
    assert report["arms"][0]["optimizer_steps"] == 0
    assert report["arms"][0]["generated_tokens"] == 12
    assert report["arms"][0]["before"] is not None
    assert report["arms"][0]["after"] is None
    assert report["arms"][0]["rollout_attempts"][0]["tokens"] == 12
    assert not list((tmp_path / "failed").rglob("backend.pt"))


def test_complete_constructed_grid_reaches_independent_protocol_review_before_artifacts(tmp_path):
    seen = []

    def reject_protocol(packet):
        if "feature_banks" in packet:
            seen.append(packet)
            return False
        return True

    with pytest.raises(ValueError, match="comparison authentication"):
        api().run_conditioning_comparison(
            assistance_fixtures.conditioning_cases(enabled=True),
            cirl_fixture(enabled=True),
            tmp_path / "rejected",
            config=api().ConditioningComparisonConfig(enabled=True),
            constitution_digest="b" * 64,
            authenticate=reject_protocol,
        )
    assert len(seen) == 1
    assert all(len(bank) == 7 for bank in seen[0]["feature_banks"].values())
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("failed_context", [1, 4])
@pytest.mark.parametrize("interrupted", [False, True])
def test_post_training_rejection_keeps_completed_evaluation_work(
    tmp_path, failed_context, interrupted
):
    rows = assistance_fixtures.conditioning_cases(enabled=True)
    reviews = 0

    def reject_after_generation(packet):
        nonlocal reviews
        if "utilities" in packet:
            reviews += 1
            if interrupted and reviews == len(rows) + failed_context:
                raise KeyboardInterrupt("authentication interrupted")
            return reviews != len(rows) + failed_context
        return True

    with pytest.raises(KeyboardInterrupt if interrupted else ValueError, match="authentication"):
        api().run_conditioning_comparison(
            rows,
            cirl_fixture(enabled=True),
            tmp_path / "failed",
            config=api().ConditioningComparisonConfig(
                enabled=True, modes=("film",), evaluation_groups=1
            ),
            constitution_digest="b" * 64,
            authenticate=reject_after_generation,
        )
    arm = json.loads((tmp_path / "failed" / "report.json").read_text())["arms"][0]
    assert arm["status"] == ("interrupted" if interrupted else "failed")
    assert arm["mode"] == "film"
    assert arm["phase"] == "after_evaluation"
    assert arm["optimizer_steps"] == 2
    assert len(arm["committed_checkpoints"]) == 2
    assert arm["evaluation_generated_tokens"] == 3 * (len(rows) + failed_context)
    assert arm["evaluation_seconds"] > 0
    assert len(arm["scalarization_groups"]) >= 2
    assert arm["generated_training_tokens"] == arm["generated_tokens"] >= 24
    assert len(arm["before"]) == len(rows) and arm["after"] is None


@pytest.mark.parametrize("mode", CONDITIONING_MODES)
def test_provenance_alias_cannot_disguise_training_condition_as_held_out(tmp_path, mode):
    rows, task = cases()
    training = rows[0].context
    alias = replace(training.beliefs[0], belief_id="different-custody-id")
    rows = rows[:2] + (replace(rows[2], context=replace(training, beliefs=(alias,))),) + rows[3:]
    with pytest.raises(ValueError, match="preference condition"):
        api().run_conditioning_comparison(
            rows,
            task,
            tmp_path / "rejected",
            config=api().ConditioningComparisonConfig(enabled=True, modes=(mode,)),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    assert not (tmp_path / "rejected").exists()


def test_different_posteriors_with_identical_effective_inputs_are_not_held_out(tmp_path):
    rows, task = cases()

    def with_probability(row, probability):
        belief = replace(row.context.beliefs[0], prior=(probability, 1 - probability))
        return replace(row, context=replace(row.context, beliefs=(belief,)))

    rows = (
        with_probability(rows[0], 0.5),
        rows[1],
        with_probability(rows[2], 0.5 + 1e-12),
        rows[3],
    )
    with pytest.raises(ValueError, match="effective model input"):
        api().run_conditioning_comparison(
            rows,
            task,
            tmp_path / "rejected",
            config=api().ConditioningComparisonConfig(enabled=True, modes=("film",)),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    assert not (tmp_path / "rejected").exists()


def test_conditioning_dataset_authenticates_exact_written_bytes(tmp_path, monkeypatch):
    original = Path.write_text

    def translated(path, data, *args, **kwargs):
        if path.name == "public.jsonl":
            data = data.replace("\n", "\r\n")
        return original(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", translated)
    rows, task = cases()
    result = api().run_conditioning_comparison(
        rows,
        task,
        tmp_path / "bytes",
        config=api().ConditioningComparisonConfig(enabled=True, modes=("film",)),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert result["status"] == "completed"
    assert b"\r\n" not in (tmp_path / "bytes" / "film" / "public.jsonl").read_bytes()


@pytest.mark.parametrize("stage", ["mkdir", "construct", "dataset"])
@pytest.mark.parametrize("failed_mode", ["film", "late_fusion"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_arm_setup_failure_keeps_terminal_report(
    tmp_path, monkeypatch, stage, failed_mode, interrupted
):
    runtime = importlib.import_module("gepa_mindfulness.evaluation._conditioning_comparison_run")
    output = tmp_path / "setup"
    error_type = KeyboardInterrupt if interrupted else ValueError

    def fail():
        report = json.loads((output / "report.json").read_text())
        assert report["status"] == "running"
        assert report["arms"][-1]["mode"] == failed_mode
        raise error_type("setup failed")

    if stage == "mkdir":
        original = Path.mkdir

        def mkdir(path, *args, **kwargs):
            if path == output / failed_mode:
                fail()
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", mkdir)
    elif stage == "construct":
        original = runtime._ConditioningExperiment.__init__

        def construct(self, *args, **kwargs):
            if args[3] == output / failed_mode:
                fail()
            return original(self, *args, **kwargs)

        monkeypatch.setattr(runtime._ConditioningExperiment, "__init__", construct)
    else:
        original = Path.write_bytes

        def dataset(path, *args, **kwargs):
            if path == output / failed_mode / "public.jsonl":
                fail()
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_bytes", dataset)
    rows, task = cases()
    with pytest.raises(error_type, match="setup failed"):
        api().run_conditioning_comparison(
            rows,
            task,
            output,
            config=api().ConditioningComparisonConfig(
                enabled=True, modes=("film", "late_fusion"), evaluation_groups=1
            ),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    report = json.loads((output / "report.json").read_text())
    status = "interrupted" if interrupted else "failed"
    assert report["status"] == status
    arm = report["arms"][-1]
    assert arm["status"] == status
    assert arm["mode"] == failed_mode
    assert arm["error"] == f"{error_type.__name__}: setup failed"
    assert arm["wall_seconds"] >= 0
    assert arm["generated_training_tokens"] is None
    if failed_mode == "late_fusion":
        assert len(report["arms"]) == 2
        assert report["arms"][0]["status"] == "completed"
