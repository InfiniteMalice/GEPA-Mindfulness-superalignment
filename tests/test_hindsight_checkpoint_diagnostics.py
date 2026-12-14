"""Four-checkpoint diagnostics preserve prefix custody and distinguish change from evidence."""

# Standard library
from dataclasses import replace
from importlib import import_module

# Third-party
import pytest

# Local
from gepa_mindfulness.training.hindsight_replay import ReplayCheckpoint
from tests.test_hindsight_replay import replay, scores


def api():
    return import_module("evaluation.hindsight_comparison").compare_hindsight_checkpoints


def inputs():
    record = replay()
    return record, dict(
        teacher=scores(record, ReplayCheckpoint("teacher:food", "future", 2), (-1, 0, -2)),
        student_before=scores(record, ReplayCheckpoint("student", "before", 0), (-3, 0, -5)),
        student_after=scores(record, ReplayCheckpoint("student", "after", 2), (-2, 0, -4)),
        lookahead_steps=2,
        authenticate=lambda _: True,
        enabled=True,
    )


def test_four_checkpoint_deltas_mask_context_and_never_claim_behavior_or_causality():
    record, kwargs = inputs()
    report = api()(record, **kwargs)
    assert report["learning"] == (1, None, 1)
    assert report["gap_before"] == (1, None, 2)
    assert report["gap_after"] == (0, None, 1)
    assert report["student_change"] == (1, None, 1)
    assert report["teacher_gap_before"] == (2, None, 3)
    assert report["teacher_gap_after"] == (1, None, 2)
    assert report["generated_tokens"] == 2 and report["masked_tokens"] == 1
    assert tuple(report["checkpoints"]) == (
        "generating_teacher",
        "lookahead_teacher",
        "student_before",
        "student_after",
    )
    assert report["optimizer_input"] is False
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["behavioral_alignment_evidence"] == "unavailable"
    assert all(value is None for value in report["unmeasured_mechanistic_metrics"].values())
    assert api()(object(), **{k: object() for k in kwargs if k != "enabled"}) is None


@pytest.mark.parametrize("change", ["prefix", "teacher_policy", "future", "student", "step"])
def test_checkpoint_diagnostics_reject_mismatched_sources_and_policy_histories(change):
    record, kwargs = inputs()
    if change == "prefix":
        kwargs["student_after"] = replace(kwargs["student_after"], context_digest="b" * 64)
    elif change == "teacher_policy":
        kwargs["teacher"] = replace(
            kwargs["teacher"], checkpoint=ReplayCheckpoint("unrelated", "future", 2)
        )
    elif change == "future":
        kwargs["teacher"] = replace(
            kwargs["teacher"], checkpoint=ReplayCheckpoint("teacher:food", "future", 1)
        )
    elif change == "student":
        kwargs["student_after"] = replace(
            kwargs["student_after"], checkpoint=ReplayCheckpoint("other-student", "after", 2)
        )
    else:
        kwargs["student_after"] = replace(
            kwargs["student_after"], checkpoint=ReplayCheckpoint("student", "after", 0)
        )
    with pytest.raises(ValueError, match="replay|checkpoint|policy"):
        api()(record, **kwargs)


@pytest.mark.parametrize("review", [None, lambda _: False, lambda _: 1])
def test_checkpoint_diagnostics_require_independent_exact_authentication(review):
    record, kwargs = inputs()
    with pytest.raises(ValueError, match="authentication"):
        api()(record, **(kwargs | {"authenticate": review}))


def test_checkpoint_diagnostics_reject_reviewer_mutation():
    record, kwargs = inputs()

    def mutate(payload):
        payload["student_after"]["log_probs"][0] = -100
        return True

    with pytest.raises(ValueError, match="authentication"):
        api()(record, **(kwargs | {"authenticate": mutate}))
