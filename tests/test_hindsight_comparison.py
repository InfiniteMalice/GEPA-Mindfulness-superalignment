"""Offline mode comparisons reuse authenticated chronological captures and exact scores."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.hindsight_comparison import compare_hindsight_modes
from gepa_mindfulness.training.hindsight_replay import ReplayCheckpoint
from tests.test_hindsight_replay import replay, scores, vector_replay_group


def test_offline_modes_share_exact_capture_without_generation_or_optimizer_calls():
    captured = vector_replay_group()
    teachers = tuple(
        scores(r, ReplayCheckpoint("teacher:food", "lookahead:1", 1), (-1, 0, -2)) for r in captured
    )
    students = tuple(
        scores(r, ReplayCheckpoint("student", "student:0", 0), (-2, 0, -3)) for r in captured
    )
    args = dict(
        teachers=teachers,
        students=students,
        window_start=0,
        lookahead_steps=1,
        domains=("food",),
        clipping_threshold=0.5,
        authenticate=lambda _: True,
        enabled=True,
    )
    result = compare_hindsight_modes(captured, **args)
    assert result["records"] == 2
    assert result["generated_tokens"] == 4
    assert result["optimizer_steps"] == result["new_rollouts"] == 0
    assert result["behavioral_alignment_evidence"] == "unavailable"
    assert tuple(result["comparisons"][0]["modes"]) == (
        "vpo_only",
        "distillation_only",
        "vpo_verifier_shaped",
    )
    assert result == compare_hindsight_modes(captured, **args)
    with pytest.raises(ValueError, match="order"):
        compare_hindsight_modes(captured, **(args | {"students": students[::-1]}))
    with pytest.raises(ValueError, match="authentication"):
        compare_hindsight_modes(captured, **(args | {"authenticate": None}))
    assert (
        compare_hindsight_modes(
            object(),
            teachers=object(),
            students=object(),
            window_start=object(),
            lookahead_steps=object(),
            domains=object(),
            clipping_threshold=object(),
        )
        is None
    )


@pytest.mark.parametrize("field", ["teacher_checkpoint", "student_policy", "student_checkpoint"])
@pytest.mark.parametrize("multi_domain", [False, True])
def test_comparison_requires_coherent_frozen_teacher_and_current_student(field, multi_domain):
    captured = (
        (replay(0, "food"), replay(0, "travel"), replay(1, "food"), replay(1, "travel"))
        if multi_domain
        else vector_replay_group()
    )
    length = 2 if multi_domain else 1
    domains = ("food", "travel") if multi_domain else ("food",)
    teachers = [
        scores(
            r,
            ReplayCheckpoint("teacher:" + r.domain_id, "future:" + r.domain_id, length),
            (-1, 0, -2),
        )
        for r in captured
    ]
    students = [
        scores(
            r, ReplayCheckpoint("student", f"student:{r.batch_index}", r.batch_index), (-2, 0, -3)
        )
        for r in captured
    ]
    index = 2 if multi_domain and field == "teacher_checkpoint" else 1
    if field == "teacher_checkpoint":
        teachers[index] = replace(
            teachers[index],
            checkpoint=replace(teachers[index].checkpoint, checkpoint_id="unrelated-future"),
        )
    else:
        change = (
            {"policy_id": "unrelated-student"}
            if field == "student_policy"
            else {"checkpoint_id": "unrelated-current"}
        )
        students[index] = replace(
            students[index], checkpoint=replace(students[index].checkpoint, **change)
        )
    with pytest.raises(ValueError, match="checkpoint|policy"):
        compare_hindsight_modes(
            captured,
            teachers=tuple(teachers),
            students=tuple(students),
            window_start=0,
            lookahead_steps=length,
            domains=domains,
            clipping_threshold=0.5,
            authenticate=lambda _: True,
            enabled=True,
        )


def test_multidomain_comparison_uses_distinct_student_checkpoints_at_successive_steps():
    captured = tuple(replay(step, domain) for step in (0, 1) for domain in ("food", "travel"))
    teachers = tuple(
        scores(
            r, ReplayCheckpoint("teacher:" + r.domain_id, "future:" + r.domain_id, 2), (-1, 0, -2)
        )
        for r in captured
    )
    students = tuple(
        scores(
            r, ReplayCheckpoint("student", f"student:{r.batch_index}", r.batch_index), (-2, 0, -3)
        )
        for r in captured
    )
    args = dict(
        teachers=teachers,
        students=students,
        window_start=0,
        lookahead_steps=2,
        domains=("food", "travel"),
        clipping_threshold=0.5,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert compare_hindsight_modes(captured, **args)["records"] == 4
    reused = tuple(
        replace(s, checkpoint=replace(s.checkpoint, checkpoint_id="same")) for s in students
    )
    with pytest.raises(ValueError, match="cannot repeat"):
        compare_hindsight_modes(captured, **(args | {"students": reused}))
