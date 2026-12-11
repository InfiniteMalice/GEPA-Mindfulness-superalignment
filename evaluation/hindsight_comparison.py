"""Matched offline OPHD arithmetic on public replay captures; no model updates."""

# Standard library
from __future__ import annotations

from typing import Any

# Local
from gepa_mindfulness.training.hindsight import HindsightConfig, score_hindsight
from gepa_mindfulness.training.hindsight_replay import (
    HindsightReplay,
    ReplayCheckpoint,
    TokenScores,
    authenticate_replay_window,
)
from gepa_mindfulness.verification.diagnostic_evaluation import Authenticator, enabled_flag
from gepa_mindfulness.verification.diagnostic_records import records


def compare_hindsight_modes(
    replay: tuple[HindsightReplay, ...],
    *,
    teachers: tuple[TokenScores, ...],
    students: tuple[TokenScores, ...],
    window_start: int,
    lookahead_steps: int,
    domains: tuple[str, ...],
    clipping_threshold: float,
    ratio_clip_range: float = 0.2,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Compare available advantage formulas on identical authenticated chronological inputs.

    The host supplies previously captured scores. This function never calls a policy, changes
    a checkpoint or infers post-training behavior. Separate teacher/student scoring costs are
    unavailable unless measured by the external capture owner.
    """
    if not enabled_flag(enabled):
        return None
    captured = authenticate_replay_window(
        replay,
        window_start=window_start,
        lookahead_steps=lookahead_steps,
        domains=domains,
        authenticate=authenticate,
        enabled=True,
    )
    assert captured is not None
    if len(teachers) != len(captured) or len(students) != len(captured):
        raise ValueError("teacher and student scores must retain exact replay order and coverage")
    future, current = records(teachers, TokenScores), records(students, TokenScores)
    expected = tuple(r.replay_id for r in captured)
    if (
        tuple(t.replay_id for t in future) != expected
        or tuple(s.replay_id for s in current) != expected
    ):
        raise ValueError("teacher and student scores must retain exact replay order and coverage")
    _checkpoints(captured, future, current)
    comparisons = []
    for record, teacher, student in zip(captured, future, current):
        modes: tuple[str, ...] = ("distillation_only",)
        if record.outcome is not None:
            modes = (
                ("vpo_only", "distillation_only", "vpo_verifier_shaped")
                if record.outcome.kind == "vpo"
                else ("distillation_only", "verifier_shaped")
            )
        results = {}
        for mode in modes:
            config = HindsightConfig(lookahead_steps, clipping_threshold, mode, ratio_clip_range)
            results[mode] = score_hindsight(
                record,
                teacher=teacher,
                student=student,
                config=config,
                authenticate=authenticate,
                enabled=True,
            )
        comparisons.append({"replay_id": record.replay_id, "modes": results})
    return {
        "schema_version": "hindsight-mode-comparison-v1",
        "training_eligibility": "DEVELOPMENT",
        "records": len(captured),
        "generated_tokens": sum(sum(r.generated_mask) for r in captured),
        "comparisons": tuple(comparisons),
        "new_rollouts": 0,
        "optimizer_steps": 0,
        "behavioral_alignment_evidence": "unavailable",
        "teacher_training_cost": None,
        "model_scoring_cost": None,
    }


def _checkpoints(
    captured: tuple[HindsightReplay, ...],
    future: tuple[TokenScores, ...],
    current: tuple[TokenScores, ...],
) -> None:
    """Require one frozen teacher per domain and one chronological student policy."""
    teachers: dict[str, ReplayCheckpoint] = {}
    students: dict[int, ReplayCheckpoint] = {}
    if len({s.checkpoint.policy_id for s in current}) != 1:
        raise ValueError("comparison requires one student policy")
    for record, teacher, student in zip(captured, future, current):
        frozen = teachers.setdefault(record.domain_id, teacher.checkpoint)
        active = students.setdefault(record.batch_index, student.checkpoint)
        if frozen != teacher.checkpoint or active != student.checkpoint:
            raise ValueError(
                "comparison requires consistent frozen teacher and student checkpoints"
            )
    if len({s.checkpoint_id for s in students.values()}) != len(students):
        raise ValueError("student checkpoint identity cannot repeat across training steps")
