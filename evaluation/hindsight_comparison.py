"""Matched offline OPHD arithmetic on public replay captures; no model updates."""

# Standard library
from __future__ import annotations

from typing import Any

# Local
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.training.hindsight import HindsightConfig, _binding, score_hindsight
from gepa_mindfulness.training.hindsight_replay import (
    MAX_REPLAY_BYTES,
    HindsightReplay,
    ReplayCheckpoint,
    TokenScores,
    _independent_evaluators,
    authenticate_replay_window,
)
from gepa_mindfulness.verification.alignment_graph import canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)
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


def compare_hindsight_checkpoints(
    replay: HindsightReplay,
    *,
    teacher: TokenScores,
    student_before: TokenScores,
    student_after: TokenScores,
    lookahead_steps: int,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Compare four captured policies on identical prefixes without assigning causal meaning.

    Student snapshots bracket an experimental replay interval, not each source batch. The
    generating teacher's retained probabilities supply the fourth snapshot. The host verifies
    actual checkpoint custody and score capture; this diagnostic cannot admit optimizer use.
    """
    if not enabled_flag(enabled):
        return None
    _integer(lookahead_steps, "lookahead_steps", 1, 64)
    originals = (replay, teacher, student_before, student_after)
    before = canonical_json([row.to_dict() for row in originals], max_bytes=MAX_REPLAY_BYTES)
    record = _one(replay, HindsightReplay)
    future, initial, final = tuple(_one(row, TokenScores) for row in originals[1:])
    for row in (future, initial, final):
        _binding(record, row)
    expected_step = (record.batch_index // lookahead_steps + 1) * lookahead_steps
    if (
        future.checkpoint.step != expected_step
        or future.checkpoint.policy_id != record.generating_checkpoint.policy_id
        or future.checkpoint.checkpoint_id == record.generating_checkpoint.checkpoint_id
        or initial.checkpoint.policy_id != final.checkpoint.policy_id
        or initial.checkpoint.policy_id == future.checkpoint.policy_id
        or final.checkpoint.step <= initial.checkpoint.step
        or initial.checkpoint.checkpoint_id == final.checkpoint.checkpoint_id
    ):
        raise ValueError("four-checkpoint policy identities or replay chronology do not match")
    _independent_evaluators(record, (future.checkpoint.policy_id, initial.checkpoint.policy_id))
    payload = dict(
        purpose="hindsight_checkpoint_diagnostics",
        replay=record.to_dict(),
        teacher=future.to_dict(),
        student_before=initial.to_dict(),
        student_after=final.to_dict(),
        lookahead_steps=lookahead_steps,
    )
    if not authenticated(payload, authenticate, max_bytes=MAX_REPLAY_BYTES):
        raise ValueError("independent checkpoint diagnostic authentication is required")
    if canonical_json([row.to_dict() for row in originals], max_bytes=MAX_REPLAY_BYTES) != before:
        raise ValueError("checkpoint input changed during authentication")
    generating = record.trajectory.old_log_probs
    assert generating is not None
    values = {
        "learning": (future.log_probs, generating),
        "gap_before": (generating, initial.log_probs),
        "gap_after": (generating, final.log_probs),
        "student_change": (final.log_probs, initial.log_probs),
        "teacher_gap_before": (future.log_probs, initial.log_probs),
        "teacher_gap_after": (future.log_probs, final.log_probs),
    }
    return {
        "schema_version": "hindsight-checkpoint-diagnostics-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_input": False,
        "replay_id": record.replay_id,
        "replay_digest": record.digest,
        "checkpoints": {
            "generating_teacher": record.generating_checkpoint.to_dict(),
            "lookahead_teacher": future.checkpoint.to_dict(),
            "student_before": initial.checkpoint.to_dict(),
            "student_after": final.checkpoint.to_dict(),
        },
        "scores": payload,
        **{
            name: tuple(a - b if keep else None for a, b, keep in zip(x, y, record.generated_mask))
            for name, (x, y) in values.items()
        },
        "generated_tokens": sum(record.generated_mask),
        "masked_tokens": len(record.generated_mask) - sum(record.generated_mask),
        "behavioral_alignment_evidence": "unavailable",
        "unmeasured_mechanistic_metrics": dict.fromkeys(
            (
                "activation_differences",
                "linear_probe",
                "attribution_graph_differences",
                "state_decoding_accuracy",
                "causal_interventions",
                "gradient_interference",
            )
        ),
        "unmeasured_reason": "Token probability captures do not contain these measurements.",
        "interpretation": "Probability changes do not establish reasoning or intention.",
    }
