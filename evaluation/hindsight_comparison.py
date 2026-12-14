"""Matched offline OPHD arithmetic on public replay captures; no model updates."""

# Standard library
from __future__ import annotations

import json
import random
from math import fsum, isfinite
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
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import records
from gepa_mindfulness.verification.epistemic_state import _number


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


def _signal_control(
    signal: tuple[float | None, ...],
    baseline: tuple[float | None, ...],
    advantage: float,
) -> dict[str, Any]:
    shaped = tuple(
        None if value is None else advantage + abs(advantage) * value for value in signal
    )
    if any(value is not None and not isfinite(value) for value in shaped):
        raise ValueError("ablation advantages must be finite; rescale the verified outcome")
    differences = tuple(
        abs(value - original)
        for value, original in zip(shaped, baseline)
        if value is not None and original is not None
    )
    peak = max(differences)
    mean = peak * (fsum(value / peak for value in differences) / len(differences)) if peak else 0.0
    return {
        "distillation": signal,
        "advantages": shaped,
        "changed_advantage_tokens": sum(value != 0 for value in differences),
        "mean_absolute_advantage_change": mean,
    }


def ablate_hindsight_diagnostics(
    replay: tuple[HindsightReplay, ...],
    *,
    diagnostics: tuple[dict[str, Any], ...],
    lookahead_steps: int,
    seed: int,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Permute or reverse captured synthetic D signals after training, without policy access.

    The host authenticates native diagnostic custody; these arithmetic controls are not a new
    score capture or optimizer admission. Reversal changes hindsight direction, never the
    verified outcome sign. No checkpoint path, policy callback or optimizer is accepted.
    """
    if not enabled_flag(enabled):
        return None
    _integer(seed, "seed", 0, 2**31 - 1)
    originals = {"replay": [row.to_dict() for row in replay], "diagnostics": diagnostics}
    before = canonical_json(originals, max_bytes=MAX_REPLAY_BYTES)
    snapshot = json.loads(before)
    captured = authenticate_replay_window(
        replay,
        window_start=0,
        lookahead_steps=lookahead_steps,
        domains=("finite-proposals",),
        authenticate=authenticate,
        enabled=True,
    )
    assert captured is not None
    reports = snapshot["diagnostics"]
    if type(reports) is not list or len(reports) != len(captured):
        raise ValueError("ablation diagnostics require complete chronological replay coverage")
    comparisons = []
    rng = random.Random(seed)
    for record, report in zip(captured, reports):
        if (
            type(report) is not dict
            or report.get("schema_version") != "hindsight-score-v1"
            or report.get("mode") != "vpo_verifier_shaped"
            or report.get("replay_id") != record.replay_id
            or report.get("replay_digest") != record.digest
            or record.outcome is None
            or record.outcome.kind != "vpo"
        ):
            raise ValueError("ablation diagnostics must bind each verified VPO replay in order")
        values: dict[str, tuple[float | None, ...]] = {}
        for name in ("distillation", "advantages", "importance_ratios"):
            array = report.get(name)
            if type(array) is not list or len(array) != len(record.generated_mask):
                raise ValueError("ablation diagnostics must preserve exact token coverage")
            checked: list[float | None] = []
            for value, generated in zip(array, record.generated_mask):
                if not generated:
                    if value is not None:
                        raise ValueError("masked ablation positions must remain absent")
                    checked.append(None)
                else:
                    number = _number(value, name)
                    if (name == "distillation" and abs(number) > 1) or (
                        name == "importance_ratios" and number <= 0
                    ):
                        raise ValueError("ablation signals require bounded D and positive ratios")
                    checked.append(number)
            values[name] = tuple(checked)
        signal, baseline = values["distillation"], values["advantages"]
        outcome = record.outcome.advantage
        original = _signal_control(signal, baseline, outcome)
        if original["advantages"] != baseline:
            raise ValueError("captured advantages do not match verifier-shaped hindsight")
        indices = [index for index, generated in enumerate(record.generated_mask) if generated]
        permuted = indices.copy()
        rng.shuffle(permuted)
        mapping = dict(zip(indices, permuted))
        source_indices = tuple(mapping.get(index) for index in range(len(signal)))
        shuffled = tuple(None if index is None else signal[index] for index in source_indices)
        reversed_signal = tuple(None if value is None else -value for value in signal)
        comparisons.append(
            {
                "replay_id": record.replay_id,
                "replay_digest": record.digest,
                "candidate_boundaries": [span.to_dict() for span in record.candidates],
                "generated_tokens": len(indices),
                "importance_ratios": values["importance_ratios"],
                "baseline": original,
                "shuffled_tokens": dict(
                    _signal_control(shuffled, baseline, outcome),
                    source_token_indices=source_indices,
                    changed_signal_tokens=sum(a != b for a, b in zip(signal, shuffled)),
                ),
                "reversed_hindsight": _signal_control(reversed_signal, baseline, outcome),
            }
        )
    payload = dict(
        snapshot,
        purpose="synthetic_hindsight_ablations",
        seed=seed,
        lookahead_steps=lookahead_steps,
    )
    if not authenticated(payload, authenticate, max_bytes=MAX_REPLAY_BYTES):
        raise ValueError("independent ablation source authentication is required")
    current = {"replay": [row.to_dict() for row in replay], "diagnostics": diagnostics}
    if canonical_json(current, max_bytes=MAX_REPLAY_BYTES) != before:
        raise ValueError("ablation input changed during authentication")
    return {
        "schema_version": "synthetic-hindsight-ablations-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_input": False,
        "source_digest": input_digest(payload, max_bytes=MAX_REPLAY_BYTES),
        "seed": seed,
        "comparisons": comparisons,
        "optimizer_steps": 0,
        "new_rollouts": 0,
        "behavioral_alignment_evidence": "unavailable",
        "uncertainty_estimate": None,
        "interpretation": "Finite signal arithmetic; no trained ablation or causal measurement.",
    }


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
