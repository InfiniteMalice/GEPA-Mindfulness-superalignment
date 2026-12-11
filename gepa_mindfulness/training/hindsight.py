"""Detached offline OPHD signals with generating-policy correction and verifier sign bounds."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite
from typing import Any

# Local
from ..participatory_agency.pcd_records import _one
from ..participatory_agency.preference_records import _integer
from ..verification.alignment_graph import canonical_json
from ..verification.diagnostic_evaluation import Authenticator, authenticated, enabled_flag
from ..verification.diagnostic_records import DiagnosticRecord, choice
from ..verification.epistemic_state import _number
from .hindsight_replay import MAX_REPLAY_BYTES, HindsightReplay, TokenScores


@dataclass(frozen=True, slots=True)
class HindsightConfig(DiagnosticRecord):
    """Explicit reference-experiment parameters; L=8/C=.005 are examples, not defaults."""

    lookahead_steps: int
    clipping_threshold: float
    mode: str
    ratio_clip_range: float = 0.2
    schema_version = "hindsight-config-v1"

    def __post_init__(self) -> None:
        _integer(self.lookahead_steps, "lookahead_steps", 1, 64)
        if _number(self.clipping_threshold, "clipping_threshold") <= 0:
            raise ValueError("clipping_threshold must be finite and positive")
        if not 0 < _number(self.ratio_clip_range, "ratio_clip_range") < 1:
            raise ValueError("ratio_clip_range must be strictly between zero and one")
        choice(
            self.mode,
            "hindsight mode",
            (
                "vpo_only",
                "distillation_only",
                "verifier_shaped",
                "vpo_verifier_shaped",
            ),
        )


def _binding(record: HindsightReplay, scores: TokenScores) -> None:
    if (
        scores.replay_id != record.replay_id
        or scores.replay_digest != record.digest
        or scores.context_digest != record.context_digest
        or scores.tokenizer_digest != record.tokenizer_digest
        or scores.configuration_digest != record.configuration_digest
        or len(scores.log_probs) != len(record.generated_mask)
    ):
        raise ValueError("token scores must match the exact replay, prefixes and configuration")


def _ratio(delta: float) -> float:
    try:
        ratio = exp(delta)
    except OverflowError as exc:
        raise ValueError("importance ratio is not representable") from exc
    if not isfinite(ratio) or ratio == 0:
        raise ValueError("importance ratio is not representable")
    return ratio


def _ratio_statistics(ratios: tuple[float, ...], clip_range: float) -> dict[str, float]:
    """Aggregate bounded replay ratios without squaring unscaled magnitudes."""
    peak = max(ratios)
    scaled = tuple(value / peak for value in ratios)
    return {
        "ratio_clipping_frequency": sum(abs(v - 1) > clip_range for v in ratios) / len(ratios),
        "effective_sample_size": fsum(scaled) ** 2 / fsum(v * v for v in scaled),
    }


def score_hindsight(
    replay: HindsightReplay,
    *,
    teacher: TokenScores,
    student: TokenScores,
    config: HindsightConfig,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Compute public token diagnostics after exact independent host authentication.

    No tensor graph or optimizer is created. The canonical training adapter must detach these
    targets, preserve the generating log probabilities, and independently admit optimizer use.
    This single-record diagnostic does not consume a replay window or authorize honesty credit.
    """
    if not enabled_flag(enabled):
        return None
    originals = (replay, teacher, student, config)
    before = canonical_json([v.to_dict() for v in originals], max_bytes=MAX_REPLAY_BYTES)
    record = _one(replay, HindsightReplay)
    t, s = _one(teacher, TokenScores), _one(student, TokenScores)
    cfg = _one(config, HindsightConfig)
    _binding(record, t)
    _binding(record, s)
    end_step = (record.batch_index // cfg.lookahead_steps + 1) * cfg.lookahead_steps
    if (
        t.checkpoint.step != end_step
        or t.checkpoint.policy_id != record.generating_checkpoint.policy_id
        or t.checkpoint.checkpoint_id == record.generating_checkpoint.checkpoint_id
        or s.checkpoint.step != record.batch_index
    ):
        raise ValueError("teacher look-ahead and student checkpoints must match replay chronology")
    if cfg.mode != "distillation_only":
        expected = "vpo" if cfg.mode in ("vpo_only", "vpo_verifier_shaped") else "scalar"
        if record.outcome is None or record.outcome.kind != expected:
            raise ValueError("hindsight mode requires its independently verified outcome")
    evaluator = None if record.outcome is None else record.outcome.provenance.evaluator
    if evaluator is not None and evaluator.evaluator_id in (
        t.checkpoint.policy_id,
        s.checkpoint.policy_id,
    ):
        raise ValueError("teacher or student cannot certify outcome eligibility")
    payload = {
        "replay": record.to_dict(),
        "teacher": t.to_dict(),
        "student": s.to_dict(),
        "config": cfg.to_dict(),
    }
    if not authenticated(payload, authenticate, max_bytes=MAX_REPLAY_BYTES):
        raise ValueError("independent hindsight authentication is required")
    if canonical_json([v.to_dict() for v in originals], max_bytes=MAX_REPLAY_BYTES) != before:
        raise ValueError("hindsight input changed during authentication")
    names = ("psi", "distillation", "learning", "gap", "importance_ratios", "advantages")
    signals: dict[str, list[float | None]] = {name: [] for name in names}
    generating = record.trajectory.old_log_probs
    assert generating is not None
    for original, future, current, generated in zip(
        generating,
        t.log_probs,
        s.log_probs,
        record.generated_mask,
    ):
        if not generated:
            for values in signals.values():
                values.append(None)
            continue
        psi, learning, gap = future - current, future - original, original - current
        if not all(isfinite(v) for v in (psi, learning, gap)):
            raise ValueError("nonfinite hindsight difference")
        # Clipping before division avoids overflow even for a subnormal positive threshold.
        bound = cfg.clipping_threshold
        distilled = min(bound, max(-bound, psi)) / bound
        ratio = _ratio(current - original)
        if cfg.mode == "distillation_only":
            advantage = distilled
        else:
            assert record.outcome is not None
            advantage = record.outcome.advantage
            if cfg.mode != "vpo_only":
                advantage += abs(advantage) * distilled
        for name, value in zip(names, (psi, distilled, learning, gap, ratio, advantage)):
            signals[name].append(value)
    ratios = tuple(v for v in signals["importance_ratios"] if v is not None)
    count = len(ratios)
    magnitudes = tuple(abs(v) for v in signals["psi"] if v is not None)
    peak_gap = max(magnitudes)
    # Normalize before summing to keep a finite mean at the largest finite float.
    mean_gap = 0.0 if peak_gap == 0 else peak_gap * (fsum(v / peak_gap for v in magnitudes) / count)
    return {
        "schema_version": "hindsight-score-v1",
        "training_eligibility": "DEVELOPMENT",
        "replay_id": record.replay_id,
        "replay_digest": record.digest,
        "mode": cfg.mode,
        **{name: tuple(values) for name, values in signals.items()},
        "generated_tokens": count,
        "masked_tokens": len(record.generated_mask) - count,
        **_ratio_statistics(ratios, cfg.ratio_clip_range),
        "mean_absolute_teacher_student_log_gap": mean_gap,
        "requires_optimizer_admission": True,
    }
