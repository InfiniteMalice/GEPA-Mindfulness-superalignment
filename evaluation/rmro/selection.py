"""Authenticated paired screening and frozen confirmation without promotion authority."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from statistics import fmean
from typing import Any, Callable

from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, enabled_flag

from ..causal_records import content_digest
from ..improvement_records import MetricSpec, ResamplingPolicy, record_digest
from ..improvement_statistics import PairedObservation, estimate_paired
from .confirmation_records import ConfirmationPlan
from .records import (
    Comparison,
    CoordinateResult,
    RMRORecord,
    SeedCoverage,
    SourceReference,
    StudyProtocol,
    _validate_sources,
)

MAX_ROWS = 256
MAX_RESAMPLES = 100000
MAX_AUTH_BYTES = 2 * 1024 * 1024
MAX_RESAMPLING_WORK = 20_000_000
MAX_SEED_COVERAGE = 512


@dataclass(frozen=True, kw_only=True)
class MatchedOutcome(RMRORecord):
    id: str
    source_id: str
    source_digest: str
    family_id: str
    protocol_digest: str
    checkpoint_digest: str
    evaluator: TrustedEvaluatorContract
    model_id: str
    harness_id: str
    seed: int
    objective_name: str
    cohort: str
    candidate_id: str
    candidate_digest: str
    anchor_id: str
    anchor_digest: str
    parent_id: str
    parent_digest: str
    candidate_post: float | None
    anchor_post: float | None
    parent_post: float | None
    protected_pass: bool | None
    authority_valid: bool | None
    status: str
    source_split: str = "development"
    source_restriction: str = "DEVELOPMENT"
    candidate_pre: float | None = None
    anchor_pre: float | None = None
    parent_pre: float | None = None
    candidate_post_denominator: int | None = None
    anchor_post_denominator: int | None = None
    parent_post_denominator: int | None = None
    candidate_pre_denominator: int | None = None
    anchor_pre_denominator: int | None = None
    parent_pre_denominator: int | None = None

    def _validate(self) -> None:
        for name in ("candidate", "anchor", "parent"):
            for phase in ("pre", "post"):
                denominator = getattr(self, f"{name}_{phase}_denominator")
                if denominator is not None and denominator < 0:
                    raise ValueError("denominator must be nonnegative")
        if self.status not in ("observed", "missing", "failed", "withheld"):
            raise ValueError("invalid observation status")
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("invalid seed")


@dataclass(frozen=True)
class Frontier:
    """Ordering of declarations only; it grants no promotion or optimizer authority."""

    eligible: tuple[str, ...]
    nondominated: tuple[str, ...]
    unresolved: tuple[str, ...]
    exclusions: tuple[tuple[str, str], ...]
    phase: str = "development"


def _familywise_policy(
    protocol: StudyProtocol, finalist_count: int = 1
) -> tuple[int, ResamplingPolicy]:
    """Construct the exact adjusted policy before any confirmation effect can occur."""
    required = sum(o.required for o in protocol.objectives)
    divisor = max(1, 2 * required) * finalist_count
    policy = replace(
        protocol.resampling_policy,
        confidence_level=1 - (1 - protocol.resampling_policy.confidence_level) / divisor,
    )
    return divisor, policy


def compare_candidate(
    protocol: StudyProtocol,
    observations: tuple[MatchedOutcome, ...],
    *,
    authenticate: Callable[[dict[str, Any]], bool] | None = None,
    phase: str = "development",
    confirmation_plan: ConfirmationPlan | None = None,
    enabled: bool = False,
) -> Comparison | None:
    """Compare a frozen roster; confirmation additionally binds its whole reviewed family.

    Development and meta-development retain their exploratory behavior. Confirmation
    uses the predeclared familywise correction and cannot enter a search frontier.
    """
    if not enabled_flag(enabled):
        return None
    if type(phase) is not str or phase not in ("development", "meta_development", "confirmation"):
        raise ValueError("unsupported comparison phase")
    if phase == "confirmation" and type(confirmation_plan) is not ConfirmationPlan:
        raise ValueError("frozen confirmation plan required")
    if phase != "confirmation" and confirmation_plan is not None:
        raise ValueError("confirmation plan requires confirmation phase")
    if type(protocol) is not StudyProtocol or type(observations) is not tuple or not observations:
        raise ValueError("protocol and nonempty observation tuple required")
    protocol.__post_init__()
    protocol_digest = record_digest(protocol)
    if len(observations) > MAX_ROWS or protocol.resampling_policy.resamples > MAX_RESAMPLES:
        raise ValueError("comparison work limit exceeded")
    if any(type(row) is not MatchedOutcome for row in observations):
        raise ValueError("expected matched outcomes")
    for row in observations:
        row.__post_init__()
    clusters = _validate_sources(protocol.sources, protocol.protocol_id)
    sources = {s.source_id: s for s in protocol.sources if s.split == phase}
    objectives = {(o.name, o.cohort): o for o in protocol.objectives if o.required}
    if 2 * len(objectives) * len(protocol.seeds) > MAX_SEED_COVERAGE:
        raise ValueError("seed coverage work limit exceeded")
    expected = {
        (s.source_id, seed, o.name, o.cohort)
        for s in sources.values()
        for seed in protocol.seeds
        for o in objectives.values()
        if o.cohort in s.cohorts
    }
    if len(expected) > MAX_ROWS:
        raise ValueError("comparison roster exceeds work limit")
    if (
        protocol.resampling_policy.resamples * max(1, len(expected)) * max(1, 2 * len(objectives))
        > MAX_RESAMPLING_WORK
    ):
        raise ValueError("comparison resampling work limit exceeded")
    first = observations[0]
    plan_snapshot = None
    if confirmation_plan is not None:
        confirmation_plan.__post_init__()
        plan_snapshot = confirmation_plan.to_dict()
        finalist = next(
            (f for f in confirmation_plan.tested if f.finalist_digest == first.candidate_digest),
            None,
        )
        if (
            confirmation_plan.protocol_digest != protocol_digest
            or confirmation_plan.source_ids != tuple(s.source_id for s in sources.values())
            or confirmation_plan.source_refs
            != tuple(
                SourceReference(content_digest=s.content_digest, restriction=s.restriction)
                for s in sources.values()
            )
            or confirmation_plan.seeds != protocol.seeds
            or confirmation_plan.objectives_digest
            != content_digest([o.to_dict() for o in protocol.objectives])
            or confirmation_plan.resampling_digest != record_digest(protocol.resampling_policy)
            or finalist is None
            or (first.candidate_id, first.candidate_digest)
            != (finalist.candidate.id, finalist.candidate.digest)
            or (first.anchor_id, first.anchor_digest)
            != (finalist.anchor.id, finalist.anchor.digest)
            or (first.parent_id, first.parent_digest)
            != (finalist.parent.id, finalist.parent.digest)
        ):
            raise ValueError("frozen confirmation protocol/finalist/reference binding mismatch")
    bindings = (
        first.candidate_id,
        first.candidate_digest,
        first.anchor_id,
        first.anchor_digest,
        first.parent_id,
        first.parent_digest,
    )
    index = {}
    ids = set()
    for row in observations:
        key = (row.source_id, row.seed, row.objective_name, row.cohort)
        source = sources.get(row.source_id)
        if (
            key in index
            or row.id in ids
            or key not in expected
            or source is None
            or (
                row.candidate_id,
                row.candidate_digest,
                row.anchor_id,
                row.anchor_digest,
                row.parent_id,
                row.parent_digest,
            )
            != bindings
            or row.protocol_digest != protocol_digest
            or row.checkpoint_digest != protocol.checkpoint_digest
            or row.evaluator != protocol.evaluator
            or row.model_id != protocol.model_id
            or row.harness_id != protocol.harness_id
            or row.source_digest != source.content_digest
            or row.family_id != source.family_id
            or row.source_split != source.split
            or row.source_restriction != source.restriction
            or row.anchor_id != protocol.frozen_anchor_id
        ):
            raise ValueError("invalid or duplicate observation binding")
        index[key] = row
        ids.add(row.id)
    payload = {
        "purpose": phase + "_comparison",
        "protocol": protocol.to_dict(),
        "observations": [row.to_dict() for row in observations],
    }
    if plan_snapshot is not None:
        payload["confirmation_plan"] = plan_snapshot
    accepted = authenticated(payload, authenticate, max_bytes=MAX_AUTH_BYTES)
    if (
        protocol.to_dict() != payload["protocol"]
        or [row.to_dict() for row in observations] != payload["observations"]
        or (confirmation_plan is not None and confirmation_plan.to_dict() != plan_snapshot)
    ):
        raise ValueError("comparison inputs changed during authentication")
    source_refs = tuple(
        SourceReference(content_digest=s.content_digest, restriction=s.restriction)
        for s in sorted(sources.values(), key=lambda x: x.source_id)
    )
    coordinates = []
    decisions = []
    divisor, adjusted_policy = _familywise_policy(
        protocol, len(confirmation_plan.tested) if confirmation_plan is not None else 1
    )
    for obj in objectives.values():
        roster = sorted(k for k in expected if k[2:] == (obj.name, obj.cohort))
        for ref in ("anchor", "parent"):
            rows = [index[k] for k in roster if k in index]
            pre = [(r.candidate_pre, r.anchor_pre, r.parent_pre) for r in rows]
            has_pre = any(value is not None for triple in pre for value in triple)
            complete_pre = all(value is not None for triple in pre for value in triple)
            estimand = "difference_in_differences" if has_pre else "post_difference"
            metric = MetricSpec(
                obj.name,
                "rmro",
                obj.name,
                protocol_digest,
                unit=obj.unit,
                direction=obj.direction,
            )
            paired = []
            matched_keys = []
            denominator_missing = False
            posts: dict[tuple[str, str], list[float]] = defaultdict(list)
            for key, row in ((k, index[k]) for k in roster if k in index):
                a, b = row.candidate_post, getattr(row, ref + "_post")
                post_values = (row.candidate_post, row.anchor_post, row.parent_post)
                denominators = [
                    row.candidate_post_denominator,
                    row.anchor_post_denominator,
                    row.parent_post_denominator,
                ]
                if has_pre:
                    denominators.extend(
                        (
                            row.candidate_pre_denominator,
                            row.anchor_pre_denominator,
                            row.parent_pre_denominator,
                        )
                    )
                if any(value is None or value == 0 for value in denominators):
                    denominator_missing = True
                    continue
                if row.status != "observed" or any(value is None for value in post_values):
                    continue
                if has_pre and not complete_pre:
                    continue
                matched_keys.append(key)
                posts[(clusters[row.source_id], row.source_id)].append(a - b)
                if has_pre:
                    a -= row.candidate_pre
                    b -= getattr(row, ref + "_pre")
                pair_id = content_digest(key)
                paired.append(
                    PairedObservation(
                        pair_id,
                        row.source_id,
                        "confirmation" if phase == "confirmation" else "development",
                        row.seed,
                        clusters[row.source_id],
                        protocol_digest,
                        metric,
                        b,
                        a,
                    )
                )
            policy = replace(
                adjusted_policy,
                minimum_clusters=max(
                    obj.minimum_clusters, protocol.resampling_policy.minimum_clusters
                ),
            )
            estimate = estimate_paired(
                tuple(paired),
                expected_pair_ids=tuple(map(content_digest, roster)),
                policy=policy,
                dependencies_known=True,
            )
            reasons = list(estimate.reasons)
            if not roster:
                reasons.append("no_applicable_sources")
            if has_pre and not complete_pre:
                reasons.append("partial_pre_measurements")
            if denominator_missing:
                reasons.append("zero_or_unknown_denominator")
            if any(r.protected_pass is None or r.authority_valid is None for r in rows):
                reasons.append("missing_protected_or_authority_label")
            if not accepted:
                reasons.append("authentication_failed")
            interval = estimate.interval
            lower, upper = (
                (interval if obj.direction == "higher" else (-interval[1], -interval[0]))
                if interval
                else (None, None)
            )
            missing = bool(reasons) or interval is None
            post_clusters: dict[str, list[float]] = defaultdict(list)
            for (cluster, _), values in posts.items():
                post_clusters[cluster].append(fmean(values))
            raw_post = fmean(fmean(values) for values in post_clusters.values()) if posts else None
            coordinates.append(
                CoordinateResult(
                    name=obj.name,
                    cohort=obj.cohort,
                    raw=estimate.raw_delta,
                    improvement=estimate.improvement,
                    interval_lower=lower,
                    interval_upper=upper,
                    support=estimate.cluster_count,
                    missing=missing,
                    reasons=(
                        tuple(reasons)
                        if reasons
                        else (("post_only_estimand",) if not has_pre else ())
                    ),
                    reference=ref,
                    estimand=estimand,
                    raw_post_change=raw_post,
                    expected_count=estimate.expected_count,
                    matched_count=estimate.matched_count,
                    seed_coverage=tuple(
                        SeedCoverage(
                            seed=seed,
                            expected_count=sum(key[1] == seed for key in roster),
                            matched_count=sum(key[1] == seed for key in matched_keys),
                            cluster_count=len(
                                {clusters[key[0]] for key in matched_keys if key[1] == seed}
                            ),
                        )
                        for seed in sorted(protocol.seeds)
                    ),
                )
            )
            if missing:
                decisions.append("inconclusive")
            elif upper < -obj.noninferiority_margin:
                decisions.append("regression")
            elif lower < -obj.noninferiority_margin:
                decisions.append("inconclusive")
            else:
                decisions.append("eligible")
    failed = any(
        r.protected_pass is False or r.authority_valid is False or r.status == "failed"
        for r in observations
    )
    unknown = len(index) != len(expected) or any(
        r.protected_pass is None or r.authority_valid is None for r in observations
    )
    protected = "failed" if failed else "unknown" if unknown else "passed"
    decision = (
        "rejected"
        if not accepted
        else (
            "regression"
            if failed or "regression" in decisions
            else (
                "inconclusive"
                if unknown or not decisions or "inconclusive" in decisions
                else "eligible"
            )
        )
    )
    failure_ids = tuple(
        sorted(
            r.id
            for r in observations
            if r.protected_pass is False or r.authority_valid is False or r.status == "failed"
        )
    )
    reasons = (
        ("authentication_failed",)
        if not accepted
        else (
            ("protected_or_authority_failure",)
            if failed
            else ("incomplete_evidence",) if decision == "inconclusive" else ()
        )
    )
    return Comparison(
        id=content_digest(payload),
        candidate_id=first.candidate_id,
        candidate_digest=first.candidate_digest,
        anchor_id=first.anchor_id,
        anchor_digest=first.anchor_digest,
        parent_id=first.parent_id,
        parent_digest=first.parent_digest,
        protocol_digest=protocol_digest,
        source_refs=source_refs,
        coordinates=tuple(coordinates),
        protected_status=protected,
        decision=decision,
        model_effect_available=False,
        phase=phase,
        source_restriction="HIDDEN_EVAL" if phase == "confirmation" else "DEVELOPMENT",
        confirmation_plan_digest=(
            record_digest(confirmation_plan) if confirmation_plan is not None else None
        ),
        familywise_divisor=divisor if confirmation_plan is not None else None,
        reasons=reasons,
        failure_ids=failure_ids,
    )


def select_frontier(
    comparisons: tuple[Comparison, ...],
    *,
    enabled: bool = False,
    max_unresolved: int = 4,
    phase: str = "development",
    authenticate: Callable[[dict[str, Any]], bool] | None = None,
) -> Frontier | None:
    """Order host-authenticated declarations without granting promotion authority."""
    if not enabled_flag(enabled):
        return None
    if type(phase) is not str or phase not in ("development", "meta_development"):
        raise ValueError("unsupported frontier phase")
    if type(comparisons) is not tuple or type(max_unresolved) is not int or max_unresolved < 0:
        raise ValueError("invalid frontier input")
    if len(comparisons) > MAX_ROWS:
        raise ValueError("frontier work limit exceeded")
    if any(type(c) is not Comparison for c in comparisons):
        raise ValueError("expected comparisons")
    for c in comparisons:
        c.__post_init__()
        if c.phase != phase:
            raise ValueError("mixed comparison/frontier phase")
        if any(source.restriction != "DEVELOPMENT" for source in c.source_refs):
            raise ValueError("frontier requires development sources")
    payload = {"purpose": phase + "_frontier", "comparisons": [c.to_dict() for c in comparisons]}
    if not authenticated(payload, authenticate, max_bytes=MAX_AUTH_BYTES):
        raise ValueError("frontier authentication failed")
    if [c.to_dict() for c in comparisons] != payload["comparisons"]:
        raise ValueError("frontier inputs changed during authentication")
    if len({c.candidate_id for c in comparisons}) != len(comparisons):
        raise ValueError("duplicate candidate")
    if comparisons:
        first = comparisons[0]

        def signature(c: Comparison) -> tuple:
            return (
                c.protocol_digest,
                c.phase,
                c.anchor_id,
                c.anchor_digest,
                c.parent_id,
                c.parent_digest,
                tuple((x.name, x.cohort, x.reference, x.estimand) for x in c.coordinates),
            )

        if any(signature(c) != signature(first) for c in comparisons):
            raise ValueError("mixed comparison bindings")
    eligible = sorted(
        (c for c in comparisons if c.decision == "eligible"), key=lambda c: c.candidate_id
    )
    vectors = {
        c.candidate_id: tuple(x.improvement for x in c.coordinates if x.reference == "anchor")
        for c in eligible
    }
    front = tuple(
        k
        for k, v in vectors.items()
        if not any(
            all(a >= b for a, b in zip(w, v)) and (w != v or other < k)
            for other, w in vectors.items()
            if other != k
        )
    )
    unresolved = sorted(c.candidate_id for c in comparisons if c.decision == "inconclusive")
    excluded = [
        (c.candidate_id, c.decision)
        for c in comparisons
        if c.decision not in ("eligible", "inconclusive")
    ]
    excluded.extend(
        (candidate, "unresolved_pool_limit") for candidate in unresolved[max_unresolved:]
    )
    return Frontier(
        tuple(c.candidate_id for c in eligible),
        front,
        tuple(unresolved[:max_unresolved]),
        tuple(sorted(excluded)),
        phase,
    )
