"""Frozen confirmation declarations; none restores execution custody or promotion authority."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from .budget import _sum
from .finite_records import FixedPolicy, RunCondition
from .records import (
    Comparison,
    ResourceUsage,
    RewardImplementation,
    RMRORecord,
    SourceReference,
    _digest,
    record_digest,
)

MAX_FINALISTS = 2
FAMILYWISE_POLICY = "bonferroni_coordinates_references_finalists"


@dataclass(frozen=True, kw_only=True)
class FrozenActor(RMRORecord):
    id: str
    digest: str
    policy: FixedPolicy | None
    implementation: RewardImplementation | None
    condition: RunCondition
    missing_reason: str | None = None

    def _validate(self) -> None:
        _digest(self.digest)
        if (self.policy is None) != (self.missing_reason is not None):
            raise ValueError("unavailable actor requires an explicit missing reason")
        if self.implementation is not None and (
            self.id != self.implementation.id or self.digest != record_digest(self.implementation)
        ):
            raise ValueError("frozen actor implementation identity mismatch")


@dataclass(frozen=True, kw_only=True)
class FrozenFinalist(RMRORecord):
    finalist_digest: str
    candidate: FrozenActor
    anchor: FrozenActor
    parent: FrozenActor
    omission_reason: str | None = None

    def _validate(self) -> None:
        if self.finalist_digest != self.candidate.digest:
            raise ValueError("frozen finalist must retain its candidate identity")


@dataclass(frozen=True, kw_only=True)
class ConfirmationPlan(RMRORecord):
    protocol_digest: str
    finalists: tuple[FrozenFinalist, ...]
    source_ids: tuple[str, ...]
    source_refs: tuple[SourceReference, ...]
    seeds: tuple[int, ...]
    objectives_digest: str
    resampling_digest: str
    mode: str
    control: str
    batch_requests: tuple[ResourceUsage, ...]
    member_counts: tuple[int, ...]
    whole_reservation: ResourceUsage
    familywise_policy: str = FAMILYWISE_POLICY
    finalist_limit: int = MAX_FINALISTS
    finalist_rule: str = "ascending_implementation_digest"
    reuse_policy: str = "none_each_reference_is_separately_executed_and_charged"
    source_restriction: str = "HIDDEN_EVAL"

    @property
    def tested(self) -> tuple[FrozenFinalist, ...]:
        return tuple(f for f in self.finalists if f.omission_reason is None)

    def _validate(self) -> None:
        digests = tuple(f.finalist_digest for f in self.finalists)
        if tuple(sorted(set(digests))) != digests:
            raise ValueError("confirmation requires the stable complete finalist roster")
        if (
            self.finalist_limit != MAX_FINALISTS
            or self.finalist_rule != "ascending_implementation_digest"
            or self.familywise_policy != FAMILYWISE_POLICY
            or self.reuse_policy != "none_each_reference_is_separately_executed_and_charged"
            or self.source_restriction != "HIDDEN_EVAL"
            or any(s.restriction != "HIDDEN_EVAL" for s in self.source_refs)
        ):
            raise ValueError("unsupported frozen confirmation policy")
        if len(self.tested) > MAX_FINALISTS or tuple(self.tested) != self.finalists[:MAX_FINALISTS]:
            raise ValueError("confirmation cap must use the predeclared stable prefix")
        if len(self.batch_requests) != len(self.tested) or len(self.member_counts) != len(
            self.tested
        ):
            raise ValueError("confirmation batch roster mismatch")
        if any(n > 64 or n < 0 for n in self.member_counts):
            raise ValueError("confirmation member roster exceeds work bound")
        if self.whole_reservation != _sum(self.batch_requests):
            raise ValueError("confirmation whole reservation differs from its planned batches")
        if self.mode not in ("frozen_policy", "matched_rescoring") or self.control not in (
            "recursive",
            "frozen",
            "no_memory",
            "uniform",
        ):
            raise ValueError("invalid frozen confirmation mode/control")
        for finalist in self.finalists:
            for actor in (finalist.candidate, finalist.anchor, finalist.parent):
                actor.__post_init__()
                if actor.condition.memory_enabled != (self.control != "no_memory"):
                    raise ValueError("frozen actor memory condition mismatch")
                if (
                    self.mode == "matched_rescoring"
                    and actor.policy is not None
                    and (
                        actor.policy.name != "careful"
                        or actor.condition.conditional_threshold != 0.5
                    )
                ):
                    raise ValueError("matched rescoring requires matched actors and conditions")


@dataclass(frozen=True, kw_only=True)
class ConfirmationResult(RMRORecord):
    finalist_digest: str
    status: str
    reason: str
    usage: ResourceUsage
    plan_digest: str
    comparison: Comparison | None = None
    missing_reasons: tuple[str, ...] = ()
    capture_ids: tuple[str, ...] = ()
    source_refs: tuple[SourceReference, ...] = ()
    source_restriction: str = "HIDDEN_EVAL"

    def _validate(self) -> None:
        if self.status not in ("pending", "confirmed", "rejected", "withheld"):
            raise ValueError("invalid confirmation status")
        if self.source_restriction != "HIDDEN_EVAL" or any(
            s.restriction != "HIDDEN_EVAL" for s in self.source_refs
        ):
            raise ValueError("confirmation results retain HIDDEN_EVAL")
        if self.comparison is not None and (
            self.comparison.phase != "confirmation"
            or self.comparison.source_restriction != "HIDDEN_EVAL"
            or self.comparison.confirmation_plan_digest != self.plan_digest
            or self.comparison.candidate_digest != self.finalist_digest
        ):
            raise ValueError("confirmation comparison/plan binding mismatch")
        if self.status == "confirmed" and (
            self.comparison is None or self.comparison.decision != "eligible"
        ):
            raise ValueError("confirmation requires a complete noninferior comparison")
