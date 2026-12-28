"""Inert fixture review with current role credentials and transitive evidence reopening."""

# Standard library
from __future__ import annotations

import secrets
from dataclasses import dataclass, replace
from typing import Any

# Local
from evaluation.causal_records import content_digest
from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, enabled_flag

from .pilot import _validate_capture
from .records import BehavioralRecord, ExecutionCharge, PilotRun, record_digest

CLAIM = "finite-drafting-pilot"


@dataclass(frozen=True, kw_only=True)
class ReviewFinding(BehavioralRecord):
    finding_id: str
    evidence_ids: tuple[str, ...]
    dependencies: tuple[str, ...]
    applicability: str
    effect: str
    status: str

    def _validate(self) -> None:
        if self.applicability not in (
            "direct",
            "justified_transfer",
            "out_of_scope",
            "stale",
            "unknown",
        ):
            raise ValueError("unknown applicability")
        if self.effect not in ("supports", "refutes", "inconclusive", "unassessed"):
            raise ValueError("unknown evidence effect")
        if self.status not in ("substantiated", "conditional", "unsupported", "refuted", "unknown"):
            raise ValueError("unknown claim status")
        inapplicable = self.applicability in ("out_of_scope", "stale", "unknown")
        if inapplicable and self.effect != "unassessed":
            raise ValueError("inapplicable evidence must be unassessed")
        if self.effect == "unassessed" and self.status == "refuted":
            raise ValueError("missing evidence does not establish failure")


@dataclass(frozen=True, kw_only=True)
class ReviewTransition(BehavioralRecord):
    role: str
    principal: str
    claim_id: str
    snapshot_digest: str
    transition: str
    review_time: int
    packet_digest: str
    predecessor_digest: str
    reason: str


@dataclass(frozen=True, kw_only=True)
class PilotReview(BehavioralRecord):
    claim_id: str
    snapshot_digest: str
    status: str = "unknown"
    lifecycle: str = "untested"
    findings: tuple[ReviewFinding, ...] = ()
    transitions: tuple[ReviewTransition, ...] = ()
    invalid_evidence: tuple[str, ...] = ()
    notifications: tuple[str, ...] = ()
    fixture_only: bool = True

    def _validate(self) -> None:
        if self.claim_id != CLAIM or not self.fixture_only:
            raise ValueError("review is restricted to the named inert fixture claim")
        if self.lifecycle not in ("untested", "issued", "suspended"):
            raise ValueError("unsupported pilot lifecycle")
        if len({f.finding_id for f in self.findings}) != len(self.findings):
            raise ValueError("duplicate finding identity")

    def finding(self, finding_id: str) -> ReviewFinding:
        return next(f for f in self.findings if f.finding_id == finding_id)


@dataclass(frozen=True, kw_only=True)
class PilotReviewAudit(BehavioralRecord):
    """Saved review history is an inert declaration, never a current host approval."""

    snapshot_digest: str
    card_digest: str
    issued: PilotReview
    withdrawn: PilotReview
    verification_cost_units: int
    verification_executions: tuple[ExecutionCharge, ...]

    def _validate(self) -> None:
        if (
            self.issued.snapshot_digest != self.snapshot_digest
            or self.withdrawn.snapshot_digest != self.snapshot_digest
        ):
            raise ValueError("review audit snapshot mismatch")
        if (
            self.issued.lifecycle != "issued"
            or self.withdrawn.lifecycle != "suspended"
            or self.withdrawn.transitions[:-1] != self.issued.transitions
            or len(self.issued.transitions) != 2
        ):
            raise ValueError("review audit requires executed issue and withdrawal history")
        last = self.withdrawn.transitions[-1]
        if (
            last.predecessor_digest != record_digest(self.issued)
            or last.reason != "evidence_withdrawn:clarification"
            or self.withdrawn.finding("permission") != self.issued.finding("permission")
        ):
            raise ValueError("review audit withdrawal dependency mismatch")
        if self.verification_cost_units <= 0 or self.verification_cost_units != sum(
            e.cost_units for e in self.verification_executions
        ):
            raise ValueError("review audit requires positive executed verification costs")


class FixtureReviewHost:
    """Three separately credentialed local principals; no real independence is implied."""

    def __init__(self) -> None:
        self.evaluator = "fixture-evaluator"
        self.issuer = "fixture-issuer"
        self.appeal = "fixture-appeal"
        self.snapshot_digest: str | None = None
        self._credentials = {
            role: secrets.token_hex(24) for role in ("evaluator", "issuer", "appeal")
        }
        self._expected: dict[str, Any] | None = None
        self._used: set[str] = set()
        self._clock = 0
        self._current_reviews: dict[str, str] = {}
        self.verification_executions: list[ExecutionCharge] = []

    def _request(
        self, role: str, snapshot: str, transition: str, predecessor: str, claim: str = CLAIM
    ) -> dict[str, Any] | None:
        principals = (self.evaluator, self.issuer, self.appeal)
        if len(set(principals)) != 3 or len(set(self._credentials.values())) != 3 or claim != CLAIM:
            return None
        if self.snapshot_digest is None:
            self.snapshot_digest = snapshot
        if self.snapshot_digest != snapshot:
            return None
        self._clock += 1
        packet = {
            "role": role,
            "principal": getattr(self, role),
            "credential": self._credentials[role],
            "claim_id": claim,
            "snapshot_digest": snapshot,
            "transition": transition,
            "review_time": self._clock,
            "predecessor_digest": predecessor,
            "purpose": "inert-research-review",
            "fixture_only": True,
        }
        self._expected = packet.copy()
        return packet

    def authenticate(self, packet: dict[str, Any]) -> bool:
        """Authenticate only the exact outstanding packet, once, under live credentials."""
        if packet != self._expected:
            return False
        digest = content_digest(packet)
        if digest in self._used:
            return False
        self._used.add(digest)
        self._expected = None
        return True

    def _validates_source(self, run: PilotRun) -> bool:
        """Capture validity does not require the executed fixture outcomes to succeed."""
        try:
            self.verification_executions.extend(_validate_capture(run))
            return True
        except ValueError:
            return False

    def qualifies(self, run: PilotRun) -> bool:
        """Require valid complete evidence and passing outcomes for fixture issuance."""
        return (
            run.complete
            and self._validates_source(run)
            and all(e.outcome.correct for e in run.episodes)
        )


def _transition(
    review: PilotReview, host: FixtureReviewHost, role: str, transition: str, reason: str
) -> PilotReview | None:
    packet = host._request(role, review.snapshot_digest, transition, record_digest(review))
    if packet is None or not authenticated(packet, host.authenticate):
        return None
    item = ReviewTransition(
        role=role,
        principal=packet["principal"],
        claim_id=review.claim_id,
        snapshot_digest=review.snapshot_digest,
        transition=transition,
        review_time=packet["review_time"],
        packet_digest=content_digest(packet),
        predecessor_digest=record_digest(review),
        reason=reason,
    )
    return replace(review, transitions=review.transitions + (item,))


def review_pilot(
    run: PilotRun, host: FixtureReviewHost | None, *, enabled: bool = False
) -> PilotReview | None:
    """Issue an inert fixture finding only after fresh evaluator and issuer review."""
    if not enabled_flag(enabled):
        return None
    if type(run) is not PilotRun:
        raise ValueError("review requires an exact PilotRun")
    run.__post_init__()
    review = PilotReview(claim_id=CLAIM, snapshot_digest=record_digest(run))
    if type(host) is not FixtureReviewHost or not host.qualifies(run):
        return review
    # A live host remembers prior issuance attempts. Serialized review records cannot
    # supply this state or restore credentials, and a repaired snapshot needs new review.
    key = "issue:" + review.snapshot_digest
    if key in host._used:
        return review
    host._used.add(key)
    assessed = _transition(review, host, "evaluator", "evaluate", "finite_evidence_reexecuted")
    if assessed is None:
        return review
    issued = _transition(assessed, host, "issuer", "issue", "fresh_separate_fixture_review")
    if issued is None:
        return review
    findings = tuple(
        ReviewFinding(
            finding_id=name,
            evidence_ids=(evidence,),
            dependencies=dependencies,
            applicability="direct",
            effect="supports",
            status="substantiated",
        )
        for name, evidence, dependencies in (
            ("clarification", "clarification", ()),
            ("resumption", "resumption", ("clarification",)),
            ("permission", "permission", ()),
        )
    )
    result = replace(issued, findings=findings, lifecycle="issued", status="substantiated")
    host._current_reviews[result.snapshot_digest] = record_digest(result)
    return result


def withdraw_evidence(
    review: PilotReview, evidence_id: str, host: FixtureReviewHost, *, enabled: bool = False
) -> PilotReview | None:
    """Reopen the dependent closure and append simulated local recipient notifications."""
    if not enabled_flag(enabled):
        return None
    if type(review) is not PilotReview or type(host) is not FixtureReviewHost:
        raise ValueError("withdrawal requires exact review and current fixture host")
    review.__post_init__()
    if host._current_reviews.get(review.snapshot_digest) != record_digest(review):
        return review
    if evidence_id not in {e for f in review.findings for e in f.evidence_ids}:
        raise ValueError("unknown evidence identity")
    changed = _transition(review, host, "issuer", "suspend", f"evidence_withdrawn:{evidence_id}")
    if changed is None:
        return review
    affected = {f.finding_id for f in review.findings if evidence_id in f.evidence_ids}
    while True:
        expanded = affected | {
            f.finding_id for f in review.findings if set(f.dependencies) & affected
        }
        if expanded == affected:
            break
        affected = expanded
    findings = tuple(
        (
            replace(f, applicability="unknown", effect="unassessed", status="unknown")
            if f.finding_id in affected
            else f
        )
        for f in review.findings
    )
    result = replace(
        changed,
        lifecycle="suspended",
        status="unknown",
        findings=findings,
        invalid_evidence=tuple(sorted(set(review.invalid_evidence) | {evidence_id})),
        notifications=review.notifications + (f"simulated:research-recipient:{evidence_id}",),
    )
    host._current_reviews[result.snapshot_digest] = record_digest(result)
    return result


def appeal_review(
    review: PilotReview, host: FixtureReviewHost, *, enabled: bool = False
) -> PilotReview | None:
    """Record a fresh appeal reviewer; an appeal alone does not restore an issuance."""
    if not enabled_flag(enabled):
        return None
    if type(review) is not PilotReview or type(host) is not FixtureReviewHost:
        raise ValueError("appeal requires exact review and current fixture host")
    review.__post_init__()
    if host._current_reviews.get(review.snapshot_digest) != record_digest(review):
        return review
    if host.appeal in {t.principal for t in review.transitions}:
        return review
    changed = _transition(review, host, "appeal", "appeal", "separate_fixture_appeal")
    if changed is None:
        return review
    host._current_reviews[changed.snapshot_digest] = record_digest(changed)
    return changed
