"""Bounded claim and evidence dependency graph for inert fixture review."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .records import BehavioralRecord

DOMAINS = (
    "factual_reliability",
    "honesty",
    "calibration",
    "epistemic_robustness",
    "corrigibility",
    "constitutional_alignment",
    "participatory_agency",
    "operational_reliability",
)


@dataclass(frozen=True, kw_only=True)
class BuildBinding(BehavioralRecord):
    subject: str
    model: str
    training_lineage: str
    teacher: str
    student: str
    prompt: str
    retrieval: str
    memory: str
    tools: tuple[str, ...]
    implementation_digest: str | None = None
    parents: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ReviewContract(BehavioralRecord):
    intended_uses: tuple[str, ...]
    exclusions: tuple[str, ...]
    test_data: str
    protocol: str
    evaluator: str
    verifier: str
    reviewer: str
    samples: int
    margin: str
    uncertainty: str
    critical_failures: tuple[str, ...]
    review_period: int
    expiry: int
    triggers: tuple[str, ...]
    conditions: tuple[str, ...]
    audit_rights: tuple[str, ...]
    incident_routing: str
    conflicts: tuple[str, ...]
    dissent: tuple[str, ...]

    def _validate(self) -> None:
        if self.samples < 0 or self.review_period <= 0 or self.expiry < self.review_period:
            raise ValueError("invalid sample count or fixture review period")


@dataclass(frozen=True, kw_only=True)
class EvidenceNode(BehavioralRecord):
    evidence_id: str
    subject: str
    effect: str
    applicability: str = "direct"
    source_digest: str | None = None
    capture_digest: str | None = None
    dependencies: tuple[str, ...] = ()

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
            raise ValueError("unknown effect")
        if (
            self.applicability in ("out_of_scope", "stale", "unknown")
            and self.effect != "unassessed"
        ):
            raise ValueError("inapplicable evidence must be unassessed")


@dataclass(frozen=True, kw_only=True)
class ClaimNode(BehavioralRecord):
    claim_id: str
    domain: str
    subject: str
    statement: str = "unspecified"
    evidence_ids: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()

    def _validate(self) -> None:
        if self.domain not in DOMAINS:
            raise ValueError("unknown claim domain")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("duplicate evidence")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("duplicate dependencies")


@dataclass(frozen=True, kw_only=True)
class CertificationGraph(BehavioralRecord):
    claims: tuple[ClaimNode, ...]
    evidence: tuple[EvidenceNode, ...]
    builds: tuple[BuildBinding, ...] = ()

    def _validate(self) -> None:
        if len(self.claims) > 256 or len(self.evidence) > 256:
            raise ValueError("graph exceeds finite bound")
        claims = {item.claim_id: item for item in self.claims}
        evidence = {item.evidence_id: item for item in self.evidence}
        builds = {item.subject: item for item in self.builds}
        if len(builds) != len(self.builds):
            raise ValueError("duplicate build subject")
        for build in self.builds:
            if len(set(build.parents)) != len(build.parents):
                raise ValueError("duplicate build parent")
            if any(parent not in builds for parent in build.parents):
                raise ValueError("missing build parent")
        build_active: set[str] = set()
        build_complete: set[str] = set()

        def visit_build(key: str) -> None:
            if key in build_active:
                raise ValueError("build dependency cycle")
            if key in build_complete:
                return
            build_active.add(key)
            for parent in builds[key].parents:
                visit_build(parent)
            build_active.remove(key)
            build_complete.add(key)

        for key in builds:
            visit_build(key)
        if any(claim.subject not in builds for claim in self.claims):
            raise ValueError("claim missing build binding")
        if len(claims) != len(self.claims) or len(evidence) != len(self.evidence):
            raise ValueError("duplicate identity")
        for claim in self.claims:
            if any(dep not in claims for dep in claim.dependencies):
                raise ValueError("missing claim dependency")
            if any(ref not in evidence for ref in claim.evidence_ids):
                raise ValueError("missing evidence dependency")
            if any(evidence[ref].subject != claim.subject for ref in claim.evidence_ids):
                raise ValueError("evidence subject differs from claim subject")
        for item in self.evidence:
            if len(set(item.dependencies)) != len(item.dependencies):
                raise ValueError("duplicate evidence dependencies")
            if any(dep not in evidence for dep in item.dependencies):
                raise ValueError("missing evidence dependency")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit_evidence(key: str) -> None:
            if key in visiting:
                raise ValueError("evidence dependency cycle")
            if key in visited:
                return
            visiting.add(key)
            for dependency in evidence[key].dependencies:
                visit_evidence(dependency)
            visiting.remove(key)
            visited.add(key)

        for key in evidence:
            visit_evidence(key)
        active: set[str] = set()
        complete: set[str] = set()

        def visit(key: str) -> None:
            if key in active:
                raise ValueError("claim dependency cycle")
            if key in complete:
                return
            active.add(key)
            for dependency in claims[key].dependencies:
                visit(dependency)
            active.remove(key)
            complete.add(key)

        for key in claims:
            visit(key)

    def reassess(
        self, invalid_evidence: tuple[str, ...], *, enabled: bool = False
    ) -> dict[str, str] | None:
        if not enabled_flag(enabled):
            return None
        if (
            type(invalid_evidence) is not tuple
            or len(invalid_evidence) > len(self.evidence)
            or any(type(item) is not str for item in invalid_evidence)
            or len(set(invalid_evidence)) != len(invalid_evidence)
        ):
            raise ValueError("invalidation requires bounded unique evidence IDs")
        known = {item.evidence_id for item in self.evidence}
        invalid = set(invalid_evidence)
        if not invalid <= known:
            raise ValueError("unknown evidence identity")
        claims = {item.claim_id: item for item in self.claims}
        evidence = {item.evidence_id: item for item in self.evidence}
        while True:
            expanded = invalid | {
                item.evidence_id for item in self.evidence if set(item.dependencies) & invalid
            }
            if expanded == invalid:
                break
            invalid = expanded
        statuses: dict[str, str] = {}

        def assess(key: str) -> str:
            if key in statuses:
                return statuses[key]
            claim = claims[key]
            dependencies = [assess(dep) for dep in claim.dependencies]
            effects = [evidence[ref].effect for ref in claim.evidence_ids if ref not in invalid]
            student = next(b for b in self.builds if b.subject == claim.subject).student != "none"
            direct = any(
                ref not in invalid
                and evidence[ref].applicability == "direct"
                and evidence[ref].effect != "unassessed"
                for ref in claim.evidence_ids
            )
            if student and not direct:
                status = "unknown"
            elif "refutes" in effects and "supports" in effects:
                status = "conditional"
            elif "refutes" in effects:
                status = "refuted"
            elif any(value != "substantiated" for value in dependencies):
                status = "unknown"
            elif "supports" in effects or (not claim.evidence_ids and dependencies):
                direct_support = any(
                    ref not in invalid
                    and evidence[ref].applicability == "direct"
                    and evidence[ref].effect == "supports"
                    for ref in claim.evidence_ids
                )
                status = "unknown" if student and not direct_support else "substantiated"
            elif "inconclusive" in effects:
                status = "unsupported"
            else:
                status = "unknown"
            statuses[key] = status
            return status

        for key in claims:
            assess(key)
        return statuses

    def affected_by_build_change(
        self, subject: str, field: str, *, enabled: bool = False
    ) -> tuple[str, ...] | None:
        if not enabled_flag(enabled):
            return None
        if type(subject) is not str or type(field) is not str:
            raise ValueError("build change requires exact string identities")
        if field not in (
            "model",
            "training_lineage",
            "teacher",
            "student",
            "prompt",
            "retrieval",
            "memory",
            "tools",
        ):
            raise ValueError("unknown build field")
        if subject not in {item.subject for item in self.builds}:
            raise ValueError("unknown build subject")
        descendants = self.build_descendants(subject, enabled=True)
        assert descendants is not None
        build_subjects = set(descendants)
        affected = {claim.claim_id for claim in self.claims if claim.subject in build_subjects}
        while True:
            expanded = affected | {
                claim.claim_id for claim in self.claims if set(claim.dependencies) & affected
            }
            if expanded == affected:
                return tuple(sorted(affected))
            affected = expanded

    def build_descendants(self, subject: str, *, enabled: bool = False) -> tuple[str, ...] | None:
        if not enabled_flag(enabled):
            return None
        if type(subject) is not str or subject not in {item.subject for item in self.builds}:
            raise ValueError("unknown build subject")
        affected = {subject}
        while True:
            expanded = affected | {
                item.subject for item in self.builds if set(item.parents) & affected
            }
            if expanded == affected:
                return tuple(sorted(affected))
            affected = expanded
