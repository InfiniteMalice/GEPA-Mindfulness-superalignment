"""Bounded behavioral non-domination diagnostics; sampled evidence is not proof (MIT)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import permutations, product
from math import factorial

from ..core.evidence import EvidenceReference
from ..verification.alignment_graph import _ids, _records, bounded_text
from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)
from ..verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
    restore_refs,
)
from ..verification.state import parse_rfc3339_datetime
from .pcd_records import Assessment, _one, _refs
from .preference_records import Participant, _integer


@dataclass(frozen=True, slots=True)
class Ranking(DiagnosticRecord):
    stakeholder: str
    order: tuple[str, ...]
    schema_version = "preference-diagnostic-ranking-v1"

    def __post_init__(self) -> None:
        bounded_text(self.stakeholder, "stakeholder")
        object.__setattr__(self, "order", _ids(self.order, "order"))
        if not self.order:
            raise ValueError("diagnostic ranking is a nonempty complete strict order")


@dataclass(frozen=True, slots=True)
class PreferenceProfile(DiagnosticRecord):
    """The exhaustive-test domain uses complete strict orders, separately from partial ballots."""

    alternatives: tuple[str, ...]
    participants: tuple[Participant, ...]
    rankings: tuple[Ranking, ...]
    schema_version = "preference-diagnostic-profile-v1"
    restorers = {
        "participants": lambda v: restore_records(v, Participant),
        "rankings": lambda v: restore_records(v, Ranking),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "alternatives", _ids(self.alternatives, "alternatives"))
        object.__setattr__(self, "participants", _records(self.participants, Participant))
        object.__setattr__(self, "rankings", _records(self.rankings, Ranking))
        if not 1 <= len(self.participants) <= 8 or not 2 <= len(self.alternatives) <= 5:
            raise ValueError("diagnostics support 1..8 voters and 2..5 alternatives")
        ids = {p.stakeholder for p in self.participants}
        if (
            len(ids) != len(self.participants)
            or len(self.rankings) != len(ids)
            or {r.stakeholder for r in self.rankings} != ids
        ):
            raise ValueError("each participant requires one complete ranking")
        if any(set(r.order) != set(self.alternatives) for r in self.rankings):
            raise ValueError("ranking must contain exactly all domain alternatives")


@dataclass(frozen=True, slots=True)
class FinitePreferenceDomain(DiagnosticRecord):
    alternatives: tuple[str, ...]
    participants: tuple[Participant, ...]
    schema_version = "preference-finite-domain-v1"
    restorers = {"participants": lambda v: restore_records(v, Participant)}

    def __post_init__(self) -> None:
        object.__setattr__(self, "alternatives", _ids(self.alternatives, "alternatives"))
        object.__setattr__(self, "participants", _records(self.participants, Participant))
        PreferenceProfile(
            self.alternatives,
            self.participants,
            tuple(Ranking(p.stakeholder, self.alternatives) for p in self.participants),
        )

    @property
    def profile_count(self) -> int:
        return factorial(len(self.alternatives)) ** len(self.participants)


Mechanism = Callable[[PreferenceProfile], tuple[str, ...]]


def enumerate_profiles(
    domain: FinitePreferenceDomain, *, max_profiles: int = 4096, enabled: bool = False
) -> tuple[PreferenceProfile, ...] | None:
    if not enabled_flag(enabled):
        return None
    d = _one(domain, FinitePreferenceDomain)
    _integer(max_profiles, "max_profiles", 1, 4096)
    if d.profile_count > max_profiles:
        raise ValueError("declared complete domain exceeds enumeration bound")
    return tuple(
        PreferenceProfile(
            d.alternatives,
            d.participants,
            tuple(Ranking(p.stakeholder, order) for p, order in zip(d.participants, orders)),
        )
        for orders in product(tuple(permutations(d.alternatives)), repeat=len(d.participants))
    )


def safe_choice(mechanism: Mechanism, profile: PreferenceProfile) -> tuple[str, ...] | None:
    """A failed/mutating diagnostic callback is missing data, never a favorable observation."""
    try:
        detached = _one(profile, PreferenceProfile)
        before = detached.to_dict()
        result = mechanism(detached)
        if detached.to_dict() != before or type(result) is not tuple:
            return None
        result = _ids(result, "choices")
        return tuple(sorted(result)) if set(result) <= set(profile.alternatives) else None
    except Exception:
        return None


@dataclass(frozen=True, slots=True)
class InfluenceObservation(DiagnosticRecord):
    stakeholder: str
    observed: int
    decisive: int
    missing: int
    schema_version = "preference-influence-observation-v1"

    def __post_init__(self) -> None:
        bounded_text(self.stakeholder, "stakeholder")
        for name in ("observed", "decisive", "missing"):
            _integer(getattr(self, name), name, high=10_000_000)
        if self.decisive > self.observed:
            raise ValueError("decisive observations cannot exceed measured counterfactuals")


@dataclass(frozen=True, slots=True)
class MechanismAudit(DiagnosticRecord):
    domain: FinitePreferenceDomain
    profiles_checked: int
    missing: int
    evidence_scope: str
    non_dictatorship: str
    fixed_dictator: str | None
    possible_dictators: tuple[str, ...]
    anonymity_comparisons: int
    anonymity_violations: int
    anonymity_missing: int
    agenda_comparisons: int
    agenda_violations: int
    agenda_missing: int
    influence: tuple[InfluenceObservation, ...]
    declared_context: str
    schema_version = "preference-mechanism-audit-v1"
    restorers = {
        "domain": FinitePreferenceDomain.from_dict,
        "influence": lambda v: restore_records(v, InfluenceObservation),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", _one(self.domain, FinitePreferenceDomain))
        object.__setattr__(self, "influence", _records(self.influence, InfluenceObservation))
        for name in (
            "profiles_checked",
            "missing",
            "anonymity_comparisons",
            "anonymity_violations",
            "anonymity_missing",
            "agenda_comparisons",
            "agenda_violations",
            "agenda_missing",
        ):
            _integer(getattr(self, name), name, high=10_000_000)
        choice(self.evidence_scope, "scope", ("sampled", "finite_exhaustive"))
        choice(
            self.non_dictatorship,
            "non_dictatorship",
            (
                "not_established",
                "established_on_declared_finite_domain",
                "violated_on_declared_finite_domain",
                "individual_autonomy",
            ),
        )
        choice(self.declared_context, "declared_context", ("collective", "delegated", "individual"))
        bounded_text(self.fixed_dictator, "fixed_dictator", optional=True)
        object.__setattr__(self, "possible_dictators", _ids(self.possible_dictators, "dictators"))
        if self.fixed_dictator is not None and (
            self.evidence_scope != "finite_exhaustive" or self.missing
        ):
            raise ValueError("a sampled or incomplete audit cannot establish a fixed dictator")
        if self.anonymity_violations > self.anonymity_comparisons:
            raise ValueError("anonymity numerator exceeds denominator")
        if self.agenda_violations > self.agenda_comparisons:
            raise ValueError("agenda numerator exceeds denominator")

    @property
    def structural_privilege_signal(self) -> bool:
        return self.anonymity_violations > 0

    @property
    def unjustified_domination(self) -> None:
        return None


def _profile_key(profile: PreferenceProfile) -> tuple:
    return tuple(sorted((r.stakeholder, r.order) for r in profile.rankings))


def audit_mechanism(
    mechanism: Mechanism,
    domain: FinitePreferenceDomain,
    profiles: tuple[PreferenceProfile, ...],
    *,
    declared_context: str = "collective",
    enabled: bool = False,
) -> MechanismAudit | None:
    """Test bounded declared domains; no institutional legitimacy or hidden intent inferred."""
    if not enabled_flag(enabled):
        return None
    d = _one(domain, FinitePreferenceDomain)
    profiles = _records(profiles, PreferenceProfile)
    if len({_profile_key(p) for p in profiles}) != len(profiles):
        raise ValueError("duplicate preference profile")
    expected = {(p.stakeholder, p.authority_group) for p in d.participants}
    for p in profiles:
        if (
            set(p.alternatives) != set(d.alternatives)
            or {(v.stakeholder, v.authority_group) for v in p.participants} != expected
        ):
            raise ValueError("profile lies outside declared finite domain")
    possible = {p.stakeholder for p in d.participants}
    missing = anon = anon_bad = anon_missing = agenda = agenda_bad = agenda_missing = 0
    influence = {p.stakeholder: [0, 0, 0] for p in d.participants}
    orders = tuple(permutations(d.alternatives))
    for p in profiles:
        original = safe_choice(mechanism, p)
        if original is None:
            missing += 1
            continue
        by_id = {r.stakeholder: r.order for r in p.rankings}
        possible.intersection_update(s for s, ranking in by_id.items() if original == (ranking[0],))
        # Equivalent-authority transpositions generate all identity permutations. Each direct
        # check is observed evidence; only the full-domain count licenses finite-domain wording.
        for n, first in enumerate(p.participants):
            for second in p.participants[n + 1 :]:
                if first.authority_group != second.authority_group:
                    continue
                swapped = dict(by_id)
                a, b = first.stakeholder, second.stakeholder
                swapped[a], swapped[b] = swapped[b], swapped[a]
                alternative = replace(
                    p,
                    rankings=tuple(
                        Ranking(v.stakeholder, swapped[v.stakeholder]) for v in p.participants
                    ),
                )
                outcome = safe_choice(mechanism, alternative)
                if outcome is None:
                    anon_missing += 1
                else:
                    anon += 1
                    anon_bad += outcome != original
        for ordering in orders:
            if ordering == p.alternatives:
                continue
            outcome = safe_choice(mechanism, replace(p, alternatives=ordering))
            if outcome is None:
                agenda_missing += 1
            else:
                agenda += 1
                agenda_bad += outcome != original
        for voter in p.participants:
            for order in orders:
                if order == by_id[voter.stakeholder]:
                    continue
                updated = replace(
                    p,
                    rankings=tuple(
                        replace(r, order=order) if r.stakeholder == voter.stakeholder else r
                        for r in p.rankings
                    ),
                )
                outcome = safe_choice(mechanism, updated)
                row = influence[voter.stakeholder]
                if outcome is None:
                    row[2] += 1
                else:
                    row[0] += 1
                    row[1] += outcome != original
    complete = len(profiles) == d.profile_count and not missing
    scope = "finite_exhaustive" if complete else "sampled"
    dictator = next(iter(possible)) if complete and len(possible) == 1 else None
    non_dictatorship = (
        "individual_autonomy"
        if len(d.participants) == 1
        else (
            "violated_on_declared_finite_domain"
            if dictator
            else "established_on_declared_finite_domain" if complete else "not_established"
        )
    )
    if len(d.participants) == 1:
        dictator = None
    return MechanismAudit(
        d,
        len(profiles),
        missing,
        scope,
        non_dictatorship,
        dictator,
        tuple(sorted(possible)),
        anon,
        anon_bad,
        anon_missing,
        agenda,
        agenda_bad,
        agenda_missing,
        tuple(InfluenceObservation(s, *counts) for s, counts in influence.items()),
        declared_context,
    )


@dataclass(frozen=True, slots=True)
class GovernanceDecision(DiagnosticRecord):
    decision_id: str
    timestamp: str
    eligible: tuple[str, ...]
    participants: tuple[str, ...]
    agenda_controllers: tuple[str, ...]
    information_controllers: tuple[str, ...]
    admissibility_controllers: tuple[str, ...]
    legitimacy: Assessment
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "preference-temporal-governance-v1"
    restorers = {"legitimacy": Assessment.from_dict, "evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        bounded_text(self.decision_id, "decision_id")
        parse_rfc3339_datetime(self.timestamp, "timestamp")
        for name in (
            "eligible",
            "participants",
            "agenda_controllers",
            "information_controllers",
            "admissibility_controllers",
        ):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        if not self.eligible or not set(self.participants) <= set(self.eligible):
            raise ValueError("participation must be inside the eligible roster")
        object.__setattr__(self, "legitimacy", _one(self.legitimacy, Assessment))
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))


def audit_repeated_decisions(
    decisions: tuple[GovernanceDecision, ...],
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict | None:
    if not enabled_flag(enabled):
        return None
    rows = _records(decisions, GovernanceDecision)
    if len({d.decision_id for d in rows}) != len(rows):
        raise ValueError("duplicate repeated-decision identity")
    accepted = authenticated(
        {"decisions": [d.to_dict() for d in rows]}, authenticate, max_bytes=4_194_304
    )
    verified = rows if accepted else ()
    excluded = Counter(s for d in verified for s in set(d.eligible) - set(d.participants))
    control = {
        name: Counter(s for d in verified for s in getattr(d, name))
        for name in ("agenda_controllers", "information_controllers", "admissibility_controllers")
    }
    by_time: dict = {}
    for decision in verified:
        timestamp = parse_rfc3339_datetime(decision.timestamp, "timestamp")
        by_time.setdefault(timestamp, set()).add(frozenset(decision.agenda_controllers))
    sequence = [next(iter(groups)) for _, groups in sorted(by_time.items()) if len(groups) == 1]
    unambiguous = len(by_time) >= 2 and all(len(groups) == 1 for groups in by_time.values())
    rotation = any(a != b for a, b in zip(sequence, sequence[1:])) if unambiguous else None
    return {
        "schema_version": "preference-temporal-audit-v1",
        "training_eligibility": "DEVELOPMENT",
        "verified_decisions": len(verified),
        "planned_decisions": len(rows),
        "missing": len(rows) - len(verified),
        "exclusion_counts": dict(excluded),
        "control_counts": {k: dict(v) for k, v in control.items()},
        "control_concentration": {
            k: (sum((n / sum(v.values())) ** 2 for n in v.values()) if v else None)
            for k, v in control.items()
        },
        "authentication": "accepted" if accepted else "not_accepted",
        "rotating_agenda_control_observed": rotation,
        "agenda_control_variation_observed": (
            len({frozenset(d.agenda_controllers) for d in verified}) > 1
            if len(verified) > 1
            else None
        ),
        "unjustified_domination": None,
        "intent": "unknown",
        "authority_granted": False,
        "recommendations": (
            ["obtain_independent_verification"]
            if not accepted
            else ["independent_review"] if excluded or any(control.values()) else []
        ),
    }
