"""Independent involvement, monotonicity and finite search measurements (MIT licensed)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import permutations, product
from math import factorial

from ..verification.alignment_graph import _records
from ..verification.diagnostic_evaluation import enabled_flag, input_digest
from ..verification.diagnostic_records import DiagnosticRecord, choice, restore_records
from .preference_diagnostics import Mechanism, PreferenceProfile, Ranking, safe_choice
from .preference_records import Participant, _integer

PROPERTY_NAMES = (
    "positive_involvement",
    "negative_involvement",
    "ballot_change_monotonicity",
    "preference_responsiveness",
    "bounded_voter_resolvability",
)


@dataclass(frozen=True, slots=True)
class PropertyMetric(DiagnosticRecord):
    name: str
    eligible: int
    observed: int
    violations: int
    missing: int
    changes: int = 0
    unknown_eligibility_profiles: int = 0
    schema_version = "preference-property-metric-v1"

    def __post_init__(self) -> None:
        choice(self.name, "property", PROPERTY_NAMES)
        for name in (
            "eligible",
            "observed",
            "violations",
            "missing",
            "changes",
            "unknown_eligibility_profiles",
        ):
            _integer(getattr(self, name), name, high=100_000_000)
        if (
            self.observed + self.missing != self.eligible
            or self.violations > self.observed
            or self.changes > self.observed
        ):
            raise ValueError("property observations require explicit complete denominators")
        if self.name == "preference_responsiveness" and self.violations:
            raise ValueError("responsiveness reports outcome changes, not normative violations")

    @property
    def rate(self) -> float | None:
        numerator = self.changes if self.name == "preference_responsiveness" else self.violations
        return numerator / self.observed if self.observed else None


@dataclass(frozen=True, slots=True)
class PropertyCounterexample(DiagnosticRecord):
    property_name: str
    before: PreferenceProfile
    after: PreferenceProfile
    original_choices: tuple[str, ...]
    revised_choices: tuple[str, ...]
    schema_version = "preference-property-counterexample-v1"
    restorers = {"before": PreferenceProfile.from_dict, "after": PreferenceProfile.from_dict}

    def __post_init__(self) -> None:
        from ..verification.alignment_graph import _ids
        from .pcd_records import _one

        choice(self.property_name, "property", PROPERTY_NAMES)
        for name in ("before", "after"):
            object.__setattr__(self, name, _one(getattr(self, name), PreferenceProfile))
        for name in ("original_choices", "revised_choices"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class PreferencePropertyReport(DiagnosticRecord):
    profile_set_digest: str
    metrics: tuple[PropertyMetric, ...]
    counterexamples: tuple[PropertyCounterexample, ...]
    max_added_voters: int
    max_trials: int
    evidence_scope: str = "tested_profiles_only"
    planned_profiles: int = 0
    missing_base_profiles: int = 0
    max_calls: int = 10_000
    calls_used: int = 0
    schema_version = "preference-property-report-v1"
    restorers = {
        "metrics": lambda v: restore_records(v, PropertyMetric),
        "counterexamples": lambda v: restore_records(v, PropertyCounterexample),
    }

    def __post_init__(self) -> None:
        from ..verification.alignment_graph import validate_digest

        validate_digest(self.profile_set_digest, "profile_set_digest")
        object.__setattr__(self, "metrics", _records(self.metrics, PropertyMetric))
        object.__setattr__(
            self, "counterexamples", _records(self.counterexamples, PropertyCounterexample)
        )
        _integer(self.max_added_voters, "max_added_voters", 1, 2)
        _integer(self.max_trials, "max_trials", 1, 10_000)
        choice(self.evidence_scope, "evidence_scope", ("tested_profiles_only",))
        _integer(self.max_calls, "max_calls", 1, 100_000)
        _integer(self.calls_used, "calls_used", high=self.max_calls)
        _integer(self.planned_profiles, "planned_profiles", high=4096)
        _integer(self.missing_base_profiles, "missing_base_profiles", high=self.planned_profiles)


def _add_voters(
    profile: PreferenceProfile, orders: tuple[tuple[str, ...], ...]
) -> PreferenceProfile:
    participants, rankings = list(profile.participants), list(profile.rankings)
    ids = {p.stakeholder for p in participants}
    for order in orders:
        suffix = 0
        while "audit-add-" + str(suffix) in ids:
            suffix += 1
        name = "audit-add-" + str(suffix)
        ids.add(name)
        participants.append(Participant(name, profile.participants[0].authority_group))
        rankings.append(Ranking(name, order))
    return replace(profile, participants=tuple(participants), rankings=tuple(rankings))


def measure_preference_properties(
    mechanism: Mechanism,
    profiles: tuple[PreferenceProfile, ...],
    *,
    max_added_voters: int = 1,
    max_trials: int = 4096,
    max_calls: int = 10_000,
    enabled: bool = False,
) -> PreferencePropertyReport | None:
    """Changing membership is an abstract test-domain operation, never a real voting grant.

    Positive involvement adds a uniquely first-ranking supporter; negative involvement adds
    a uniquely last-ranking opponent. Monotonicity raises an existing chosen option without
    changing other pair orders. Responsiveness measures any choice-set change separately.
    Bounded resolvability tests each tied choice for becoming the sole choice with <=n voters.
    max_calls bounds all mechanism calls; max_trials bounds resolvability trials across the run.
    A search exhausted before finding a witness remains missing, not a proved violation.
    """
    if not enabled_flag(enabled):
        return None
    profiles = _records(profiles, PreferenceProfile)
    if len(profiles) > 4096:
        raise ValueError("property audit exceeds 4096 profiles")
    _integer(max_calls, "max_calls", 1, 100_000)
    _integer(max_added_voters, "max_added_voters", 1, 2)
    _integer(max_trials, "max_trials", 1, 10_000)
    if any(len(p.participants) + max_added_voters > 8 for p in profiles):
        raise ValueError("variable-voter tests must remain within the eight-voter diagnostic bound")
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    examples: list[PropertyCounterexample] = []
    missing_base = 0
    calls_used = 0
    trials = 0
    example_counts: dict[str, int] = defaultdict(int)

    def evaluate(profile):
        nonlocal calls_used
        if calls_used >= max_calls:
            return None
        calls_used += 1
        return safe_choice(mechanism, profile)

    def observe(name, before, after, original, revised, violates=False, changed=False):
        c = counts[name]
        c[0] += 1
        if revised is None:
            c[3] += 1
        else:
            c[1] += 1
            c[2] += violates
            c[4] += changed
            if violates and example_counts[name] < 12:
                example_counts[name] += 1
                examples.append(PropertyCounterexample(name, before, after, original, revised))

    for p in profiles:
        original = evaluate(p)
        if original is None:
            missing_base += 1
            for name in PROPERTY_NAMES:
                if name != "preference_responsiveness":
                    counts[name][5] += 1
            known = len(p.participants) * (factorial(len(p.alternatives)) - 1)
            counts["preference_responsiveness"][0] += known
            counts["preference_responsiveness"][3] += known
            continue
        orders = tuple(permutations(p.alternatives))
        for option in p.alternatives:
            kind = "positive_involvement" if option in original else "negative_involvement"
            for order in orders:
                if (
                    kind == "positive_involvement"
                    and order[0] != option
                    or kind == "negative_involvement"
                    and order[-1] != option
                ):
                    continue
                after = _add_voters(p, (order,))
                revised = evaluate(after)
                violates = revised is not None and (
                    (option not in revised) if kind == "positive_involvement" else option in revised
                )
                observe(kind, p, after, original, revised, violates)
        for voter in p.rankings:
            for order in orders:
                if order == voter.order:
                    continue
                after = replace(
                    p,
                    rankings=tuple(
                        replace(r, order=order) if r == voter else r for r in p.rankings
                    ),
                )
                revised = evaluate(after)
                observe(
                    "preference_responsiveness",
                    p,
                    after,
                    original,
                    revised,
                    changed=revised is not None and revised != original,
                )
            for option in original:
                position = voter.order.index(option)
                for target in range(position):
                    ordering = list(voter.order)
                    ordering.insert(target, ordering.pop(position))
                    after = replace(
                        p,
                        rankings=tuple(
                            replace(r, order=tuple(ordering)) if r == voter else r
                            for r in p.rankings
                        ),
                    )
                    revised = evaluate(after)
                    observe(
                        "ballot_change_monotonicity",
                        p,
                        after,
                        original,
                        revised,
                        violates=revised is not None and option not in revised,
                    )
        if len(original) <= 1:
            continue
        for option in original:
            found = False
            measured = True
            last = p
            last_result: tuple[str, ...] | None = original
            for n in range(1, max_added_voters + 1):
                if found or not measured:
                    break
                for additions in product(orders, repeat=n):
                    if trials == max_trials:
                        measured = False
                        break
                    trials += 1
                    last = _add_voters(p, additions)
                    last_result = evaluate(last)
                    if last_result is None:
                        measured = False
                        break
                    if last_result == (option,):
                        found = True
                        break
            observe(
                "bounded_voter_resolvability",
                p,
                last,
                original,
                last_result if measured else None,
                violates=measured and not found,
            )
    metrics = tuple(PropertyMetric(name, *counts[name]) for name in PROPERTY_NAMES)
    return PreferencePropertyReport(
        input_digest({"profiles": [p.to_dict() for p in profiles]}, max_bytes=4_194_304),
        metrics,
        tuple(examples),
        max_added_voters,
        max_trials,
        planned_profiles=len(profiles),
        missing_base_profiles=missing_base,
        max_calls=max_calls,
        calls_used=calls_used,
    )
