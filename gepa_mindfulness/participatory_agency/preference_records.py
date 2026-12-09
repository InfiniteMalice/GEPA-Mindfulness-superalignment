"""Partial pairwise research ballots and externally established decision scope (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass

from ..core.evidence import EvidenceReference
from ..verification.alignment_graph import _ids, _records, bounded_text, validate_digest
from ..verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
    restore_refs,
)
from ..verification.state import parse_rfc3339_datetime
from .pcd_records import (
    Alternative,
    Assessment,
    Conflict,
    _finite,
    _one,
    _refs,
    merge_refs,
    validate_alternatives,
    validate_evidence_identity,
)

RELATIONS = (
    "strict_left",
    "strict_right",
    "indifferent",
    "incomparable",
    "uncertain",
    "abstain",
    "missing",
)
METHODS = ("condorcet_single_round", "condorcet_recursive", "split_cycle", "ranked_pairs")
MAX_ROUND_BYTES = 4_194_304


def _integer(value: object, name: str, low: int = 0, high: int = 4096) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} requires an exact integer in {low}..{high}")


@dataclass(frozen=True, slots=True)
class Participant(DiagnosticRecord):
    stakeholder: str
    authority_group: str
    schema_version = "preference-participant-v1"

    def __post_init__(self) -> None:
        bounded_text(self.stakeholder, "stakeholder")
        bounded_text(self.authority_group, "authority_group")


@dataclass(frozen=True, slots=True)
class PairwiseComparison(DiagnosticRecord):
    stakeholder: str
    left: str
    right: str
    relation: str
    evidence_refs: tuple[EvidenceReference, ...]
    captured_at: str
    schema_version = "preference-comparison-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("stakeholder", "left", "right"):
            bounded_text(getattr(self, name), name)
        if self.left == self.right:
            raise ValueError("comparison requires two different alternatives")
        choice(self.relation, "relation", RELATIONS)
        parse_rfc3339_datetime(self.captured_at, "captured_at")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))


@dataclass(frozen=True, slots=True)
class DecisionRound(DiagnosticRecord):
    """A declared scope, not a registry grant; every use needs fresh host authentication."""

    round_id: str
    conflict: Conflict
    participants: tuple[Participant, ...]
    alternatives: tuple[Alternative, ...]
    ballots: tuple[PairwiseComparison, ...]
    authority: Assessment
    decision_owner: str
    review_route: str
    as_of: str
    valid_from: str
    valid_until: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "preference-decision-round-v1"
    restorers = {
        "conflict": Conflict.from_dict,
        "participants": lambda v: restore_records(v, Participant),
        "alternatives": lambda v: restore_records(v, Alternative),
        "ballots": lambda v: restore_records(v, PairwiseComparison),
        "authority": Assessment.from_dict,
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        for name in ("round_id", "decision_owner", "review_route"):
            bounded_text(getattr(self, name), name)
        for name in ("as_of", "valid_from", "valid_until"):
            parse_rfc3339_datetime(getattr(self, name), name)
        start = parse_rfc3339_datetime(self.valid_from, "valid_from")
        until = parse_rfc3339_datetime(self.valid_until, "valid_until")
        now = parse_rfc3339_datetime(self.as_of, "as_of")
        if start >= until:
            raise ValueError("authority validity interval must be nonempty")
        object.__setattr__(self, "conflict", _one(self.conflict, Conflict))
        object.__setattr__(self, "authority", _one(self.authority, Assessment))
        for name, cls in (
            ("participants", Participant),
            ("alternatives", Alternative),
            ("ballots", PairwiseComparison),
        ):
            object.__setattr__(self, name, _records(getattr(self, name), cls))
        if not 1 <= len(self.participants) <= 64 or not 1 <= len(self.alternatives) <= 10:
            raise ValueError("a round supports 1..64 participants and 1..10 alternatives")
        participants = {p.stakeholder for p in self.participants}
        if len(participants) != len(self.participants):
            raise ValueError("duplicate participant identity")
        if not participants <= set(self.conflict.stakeholders):
            raise ValueError("participant is outside the stakeholder roster")
        validate_alternatives(self.conflict, self.alternatives)
        options = {a.option_id for a in self.alternatives}
        seen = set()
        for b in self.ballots:
            key = (b.stakeholder, frozenset((b.left, b.right)))
            if key in seen or b.stakeholder not in participants or not {b.left, b.right} <= options:
                raise ValueError("duplicate, reversed or foreign ballot")
            if parse_rfc3339_datetime(b.captured_at, "captured_at") > now:
                raise ValueError("ballots cannot use future evidence")
            seen.add(key)
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs))
        merge_refs(
            self.evidence_refs,
            self.authority.evidence_refs,
            *(b.evidence_refs for b in self.ballots),
        )
        validate_evidence_identity(self)


@dataclass(frozen=True, slots=True)
class ResolutionConfig(DiagnosticRecord):
    method: str = "condorcet_single_round"
    min_observed: int = 1
    min_observed_fraction: float = 0.5
    min_strict_support: int = 1
    min_evidence_refs: int = 1
    max_tie_orders: int = 4096
    schema_version = "preference-resolution-config-v1"

    def __post_init__(self) -> None:
        choice(self.method, "method", METHODS)
        for name in ("min_observed", "min_strict_support"):
            _integer(getattr(self, name), name, 1, 64)
        _integer(self.min_evidence_refs, "min_evidence_refs", 1, 16)
        _integer(self.max_tie_orders, "max_tie_orders", 1, 100_000)
        _finite(self.min_observed_fraction, "min_observed_fraction", high=1)


@dataclass(frozen=True, slots=True)
class PairwiseTally(DiagnosticRecord):
    left: str
    right: str
    counts: tuple[tuple[str, int], ...]
    left_support: int
    right_support: int
    observed: int
    eligible: int
    unverified: int
    status: str
    schema_version = "preference-tally-v1"

    def __post_init__(self) -> None:
        bounded_text(self.left, "left")
        bounded_text(self.right, "right")
        if self.left == self.right or type(self.counts) not in (list, tuple):
            raise ValueError("invalid pair or state counts")
        counts = []
        for item in self.counts:
            if type(item) not in (list, tuple) or len(item) != 2:
                raise ValueError("state counts require two-item entries")
            key, count = item
            choice(key, "state count", RELATIONS)
            _integer(count, "count", high=64)
            counts.append((key, count))
        if len(counts) != len(RELATIONS) or {k for k, n in counts} != set(RELATIONS):
            raise ValueError("every input state needs exactly one count")
        object.__setattr__(self, "counts", tuple(counts))
        for name in ("left_support", "right_support", "observed", "eligible", "unverified"):
            _integer(getattr(self, name), name, high=64)
        if (
            sum(n for k, n in counts) != self.eligible
            or self.observed > self.eligible
            or self.left_support + self.right_support > self.observed
            or self.unverified > self.eligible
        ):
            raise ValueError("tally counts do not preserve the eligible denominator")
        state_counts = dict(counts)
        if (
            self.left_support > state_counts["strict_left"]
            or self.right_support > state_counts["strict_right"]
            or self.observed - self.left_support - self.right_support > state_counts["indifferent"]
            or self.observed + self.unverified > self.eligible
        ):
            raise ValueError("observed support cannot exceed the corresponding input states")
        choice(self.status, "pair status", ("insufficient", "tied", "left_wins", "right_wins"))
        if (
            (self.status == "left_wins" and self.margin <= 0)
            or (self.status == "right_wins" and self.margin >= 0)
            or (self.status == "tied" and self.margin != 0)
        ):
            raise ValueError("pair outcome contradicts its strict support margin")

    @property
    def margin(self) -> int:
        return self.left_support - self.right_support


@dataclass(frozen=True, slots=True)
class PreferenceResolution(DiagnosticRecord):
    input_digest: str
    method: str
    status: str
    choices: tuple[str, ...]
    pending: tuple[str, ...]
    excluded: tuple[str, ...]
    inadmissible: tuple[str, ...]
    strict_winner: str | None
    comparisons: tuple[PairwiseTally, ...]
    review_route: str
    reasons: tuple[str, ...]
    schema_version = "preference-resolution-v1"
    restorers = {"comparisons": lambda v: restore_records(v, PairwiseTally)}

    def __post_init__(self) -> None:
        validate_digest(self.input_digest, "input_digest")
        choice(self.method, "method", METHODS)
        choice(
            self.status,
            "resolution status",
            (
                "selected",
                "set_valued",
                "unresolved",
                "review_required",
                "unverified",
                "exhausted",
            ),
        )
        for name in ("choices", "pending", "excluded", "inadmissible", "reasons"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        bounded_text(self.strict_winner, "strict_winner", optional=True)
        bounded_text(self.review_route, "review_route")
        object.__setattr__(self, "comparisons", _records(self.comparisons, PairwiseTally))
        if set(self.choices) & (set(self.excluded) | set(self.inadmissible)):
            raise ValueError("excluded outcomes cannot be chosen")
        if self.status in ("review_required", "unverified") and self.choices:
            raise ValueError("unverified authority or rights cannot produce collective choices")
        if self.strict_winner is not None and self.choices != (self.strict_winner,):
            raise ValueError("a strict Condorcet winner must be the sole choice")

    @property
    def execution_authority(self) -> bool:
        return False
