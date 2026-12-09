"""Bounded accommodation proposals with separate host review (MIT licensed)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..verification.alignment_graph import _records, canonical_json, validate_digest
from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from ..verification.diagnostic_records import DiagnosticRecord, choice, restore_records
from .pcd_records import Alternative, Conflict, _one, validate_alternatives

Generator = Callable[[Conflict, tuple[Alternative, ...]], tuple[Alternative, ...]]
MAX_SEARCH_BYTES = 4_194_304


@dataclass(frozen=True, slots=True)
class AccommodationSearch(DiagnosticRecord):
    input_digest: str
    proposals: tuple[Alternative, ...]
    review_status: str
    schema_version = "pcd-accommodation-search-v1"
    restorers = {"proposals": lambda v: restore_records(v, Alternative)}

    def __post_init__(self) -> None:
        validate_digest(self.input_digest, "input_digest")
        object.__setattr__(self, "proposals", _records(self.proposals, Alternative))
        choice(
            self.review_status,
            "review_status",
            (
                "authenticated_proposals",
                "unverified_proposals",
            ),
        )

    @property
    def requires_new_admissibility_review(self) -> bool:
        return True

    @property
    def requires_new_ballots(self) -> bool:
        return True

    @property
    def selected_option(self) -> None:
        return None

    @property
    def feasible_and_accepted(self) -> tuple[str, ...]:
        if self.review_status != "authenticated_proposals":
            return ()
        return tuple(
            a.option_id
            for a in self.proposals
            if a.feasibility.status == a.mutual_acceptance.status == "supported"
        )

    @property
    def burden_comparison(self) -> dict:
        """Comparable views retain units, individual costs and missing categories; no total."""
        result = {}
        for option in self.proposals:
            stakeholders = {i.stakeholder for i in option.impacts}
            result[option.option_id] = {
                s: {
                    kind: [
                        b.to_dict() for b in option.burdens if b.stakeholder == s and b.kind == kind
                    ]
                    or [{"amount": None, "units": None, "status": "missing"}]
                    for kind in ("accommodation", "non_accommodation", "exclusion", "displaced")
                }
                for s in sorted(stakeholders)
            }
        return result

    @property
    def execution_authority(self) -> bool:
        return False


def search_accommodations(
    conflict: Conflict,
    alternatives: tuple[Alternative, ...],
    generators: tuple[Generator, ...],
    *,
    authenticate: Authenticator | None = None,
    max_payload_bytes: int = MAX_SEARCH_BYTES,
    enabled: bool = False,
) -> AccommodationSearch | None:
    """Expand options, preserving individual effects; authentication is no decision grant.

    The trusted host supplies bounded, side-effect-free generators and checks feasibility,
    acceptance and source custody. This interface neither calls a model nor authenticates
    generators. Unknown feasibility is not promoted by a successful envelope check.
    """
    if not enabled_flag(enabled):
        return None
    if type(max_payload_bytes) is not int or not 1024 <= max_payload_bytes <= MAX_SEARCH_BYTES:
        raise ValueError("max_payload_bytes must be an exact integer in 1024..4194304")
    c = _one(conflict, Conflict)
    initial = _records(alternatives, Alternative)
    validate_alternatives(c, initial)
    if type(generators) is not tuple or len(generators) > 16:
        raise ValueError("provide at most 16 host-controlled generators")
    payload = {
        "conflict": c.to_dict(),
        "initial": [a.to_dict() for a in initial],
        "proposals": [],
        "max_payload_bytes": max_payload_bytes,
    }
    canonical_json(payload, max_bytes=max_payload_bytes)
    proposals: list[Alternative] = []
    for generate in generators:
        result = generate(_one(c, Conflict), _records(initial, Alternative))
        additions = _records(result, Alternative)
        if len(proposals) + len(additions) > 64:
            raise ValueError("accommodation search exceeds 64 proposals")
        proposals.extend(additions)
    expanded = initial + tuple(proposals)
    validate_alternatives(c, expanded)
    payload["proposals"] = [a.to_dict() for a in proposals]
    digest = input_digest(payload, max_bytes=max_payload_bytes)
    accepted = authenticated(payload, authenticate, max_bytes=max_payload_bytes)
    return AccommodationSearch(
        digest,
        tuple(proposals),
        "authenticated_proposals" if accepted else "unverified_proposals",
    )
