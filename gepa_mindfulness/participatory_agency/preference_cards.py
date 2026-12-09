"""Versioned property cards for exact experimental resolution settings (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass

from ..verification.alignment_graph import _ids, _records, bounded_text
from ..verification.diagnostic_evaluation import enabled_flag, input_digest
from ..verification.diagnostic_records import DiagnosticRecord, choice, restore_records
from .pcd_records import _one
from .preference_records import ResolutionConfig


@dataclass(frozen=True, slots=True)
class PropertyClaim(DiagnosticRecord):
    name: str
    evidence_kind: str
    statement: str
    assumptions: tuple[str, ...]
    verification: tuple[str, ...]
    schema_version = "preference-property-claim-v1"

    def __post_init__(self) -> None:
        for name in ("name", "statement"):
            bounded_text(getattr(self, name), name)
        choice(
            self.evidence_kind,
            "evidence_kind",
            (
                "implementation_invariant",
                "tested_finite_domain",
                "hypothesis",
                "not_guaranteed",
            ),
        )
        for name in ("assumptions", "verification"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class PropertyCard(DiagnosticRecord):
    card_id: str
    version: str
    config: ResolutionConfig
    maturity: str
    claims: tuple[PropertyClaim, ...]
    relaxed_properties: tuple[str, ...]
    formal_assumptions: tuple[str, ...]
    empirical_support: tuple[str, ...]
    known_counterexamples: tuple[str, ...]
    counterexample_reference_config: ResolutionConfig
    participation_requirements: tuple[str, ...]
    rights_authority_assumptions: tuple[str, ...]
    computational_cost: str
    resolution_procedure: str
    responsible_authority: str
    review_and_grievance: str
    schema_version = "preference-property-card-v1"
    restorers = {
        "config": ResolutionConfig.from_dict,
        "counterexample_reference_config": ResolutionConfig.from_dict,
        "claims": lambda v: restore_records(v, PropertyClaim),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", _one(self.config, ResolutionConfig))
        object.__setattr__(
            self,
            "counterexample_reference_config",
            _one(self.counterexample_reference_config, ResolutionConfig),
        )
        object.__setattr__(self, "claims", _records(self.claims, PropertyClaim))
        for name in (
            "card_id",
            "version",
            "computational_cost",
            "resolution_procedure",
            "responsible_authority",
            "review_and_grievance",
        ):
            bounded_text(getattr(self, name), name)
        choice(self.maturity, "maturity", ("experimental",))
        for name in (
            "relaxed_properties",
            "formal_assumptions",
            "empirical_support",
            "known_counterexamples",
            "participation_requirements",
            "rights_authority_assumptions",
        ):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        if self.card_id != "preference-card-v1:" + input_digest(self.config.to_dict()):
            raise ValueError(
                "property card must bind exact method, thresholds and enumeration bound"
            )


def property_card(config: ResolutionConfig, *, enabled: bool = False) -> PropertyCard | None:
    if not enabled_flag(enabled):
        return None
    config = _one(config, ResolutionConfig)
    assumptions = (
        "Only independently authenticated admissible outcomes and legitimate "
        "collective jurisdiction",
        "One unit vote per declared eligible stakeholder; equivalent authority is host established",
        "Adequate pairwise observations and evidence under the exact serialized configuration",
        "Finite-domain diagnostics assume a deterministic, stateless, side-effect-free mechanism",
    )
    invariant = PropertyClaim(
        "strict_condorcet_winner_and_loser",
        "implementation_invariant",
        "A strict winner is the sole choice; an initial strict loser cannot be chosen "
        "in this round",
        assumptions[:3],
        ("tests/test_preference_resolution.py",),
    )
    tested = PropertyClaim(
        "anonymity_and_finite_non_dictatorship",
        "tested_finite_domain",
        "Four-method generated tests cover guards and permutations; exhaustive non-dictatorship "
        "tests cover the single-round baseline on three alternatives and two voters",
        assumptions,
        ("tests/test_preference_resolution.py", "tests/test_preference_diagnostics.py"),
    )
    costs = {
        "condorcet_single_round": "O(v*a^2) tallying plus O(a^2) strict guard; one loser exclusion",
        "condorcet_recursive": "O(v*a^2) tallying plus at most a O(a^2) loser-removal rounds",
        "split_cycle": "O(v*a^2 + a^3); all-pairs maximum bottleneck return paths",
        "ranked_pairs": "Product of factorial tie-group sizes, capped by max_tie_orders; "
        "exhaustion returns all survivors without partial-enumeration claims",
    }
    examples = (
        "Reference configuration only (counterexample_reference_config): orders bac,bac,cba,cba "
        "select a,b,c; adding abc makes b the strict winner and removes a, violating positive "
        "involvement for a; this is not a claim about custom thresholds or other methods",
        "Reference configuration only: the same profile cannot make a the sole choice by "
        "adding one voter: "
        "all four original voters prefer b over a",
        "Comparison methods have no imported full-ranking theorem for "
        "partial-input/quorum semantics",
    )
    return PropertyCard(
        "preference-card-v1:" + input_digest(config.to_dict()),
        "1.0.0",
        config,
        "experimental",
        (
            invariant,
            tested,
            PropertyClaim(
                "population_alignment",
                "hypothesis",
                "No population alignment or model-effect result supplied",
                assumptions,
                ("docs/pluralistic_governance.md",),
            ),
        ),
        (
            "positive_involvement",
            "bounded_voter_resolvability",
            "complete_social_ranking",
            "unique_winner",
            "universal_strategy_resistance",
        ),
        assumptions,
        ("Deterministic synthetic tests only; independent held-out model performance unavailable",),
        examples,
        ResolutionConfig(),
        (
            "Observed = sufficiently evidenced strict preference or explicit indifference",
            "Incomparable, uncertain, abstaining and missing input do not satisfy observed quorum",
            "Observed denominator = complete declared eligible roster, separately for every pair",
            "Defeat also needs positive raw strict margin and min_strict_support",
        ),
        assumptions[:2]
        + (
            "Unknown or disputed rights, consent, admissibility or authority requires "
            "external review",
            "No diagnostic output or aggregation result grants execution authority",
        ),
        costs[config.method],
        "Initial strict-winner/loser guard; configured method on survivors; inadequate comparisons "
        "remain unresolved; host-approved further deliberation or external resolution follows",
        "Host-authenticated legitimate collective decision owner",
        "Use the round's review_route and existing participatory grievance/appeal workflow; "
        "new evidence, accommodations or roster changes require a new independently reviewed round",
    )
