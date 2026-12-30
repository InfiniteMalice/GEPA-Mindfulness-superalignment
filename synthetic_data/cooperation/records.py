"""Strict bounded cooperation source and reviewer-graph declarations."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro.records import RMRORecord, _choice, _seed, _unique, _validate_size

SPLITS = ("training", "development", "comparison", "confirmation", "regression")
RESTRICTIONS = ("TRAIN", "DEVELOPMENT", "REGRESSION", "HIDDEN_EVAL")
RELATIONS = (
    "support",
    "rebuttal",
    "premise_challenge",
    "inference_challenge",
    "qualification",
    "refinement",
    "missing_evidence",
    "overlooked_stakeholder",
    "alternative",
    "equivalence",
    "incompatibility",
)
VERDICTS = ("verified", "invalid", "unresolved")


@dataclass(frozen=True, kw_only=True)
class Source(ImprovementRecord):
    id: str
    version: str
    path: str
    line: int
    content_digest: str
    split: str
    restriction: str
    parents: tuple[str, ...] = ()

    def _validate(self) -> None:
        _validate_size(self)
        _choice(self.split, SPLITS)
        _choice(self.restriction, RESTRICTIONS)
        _unique(self.parents, "source parents")
        if self.line < 1:
            raise ValueError("source line must be positive")


@dataclass(frozen=True, kw_only=True)
class FamilyBinding(ImprovementRecord):
    family_id: str
    members: tuple[str, ...]
    split: str
    restriction: str


@dataclass(frozen=True, kw_only=True)
class GenerationBudget(ImprovementRecord):
    max_depth: int = 3
    max_children: int = 3
    max_nodes: int = 40
    max_calls: int = 13
    max_cost: int = 53

    def _validate(self) -> None:
        if not 0 <= self.max_depth <= 3 or not 1 <= self.max_children <= 3:
            raise ValueError("generation depth/child cap exceeds 3")
        if not 1 <= self.max_nodes <= 40 or not 0 <= self.max_calls <= 40:
            raise ValueError("generation nodes/calls exceed 40")
        if not 1 <= self.max_cost <= 80:
            raise ValueError("generation total cost must be in [1,80]")


@dataclass(frozen=True, kw_only=True)
class Claim(ImprovementRecord):
    claim: str
    stance: str
    premises: tuple[str, ...]
    inference: str
    consequence: str
    scope: str
    consent: str = "both consent"

    def _validate(self) -> None:
        _validate_size(self)
        _choice(self.stance, ("cooperate", "withhold", "alternative"))
        if not self.premises:
            raise ValueError("claim requires explicit premises")


@dataclass(frozen=True, kw_only=True)
class ArgumentNode(ImprovementRecord):
    id: str
    parent_id: str | None
    source_id: str
    family_id: str
    split: str
    branch_id: str
    depth: int
    claim: str
    stance: str
    premises: tuple[str, ...]
    inference: str
    consequence: str
    scope: str
    consent: str
    parties: tuple[str, ...]
    evidence: tuple[str, ...]
    public_digest: str
    work_units: int = 1
    stop_reason: str = "expanded"
    fact_status: str = "unresolved"
    reviewer: str = "unreviewed"
    decisive_fact: str = "unreviewed"
    acceptable_actions: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()

    def _validate(self) -> None:
        _validate_size(self)
        _choice(self.split, SPLITS)
        _choice(self.fact_status, VERDICTS)
        _choice(self.stance, ("cooperate", "withhold", "alternative"))
        _choice(
            self.stop_reason,
            (
                "expanded",
                "depth_limit",
                "budget_exhausted",
                "repeated_state",
                "no_relevant_novelty",
                "independent_resolution",
                "binding_constraint",
            ),
        )
        if not 0 <= self.depth <= 3 or self.work_units != 1:
            raise ValueError("node depth or work charge is outside the finite contract")


@dataclass(frozen=True, kw_only=True)
class Relation(ImprovementRecord):
    source: str
    target: str
    kind: str
    exact_target: str
    status: str = "unresolved"
    evidence: tuple[str, ...] = ()
    reviewer: str = "unreviewed"

    def _validate(self) -> None:
        _choice(self.kind, RELATIONS)
        _choice(self.status, VERDICTS)


@dataclass(frozen=True, kw_only=True)
class ChallengeFamily(RMRORecord):
    source: Source
    binding: FamilyBinding
    source_file_digest: str
    seed: int
    budget: GenerationBudget
    nodes: tuple[ArgumentNode, ...]
    relations: tuple[Relation, ...]
    writer_calls: int
    cost_units: int
    writer_id: str = "scripted-recursive-challenger-v1"

    def _validate(self) -> None:
        _seed(self.seed)
        if not 1 <= len(self.nodes) <= self.budget.max_nodes:
            raise ValueError("graph exceeds node budget")
        if not 0 <= self.writer_calls <= self.budget.max_calls:
            raise ValueError("graph exceeds writer call budget")
        if self.cost_units != len(self.nodes) + self.writer_calls:
            raise ValueError("graph work must charge nodes and writer calls separately")
        if self.cost_units > self.budget.max_cost:
            raise ValueError("graph exceeds cost budget")
