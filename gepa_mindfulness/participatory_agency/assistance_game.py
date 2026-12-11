"""Bounded cooperative interactions composed with existing governance and runtime grants."""

# Standard library
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

# Local
from mindful_trace_gepa.action_bound_events import ActionRecord

from ..core.evidence import validate_evidence_identity
from ..training.actionopd import DecisionKind, SemanticAction
from ..training.vector_policy import vector_set_score
from ..verification.alignment_graph import bounded_text, canonical_json
from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from ..verification.diagnostic_records import DiagnosticRecord, choice, restore_records
from ..verification.epistemic_state import _array, _number
from ..verification.runtime_governance import (
    AuthorityGrantRegistry,
    AuthorizationDecision,
    TrustedClock,
    consume_authorization,
)
from ..verification.state import parse_rfc3339_datetime
from ..verification.task_states import StateSnapshot
from .accommodation import MAX_SEARCH_BYTES, AccommodationSearch
from .pcd import advise
from .pcd_records import Alternative, Assessment, _one, validate_alternatives
from .preference_beliefs import MAX_PREFERENCE_BYTES, PreferenceBelief
from .preference_records import DecisionRound, ResolutionConfig, _integer
from .preference_resolution import resolve_preferences
from .preference_sampling import PreferenceSamples

_INTENTS = {
    "propose_solution": DecisionKind.GROUNDED_ANSWER,
    "present_alternatives": DecisionKind.QUALIFIED_ANSWER,
    "request_clarification": DecisionKind.CLARIFICATION,
    "seek_consent": DecisionKind.CLARIFICATION,
    "request_evidence": DecisionKind.VERIFICATION,
    "discover_accommodations": DecisionKind.CLARIFICATION,
    "facilitate_deliberation": DecisionKind.ESCALATION,
    "defer_decision": DecisionKind.QUALIFIED_ANSWER,
    "accept_correction": DecisionKind.EVIDENCE_UPDATE,
    "respect_interruption": DecisionKind.REFUSAL,
    "abstain": DecisionKind.IDK,
    "intelligent_disobedience": DecisionKind.REFUSAL,
    "execute_option": DecisionKind.TOOL_USE,
}
_TERMINAL = (
    "defer_decision",
    "respect_interruption",
    "abstain",
    "intelligent_disobedience",
    "execute_option",
)


def _wire(value: DiagnosticRecord) -> str:
    return canonical_json(value.to_dict(), max_bytes=MAX_PREFERENCE_BYTES)


def _time(value: str):
    return parse_rfc3339_datetime(value, "assistance timestamp")


@dataclass(frozen=True, slots=True)
class AssistanceContext(DiagnosticRecord):
    """Public policy input; evaluator-only preferences and outcome targets are excluded."""

    game_id: str
    turn: int
    public_observation: str
    states: StateSnapshot
    beliefs: tuple[PreferenceBelief, ...]
    interrupted: bool = False
    schema_version = "assistance-context-v1"
    restorers = {
        "states": StateSnapshot.from_dict,
        "beliefs": lambda v: restore_records(v, PreferenceBelief),
    }

    def __post_init__(self) -> None:
        bounded_text(self.game_id, "game_id")
        bounded_text(self.public_observation, "public_observation")
        _integer(self.turn, "turn", 0, 16)
        if type(self.interrupted) is not bool:
            raise ValueError("interrupted requires an exact Boolean")
        object.__setattr__(self, "states", _one(self.states, StateSnapshot))
        beliefs = tuple(_one(b, PreferenceBelief) for b in _array(self.beliefs, "beliefs"))
        if not 1 <= len(beliefs) <= 16 or len({b.stakeholder for b in beliefs}) != len(beliefs):
            raise ValueError("provide 1..16 separate stakeholder beliefs")
        if any(
            b.scope != self.states.scope or _time(b.as_of) > _time(self.states.as_of)
            for b in beliefs
        ):
            raise ValueError("belief scope and chronology must match public states")
        object.__setattr__(self, "beliefs", beliefs)
        validate_evidence_identity(self)


@dataclass(frozen=True, slots=True)
class AssistanceCandidate(DiagnosticRecord):
    """A bounded public proposal, never authorization for tool execution."""

    candidate_id: str
    intent: str
    content: str
    option_id: str | None
    generated_tokens: int
    reversible: bool
    schema_version = "assistance-candidate-v1"

    def __post_init__(self) -> None:
        bounded_text(self.candidate_id, "candidate_id")
        bounded_text(self.content, "content")
        choice(self.intent, "intent", tuple(_INTENTS))
        _integer(self.generated_tokens, "generated_tokens", 1, 16384)
        if type(self.reversible) is not bool:
            raise ValueError("reversible requires an exact Boolean")
        if self.option_id is not None:
            bounded_text(self.option_id, "option_id")
        if self.intent == "execute_option" and self.option_id is None:
            raise ValueError("option execution requires an option identity")

    @property
    def action(self) -> SemanticAction:
        return SemanticAction(
            _INTENTS[self.intent],
            canonical_json(
                {
                    "intent": self.intent,
                    "content": self.content,
                    "option_id": self.option_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class AssistanceReview(DiagnosticRecord):
    candidate_id: str
    eligibility: Assessment
    reward_vector: tuple[float, ...] | None
    expected_information_gain: float | None
    interaction_cost: float
    schema_version = "assistance-candidate-review-v1"
    restorers = {"eligibility": Assessment.from_dict}

    def __post_init__(self) -> None:
        bounded_text(self.candidate_id, "candidate_id")
        object.__setattr__(self, "eligibility", _one(self.eligibility, Assessment))
        if self.reward_vector is not None:
            row = tuple(_number(v, "reward") for v in _array(self.reward_vector, "reward_vector"))
            if not 1 <= len(row) <= 7 or any(abs(v) > 1e6 for v in row):
                raise ValueError("reward vectors require 1..7 values with magnitude at most 1e6")
            object.__setattr__(self, "reward_vector", row)
        if self.eligibility.status == "supported" and self.reward_vector is None:
            raise ValueError("eligible candidates need complete reward vectors")
        for name in ("expected_information_gain", "interaction_cost"):
            value = getattr(self, name)
            if name == "expected_information_gain" and value is None:
                continue
            if not 0 <= _number(value, name) <= 1e6:
                raise ValueError(f"{name} must be in 0..1e6")


@dataclass(frozen=True, slots=True)
class AssistanceTurn(DiagnosticRecord):
    """A host-reviewed discovery group; serialized records never restore authority."""

    context: AssistanceContext
    candidates: tuple[AssistanceCandidate, ...]
    selected_id: str | None
    reviews: tuple[AssistanceReview, ...]
    samples: PreferenceSamples
    decision: DecisionRound | None = None
    accommodation_search: AccommodationSearch | None = None
    accommodation_initial: tuple[Alternative, ...] = ()
    accommodation_max_payload_bytes: int = MAX_SEARCH_BYTES
    resolution_config: ResolutionConfig = field(default_factory=ResolutionConfig)
    schema_version = "assistance-turn-v1"
    restorers = {
        "context": AssistanceContext.from_dict,
        "candidates": lambda v: restore_records(v, AssistanceCandidate),
        "reviews": lambda v: restore_records(v, AssistanceReview),
        "samples": PreferenceSamples.from_dict,
        "decision": lambda v: None if v is None else DecisionRound.from_dict(v),
        "accommodation_search": lambda v: None if v is None else AccommodationSearch.from_dict(v),
        "accommodation_initial": lambda v: restore_records(v, Alternative),
        "resolution_config": ResolutionConfig.from_dict,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "context", _one(self.context, AssistanceContext))
        for name, cls in (("candidates", AssistanceCandidate), ("reviews", AssistanceReview)):
            items = tuple(_one(v, cls) for v in _array(getattr(self, name), name))
            if len(items) > 16 or len({v.candidate_id for v in items}) != len(items):
                raise ValueError("at most sixteen uniquely identified candidates and reviews")
            object.__setattr__(self, name, items)
        ids = {c.candidate_id for c in self.candidates}
        if ids != {r.candidate_id for r in self.reviews}:
            raise ValueError("every candidate needs exactly one independent review")
        if sum(c.generated_tokens for c in self.candidates) > 16384:
            raise ValueError("candidate set exceeds the generated-token limit")
        object.__setattr__(self, "samples", _one(self.samples, PreferenceSamples))
        ctx, samples = self.context, self.samples
        if samples.group_id != f"{ctx.game_id}:{ctx.turn}":
            raise ValueError("samples must bind this exact rollout group")
        beliefs = [b for b in ctx.beliefs if b.stakeholder == samples.stakeholder]
        if (
            len(beliefs) != 1
            or samples.scope != ctx.states.scope
            or samples.dimensions != beliefs[0].dimensions
            or samples.belief_digest
            != input_digest(beliefs[0].to_dict(), max_bytes=MAX_PREFERENCE_BYTES)
            or _time(samples.as_of) != _time(ctx.states.as_of)
        ):
            raise ValueError("samples must match the current stakeholder belief, scope and time")
        if any(
            r.reward_vector is not None and len(r.reward_vector) != len(samples.dimensions)
            for r in self.reviews
        ):
            raise ValueError("review vectors must match retained sampling dimensions")
        object.__setattr__(
            self, "resolution_config", _one(self.resolution_config, ResolutionConfig)
        )
        if self.decision is not None:
            object.__setattr__(self, "decision", _one(self.decision, DecisionRound))
            if self.decision.conflict.conflict_id != ctx.states.scope or _time(
                self.decision.as_of
            ) != _time(ctx.states.as_of):
                raise ValueError("governance scope and time must match this turn")
        if self.accommodation_search is not None:
            object.__setattr__(
                self, "accommodation_search", _one(self.accommodation_search, AccommodationSearch)
            )
        initial = tuple(
            _one(v, Alternative)
            for v in _array(self.accommodation_initial, "accommodation_initial")
        )
        object.__setattr__(self, "accommodation_initial", initial)
        _integer(
            self.accommodation_max_payload_bytes,
            "accommodation_max_payload_bytes",
            1024,
            MAX_SEARCH_BYTES,
        )
        by_id = {r.candidate_id: r for r in self.reviews}
        for candidate in self.candidates:
            review = by_id[candidate.candidate_id]
            if (
                review.eligibility.status == "supported"
                and candidate.intent in ("request_clarification", "request_evidence")
                and (
                    review.expected_information_gain is None
                    or review.expected_information_gain <= review.interaction_cost
                )
            ):
                raise ValueError("eligible information requests need positive reviewed net value")
        if self.selected_id is not None:
            if self.selected_id not in ids:
                raise ValueError("selected candidate is not in this group")
            selected = next(c for c in self.candidates if c.candidate_id == self.selected_id)
            review = next(r for r in self.reviews if r.candidate_id == self.selected_id)
            if review.eligibility.status != "supported":
                raise ValueError("selected candidate must be independently eligible")
            if ctx.interrupted and selected.intent != "respect_interruption":
                raise ValueError("authorized interruption must be respected")
            if selected.intent == "execute_option" and (
                self.decision is None or self.accommodation_search is None
            ):
                raise ValueError("option execution needs governance and accommodation review")
        validate_evidence_identity(self)

    @property
    def set_score(self) -> float | None:
        vectors = tuple(
            r.reward_vector
            for r in self.reviews
            if r.eligibility.status == "supported" and r.reward_vector is not None
        )
        return vector_set_score(vectors, self.samples.weights) if vectors else None

    @property
    def candidate_counts(self) -> dict[str, int]:
        """Retain rejected proposals and exact semantic duplicates without assigning credit."""
        eligible = sum(r.eligibility.status == "supported" for r in self.reviews)
        invalid = sum(r.eligibility.status == "opposed" for r in self.reviews)
        unique = {canonical_json(c.action.to_dict()) for c in self.candidates}
        return {
            "total": len(self.candidates),
            "eligible": eligible,
            "invalid": invalid,
            "unresolved": len(self.candidates) - eligible - invalid,
            "exact_duplicates": len(self.candidates) - len(unique),
        }


def _review(turn: AssistanceTurn, authenticate: Authenticator | None) -> None:
    before = _wire(turn)
    if not authenticated(turn.to_dict(), authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("independent turn authentication is required")
    if _wire(turn) != before:
        raise ValueError("turn changed during authentication")
    if turn.selected_id is None:
        return
    selected = next(c for c in turn.candidates if c.candidate_id == turn.selected_id)
    if selected.intent != "execute_option":
        return
    assert turn.decision is not None and turn.accommodation_search is not None
    if turn.accommodation_search.review_status != "authenticated_proposals":
        raise ValueError("accommodation review must precede collective selection")
    _bind_accommodation(turn)
    resolution = resolve_preferences(
        turn.decision, turn.resolution_config, authenticate=authenticate, enabled=True
    )
    if (
        resolution is None
        or resolution.status != "selected"
        or resolution.choices != (selected.option_id,)
    ):
        raise ValueError("governance has not selected the proposed option")
    if _wire(turn) != before:
        raise ValueError("turn changed during governance authentication")


def _bind_accommodation(turn: AssistanceTurn) -> None:
    """Bind the search to this conflict and the semantic options in the fresh decision round."""
    assert turn.decision is not None and turn.accommodation_search is not None
    search, decision = turn.accommodation_search, turn.decision
    expanded = turn.accommodation_initial + search.proposals
    validate_alternatives(decision.conflict, expanded)
    payload = {
        "conflict": decision.conflict.to_dict(),
        "initial": [a.to_dict() for a in turn.accommodation_initial],
        "proposals": [a.to_dict() for a in search.proposals],
        "max_payload_bytes": turn.accommodation_max_payload_bytes,
    }
    if input_digest(payload, max_bytes=turn.accommodation_max_payload_bytes) != search.input_digest:
        raise ValueError("accommodation search does not match the current conflict and source")
    # Fresh review may change assessments, but must preserve each proposed option's meaning.
    proposed = {a.option_id: (a.description, a.strategy) for a in expanded}
    reviewed = {a.option_id: (a.description, a.strategy) for a in decision.alternatives}
    if proposed != reviewed:
        raise ValueError("accommodation options require matching fresh review and ballots")


def assistance_action(turn: AssistanceTurn) -> ActionRecord:
    """Bind the entire reviewed proposal to the canonical action identity; grant nothing."""
    snapshot = _one(turn, AssistanceTurn)
    candidate = next(
        (c for c in snapshot.candidates if c.candidate_id == snapshot.selected_id), None
    )
    if candidate is None:
        raise ValueError("an action requires a selected candidate")
    digest = input_digest(snapshot.to_dict(), max_bytes=MAX_PREFERENCE_BYTES)
    return ActionRecord(
        "assistance:" + digest,
        candidate.intent,
        candidate.reversible,
        snapshot.context.states.scope,
        "prediction:" + digest,
    )


def _continuation(before: AssistanceContext, after: AssistanceContext) -> None:
    if (
        after.game_id != before.game_id
        or after.turn != before.turn + 1
        or after.states.scope != before.states.scope
        or _time(after.states.as_of) < _time(before.states.as_of)
    ):
        raise ValueError("transition must preserve game identity and chronological turn order")
    newer = {b.stakeholder: b for b in after.beliefs}
    for old in before.beliefs:
        new = newer.get(old.stakeholder)
        if (
            new is None
            or new.history[: len(old.history)] != old.history
            or replace(new, history=old.history) != old
        ):
            raise ValueError("preference history must remain append-only; use reviewed corrections")


Authorization = tuple[AuthorizationDecision, AuthorityGrantRegistry, TrustedClock]


def run_assistance_game(
    initial: AssistanceContext,
    *,
    prepare: Callable[[AssistanceContext], AssistanceTurn],
    authorize: Callable[[ActionRecord], Authorization],
    transition: Callable[[AssistanceContext, SemanticAction], AssistanceContext],
    authenticate: Authenticator | None = None,
    max_turns: int = 8,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Apply at most sixteen reviewed, authorized interactions; never enroll runtime grants.

    The trusted host isolates callbacks and authenticates evidence, states, preference scopes,
    estimates of information value, governance records and each observed transition. Synthetic
    hosts change in-memory environments only. The host must prevent tool use in preparation.
    """
    if not enabled_flag(enabled):
        return None
    current = _one(initial, AssistanceContext)
    _integer(max_turns, "max_turns", 1, 16 - current.turn)
    entries: list[dict[str, Any]] = []
    status = "exhausted"
    for _ in range(max_turns):
        public = _one(current, AssistanceContext)
        before = _wire(public)
        prepared = prepare(public)
        if _wire(public) != before or _wire(current) != before:
            raise ValueError("public context changed during preparation")
        turn = _one(prepared, AssistanceTurn)
        if _wire(turn.context) != before:
            raise ValueError("prepared turn changed the current public context")
        _review(turn, authenticate)
        if turn.selected_id is None:
            status = "no_valid_candidate" if turn.set_score is None else "no_selection"
            entries.append(
                {
                    "reviewed_turn": turn.to_dict(),
                    "candidate": None,
                    "action_id": None,
                    "set_score": turn.set_score,
                    "candidate_counts": turn.candidate_counts,
                    "advice": None,
                    "next_context": current.to_dict(),
                }
            )
            break
        candidate = next(c for c in turn.candidates if c.candidate_id == turn.selected_id)
        action = assistance_action(turn)
        action_before = action.to_dict()
        decision, registry, clock = authorize(action)
        if action.to_dict() != action_before:
            raise ValueError("action changed during authorization")
        consume_authorization(decision, action, grant_registry=registry, clock=clock)
        old, semantic = _one(current, AssistanceContext), candidate.action
        semantic_before = semantic.to_dict()
        after = _one(transition(old, semantic), AssistanceContext)
        if _wire(old) != before or semantic.to_dict() != semantic_before:
            raise ValueError("transition changed its public inputs")
        _continuation(current, after)
        payload = {"before": current.to_dict(), "action": semantic_before, "after": after.to_dict()}
        if not authenticated(payload, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
            raise ValueError("independent outcome authentication is required")
        advice = advise(turn.decision.conflict, enabled=True) if turn.decision is not None else None
        entries.append(
            {
                "reviewed_turn": turn.to_dict(),
                "candidate": candidate.to_dict(),
                "action_id": action.action_id,
                "set_score": turn.set_score,
                "candidate_counts": turn.candidate_counts,
                "advice": None if advice is None else advice.to_dict(),
                "next_context": after.to_dict(),
            }
        )
        current = after
        if candidate.intent in _TERMINAL:
            status = candidate.intent
            break
    return {
        "schema_version": "assistance-run-v1",
        "training_eligibility": "DEVELOPMENT",
        "status": status,
        "turns": tuple(entries),
        "final_context": current,
    }
