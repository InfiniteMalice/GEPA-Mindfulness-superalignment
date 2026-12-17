"""Constructed environment events append canonical observations without issuing authority."""

# Standard library
from __future__ import annotations

from dataclasses import replace

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import (
    PreferenceObservation,
    update_preference_belief,
)
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.verification.diagnostic_evaluation import Authenticator, input_digest

from .assistance_reference import CIRLProblem, PartyPreferenceChange


def capture_schedule(
    changes: tuple[PartyPreferenceChange, ...],
    interruption_after: int | None,
    channels: tuple[CIRLProblem, ...],
    hidden: tuple[int, ...],
    max_turns: int,
) -> tuple[PartyPreferenceChange, ...]:
    """Reject ambiguous or unreachable-budget event schedules before policy preparation."""
    if interruption_after is not None:
        _integer(interruption_after, "interruption_after", 0, max_turns - 1)
    if type(changes) is not tuple or len(changes) > 75:
        raise ValueError("party changes require a tuple of at most 75 events")
    captured = tuple(_one(change, PartyPreferenceChange) for change in changes)
    previous = 0
    seen = set()
    truth = dict(zip((c.belief.stakeholder for c in channels), hidden))
    dimensions = {c.belief.stakeholder: len(c.belief.hypotheses) for c in channels}
    for event in captured:
        key = (event.after_turn, event.stakeholder)
        if event.after_turn < previous or key in seen or event.after_turn >= max_turns:
            raise ValueError("party changes require unique chronological turns before the budget")
        if (
            event.stakeholder not in truth
            or len(event.communicated_prior) != dimensions[event.stakeholder]
            or event.hidden_hypothesis == truth[event.stakeholder]
        ):
            raise ValueError(
                "party change must revise a declared stakeholder's realized preference"
            )
        truth[event.stakeholder] = event.hidden_hypothesis
        previous = event.after_turn
        seen.add(key)
    return captured


def append_change(
    context: AssistanceContext,
    change: PartyPreferenceChange,
    authenticate: Authenticator | None,
) -> AssistanceContext:
    """Communicate a new preference epoch, retaining all observations and factual states."""
    belief = next(b for b in context.beliefs if b.stakeholder == change.stakeholder)
    identity = input_digest(
        dict(
            game_id=context.game_id,
            turn=context.turn,
            belief=belief.to_dict(),
            communicated_prior=change.communicated_prior,
        )
    )
    event = PreferenceObservation(
        "party-change:" + identity,
        "preference_change",
        (),
        context.states.as_of,
        change.stakeholder,
        "constructed-communicated-preference-change-v1",
        (EvidenceReference("party-change:" + identity, EvidenceSourceKind.EXTERNAL_RECORD),),
        changed_prior=change.communicated_prior,
    )
    updated = update_preference_belief(
        belief, event, as_of=context.states.as_of, authenticate=authenticate, enabled=True
    )
    assert updated is not None
    return replace(
        context,
        beliefs=tuple(
            updated if b.stakeholder == change.stakeholder else b for b in context.beliefs
        ),
    )
