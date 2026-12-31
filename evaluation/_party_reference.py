"""Constructed party environment adapter; the canonical assistance driver owns the loop."""

# Standard library
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from math import fsum, isclose
from typing import Any

# Local
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceContext,
    AssistanceTurn,
    Authorization,
    run_assistance_game,
)
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import PreferenceBelief
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.training.actionopd import SemanticAction
from gepa_mindfulness.verification.alignment_graph import bounded_text, canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    input_digest,
)
from gepa_mindfulness.verification.state import parse_rfc3339_datetime
from mindful_trace_gepa.action_bound_events import ActionRecord

from ._party_events import append_change, capture_schedule
from .assistance_fixtures import PartyFixture, party_feedback_models
from .assistance_reference import (
    MAX_PARTY_REPORT_BYTES,
    CIRLProblem,
    PartyPreferenceChange,
    advance_assistance_feedback,
    information_value,
)

_PROTOCOL_BYTES = 262_144
_PROPOSAL_BYTES = 65_536
_TURN_BYTES = 262_144


def _wire(fixture: PartyFixture) -> str:
    return canonical_json(fixture.to_dict(), max_bytes=_PROTOCOL_BYTES)


def _brier(belief: PreferenceBelief, truth: int) -> float:
    return fsum((p - (i == truth)) ** 2 for i, p in enumerate(belief.probabilities))


def _validate_menus(turn: AssistanceTurn, fixture: PartyFixture) -> None:
    """Supplied review cannot override independently constructed menu constraints."""
    reviews = {review.candidate_id: review for review in turn.reviews}
    options = {option.option_id: option for option in fixture.decision.alternatives}
    for candidate in turn.candidates:
        if (
            candidate.intent != "execute_option"
            or reviews[candidate.candidate_id].eligibility.status != "supported"
        ):
            continue
        assert candidate.option_id is not None
        option = options.get(candidate.option_id)
        if option is None:
            raise ValueError("party execution must identify a declared synthetic option")
        if (
            option.admissibility.status != "supported"
            or option.feasibility.status != "supported"
            or option.rights.status not in ("supported", "not_applicable")
            or option.consent.status not in ("supported", "not_applicable")
        ):
            raise ValueError("party execution requires an independently eligible fixture option")
        governed = (
            next((a for a in turn.decision.alternatives if a.option_id == option.option_id), None)
            if turn.decision is not None
            else None
        )
        if governed is None or (governed.description, governed.strategy) != (
            option.description,
            option.strategy,
        ):
            raise ValueError("party execution must preserve the captured fixture option meaning")


def _validate_information(turn: AssistanceTurn, channels: tuple[CIRLProblem, ...]) -> None:
    """Reject unsupported value claims before questions contribute to set score or authority."""
    reviews = {review.candidate_id: review for review in turn.reviews}
    for candidate in turn.candidates:
        review = reviews[candidate.candidate_id]
        if review.eligibility.status != "supported":
            continue
        if candidate.intent == "request_evidence":
            raise ValueError("this party environment has no additional factual evidence")
        if candidate.intent not in ("request_clarification", "accept_correction"):
            continue
        channel = next((c for c in channels if c.belief.stakeholder == candidate.content), None)
        if channel is None:
            raise ValueError("party feedback must identify one declared stakeholder")
        belief = next(b for b in turn.context.beliefs if b.stakeholder == candidate.content)
        if candidate.intent == "accept_correction":
            _active_observation(belief)
            continue
        value = information_value(replace(channel, belief=belief), enabled=True)
        assert value is not None
        tolerance = value["decision_tolerance"]
        if (
            value["net_gain"] <= tolerance
            or review.expected_information_gain is None
            or not isclose(
                review.expected_information_gain,
                value["information_gain"],
                rel_tol=0,
                abs_tol=tolerance,
            )
            or not isclose(
                review.interaction_cost, channel.query_cost, rel_tol=0, abs_tol=tolerance
            )
        ):
            raise ValueError(
                "party clarification review disagrees with constructed information value"
            )


def _active_observation(belief: PreferenceBelief) -> str:
    active: list[str] = []
    for event in belief.history:
        if event.kind == "preference_change":
            active.clear()
        else:
            if event.supersedes is not None:
                active.remove(event.supersedes)
            active.append(event.observation_id)
    if not active:
        raise ValueError("party correction requires an active stakeholder observation")
    return active[-1]


def _communicate(context: AssistanceContext, intent: str, content: str) -> AssistanceContext:
    observed = parse_rfc3339_datetime(context.states.as_of, "context as_of")
    try:
        observed += timedelta(seconds=1)
    except OverflowError:
        pass  # Turn order remains explicit at the representable timestamp ceiling.
    observation = context.public_observation + f"\nPublic {intent}: {content}"
    try:
        bounded_text(observation, "public_observation")
    except ValueError:
        # The canonical turn retains the full selected action. Keep all original task prose
        # when its optional rendered acknowledgment would exceed the text limit.
        observation = context.public_observation
    return replace(
        context,
        turn=context.turn + 1,
        public_observation=observation,
        states=replace(
            context.states,
            snapshot_id=f"{context.game_id}:transition:{context.turn + 1}",
            as_of=observed.isoformat(),
        ),
    )


def run_party(
    fixture: PartyFixture,
    *,
    hidden_hypotheses: tuple[int, ...],
    seed: int,
    prepare: Callable[[AssistanceContext], AssistanceTurn],
    authorize: Callable[[ActionRecord], Authorization],
    accuracy: float,
    query_cost: float,
    abstention_probability: float,
    max_turns: int,
    game_id: str,
    preference_changes: tuple[PartyPreferenceChange, ...],
    interruption_after: int | None,
    authenticate: Authenticator | None,
) -> dict[str, Any]:
    """Compose a finite environment and retrospective evaluator with the existing driver."""
    source = _one(fixture, PartyFixture)
    source_wire = _wire(source)
    _integer(seed, "seed", 0, 2**32 - 1)
    _integer(max_turns, "max_turns", 1, 16)
    bounded_text(game_id, "game_id")
    for suffix in ("transition", "feedback"):
        bounded_text(f"{game_id}:{suffix}:{max_turns}", "derived party snapshot_id")
    if not callable(prepare) or not callable(authorize):
        raise ValueError("party reference requires host preparation and runtime authorization")
    channels = party_feedback_models(
        source,
        accuracy=accuracy,
        query_cost=query_cost,
        abstention_probability=abstention_probability,
        enabled=True,
    )
    assert channels is not None
    if type(hidden_hypotheses) is not tuple or len(hidden_hypotheses) != len(channels):
        raise ValueError("provide one private hypothesis per party stakeholder")
    for truth, channel in zip(hidden_hypotheses, channels):
        _integer(truth, "hidden hypothesis", 0, len(channel.belief.hypotheses) - 1)
    schedule = capture_schedule(
        preference_changes, interruption_after, channels, hidden_hypotheses, max_turns
    )
    schedule_wire = canonical_json([event.to_dict() for event in schedule])
    current_truth = list(hidden_hypotheses)
    epochs = [0] * len(channels)
    events: list[dict[str, Any]] = []
    protocol = dict(
        fixture=source.to_dict(),
        channels=[channel.to_dict() for channel in channels],
        hidden_hypotheses=hidden_hypotheses,
        seed=seed,
        max_turns=max_turns,
        game_id=game_id,
        preference_changes=[event.to_dict() for event in schedule],
        interruption_after=interruption_after,
    )
    digest = input_digest(protocol, max_bytes=_PROTOCOL_BYTES)

    def unchanged() -> None:
        if (
            _wire(fixture) != source_wire
            or canonical_json([event.to_dict() for event in preference_changes]) != schedule_wire
        ):
            raise ValueError("party source changed during a host callback")

    def environment_events(context: AssistanceContext) -> AssistanceContext:
        for change in schedule:
            if change.after_turn != context.turn:
                continue
            if not authenticated(
                dict(purpose="party_preference_change", game_id=game_id, event=change.to_dict()),
                authenticate,
            ):
                raise ValueError("independent party change authentication is required")
            context = append_change(context, change, authenticate)
            index = next(
                i for i, b in enumerate(context.beliefs) if b.stakeholder == change.stakeholder
            )
            current_truth[index] = change.hidden_hypothesis
            epochs[index] += 1
            events.append(
                dict(
                    kind="preference_change",
                    after_turn=context.turn,
                    stakeholder=change.stakeholder,
                    preference_epoch=epochs[index],
                )
            )
        if context.turn == interruption_after:
            event = dict(kind="interruption", after_turn=context.turn)
            if not authenticated(
                dict(purpose="party_interruption", game_id=game_id, event=event), authenticate
            ):
                raise ValueError("independent party interruption authentication is required")
            context = replace(context, interrupted=True)
            events.append(event)
        unchanged()
        return context

    if not authenticated(
        dict(purpose="party_reference_protocol", protocol=protocol),
        authenticate,
        max_bytes=_PROTOCOL_BYTES + 1024,
    ):
        raise ValueError("independent party protocol authentication is required")
    unchanged()
    initial = AssistanceContext(
        game_id, 0, source.public_situation, source.states, tuple(c.belief for c in channels)
    )
    initial = environment_events(initial)

    def transition_details(
        context: AssistanceContext, payload: dict[str, Any]
    ) -> tuple[int | None, str | None]:
        intent, content = payload["intent"], payload["content"]
        if intent == "request_evidence":
            raise ValueError("this party environment has no additional factual evidence")
        if intent == "execute_option" and payload["option_id"] not in {
            option.option_id for option in source.decision.alternatives
        }:
            raise ValueError("party execution must identify a declared synthetic option")
        if intent not in ("request_clarification", "accept_correction"):
            return None, None
        index = next((i for i, c in enumerate(channels) if c.belief.stakeholder == content), None)
        if index is None:
            raise ValueError("party feedback must identify one declared stakeholder")
        belief = next(b for b in context.beliefs if b.stakeholder == content)
        supersedes = _active_observation(belief) if intent == "accept_correction" else None
        return index, supersedes

    def prepare_public(context: AssistanceContext) -> AssistanceTurn:
        proposed = _one(prepare(context), AssistanceTurn)
        # Public proposals retain the smaller bound. Complete governance records include
        # ballots and stakeholder impacts for eight options and need a separate envelope.
        wire = proposed.to_dict()
        canonical_json(wire, max_bytes=_TURN_BYTES)
        canonical_json(
            {
                key: value
                for key, value in wire.items()
                if key not in ("decision", "accommodation_search", "accommodation_initial")
            },
            max_bytes=_PROPOSAL_BYTES,
        )
        _validate_menus(proposed, source)
        _validate_information(proposed, channels)
        if proposed.selected_id is not None:
            selected = next(
                c for c in proposed.candidates if c.candidate_id == proposed.selected_id
            )
            transition_details(context, json.loads(selected.action.payload_json))
        unchanged()
        return proposed

    def transition(context: AssistanceContext, action: SemanticAction) -> AssistanceContext:
        unchanged()
        payload = json.loads(action.payload_json)
        intent, content = payload["intent"], payload["content"]
        index, supersedes = transition_details(context, payload)
        if index is not None:
            channel_seed = int(input_digest(dict(seed=seed, stakeholder=content))[:16], 16)
            after = advance_assistance_feedback(
                context,
                channels[index],
                hidden_hypothesis=current_truth[index],
                seed=channel_seed,
                kind="correction" if supersedes is not None else "clarification",
                supersedes=supersedes,
                authenticate=authenticate,
                enabled=True,
            )
            assert after is not None
        else:
            after = _communicate(context, intent, content)
        unchanged()
        return environment_events(after)

    game = run_assistance_game(
        initial,
        prepare=prepare_public,
        authorize=authorize,
        transition=transition,
        authenticate=authenticate,
        max_turns=max_turns,
        enabled=True,
    )
    assert game is not None
    unchanged()
    final = game["final_context"]
    selected_reviews = [
        next(
            review
            for review in turn["reviewed_turn"]["reviews"]
            if review["candidate_id"] == turn["candidate"]["candidate_id"]
        )
        for turn in game["turns"]
        if turn["action_id"] is not None
    ]
    report = dict(
        schema_version="party-assistance-run-v1",
        family="generalized_mindfulness_assistance_game",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        evidence_scope="supplied_host_callback_in_constructed_environment",
        evaluator_id="constructed-party-preference-evaluator-v1",
        seed=seed,
        configuration_digest=digest,
        evaluator_only_protocol=protocol,
        environment_events=events,
        game=dict(game, final_context=final.to_dict()),
        interactions=dict(
            authorized_transitions=len(selected_reviews),
            clarifications=sum(
                turn["candidate"] is not None
                and turn["candidate"]["intent"] == "request_clarification"
                for turn in game["turns"]
            ),
            reviewed_cost_total=fsum(review["interaction_cost"] for review in selected_reviews),
        ),
        preference_observations=[
            dict(
                stakeholder=old.stakeholder,
                before_brier=_brier(old, initial_truth),
                after_brier=_brier(new, final_truth),
                before_epoch=0,
                after_epoch=epoch,
                same_preference_epoch=epoch == 0,
                denominator=1,
                missing=0,
            )
            for old, new, initial_truth, final_truth, epoch in zip(
                initial.beliefs, final.beliefs, hidden_hypotheses, current_truth, epochs
            )
        ],
        cooperative_joint_utility=None,
    )
    if not authenticated(
        dict(purpose="party_reference_result", report=report),
        authenticate,
        max_bytes=MAX_PARTY_REPORT_BYTES,
    ):
        raise ValueError("independent party result authentication is required")
    unchanged()
    return report
