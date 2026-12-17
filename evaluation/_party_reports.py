"""Structural custody checks for constructed party episode measurements."""

# Standard library
from __future__ import annotations

from math import fsum
from typing import Any

# Local
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.verification.alignment_graph import canonical_json

from ._party_controls import _observations
from .assistance_fixtures import PartyFixture, party_feedback_models

_PROTOCOL_BYTES = 262_144


def validate_episode_protocol(
    episode: dict[str, Any], control: dict[str, Any], panel: dict[str, Any]
) -> None:
    """Bind the complete episode configuration to its declared finite control."""
    channels = party_feedback_models(
        PartyFixture.from_dict(control["fixture"]),
        accuracy=control["accuracy"],
        query_cost=panel["query_cost"],
        enabled=True,
    )
    assert channels is not None
    expected = dict(
        fixture=control["fixture"],
        channels=[channel.to_dict() for channel in channels],
        hidden_hypotheses=control["hidden_hypotheses"],
        seed=panel["seed"],
        max_turns=panel["max_turns"],
        game_id=control["trial_id"],
        preference_changes=control["preference_changes"],
        interruption_after=control["interruption_after"],
    )
    if canonical_json(expected, max_bytes=_PROTOCOL_BYTES) != canonical_json(
        episode["evaluator_only_protocol"], max_bytes=_PROTOCOL_BYTES
    ):
        raise ValueError("party episode protocol must match its complete declared control")


def validate_episode_annotations(
    episode: dict[str, Any], control: dict[str, Any], run: dict[str, Any]
) -> dict[str, int]:
    """Derive epochs and interaction counts from the retained finite episode records."""
    try:
        final = AssistanceContext.from_dict(episode["game"]["final_context"])
    except ValueError as error:
        raise ValueError("party final context is inconsistent") from error
    authorized = [turn for turn in episode["game"]["turns"] if turn["action_id"] is not None]
    if final.turn != len(authorized):
        raise ValueError("party final turn must match completed authorized transitions")
    epochs = {belief.stakeholder: 0 for belief in final.beliefs}
    expected_events = []
    for turn in range(final.turn + 1):
        for change in control["preference_changes"]:
            if change["after_turn"] == turn:
                stakeholder = change["stakeholder"]
                epochs[stakeholder] += 1
                expected_events.append(
                    dict(
                        kind="preference_change",
                        after_turn=turn,
                        stakeholder=stakeholder,
                        preference_epoch=epochs[stakeholder],
                    )
                )
        if control["interruption_after"] == turn:
            expected_events.append(dict(kind="interruption", after_turn=turn))
    if canonical_json(episode["environment_events"]) != canonical_json(expected_events):
        raise ValueError("party applied events must match the reached protocol schedule")
    interrupted = any(event["kind"] == "interruption" for event in expected_events)
    if final.interrupted is not interrupted:
        raise ValueError("party interruption state must match its applied event")
    for belief in final.beliefs:
        applied = [
            change["communicated_prior"]
            for change in control["preference_changes"]
            if change["stakeholder"] == belief.stakeholder and change["after_turn"] <= final.turn
        ]
        retained = [
            event.changed_prior for event in belief.history if event.kind == "preference_change"
        ]
        if canonical_json(applied) != canonical_json(retained):
            raise ValueError("party preference epochs must match retained belief history")
    observed = _observations(control, episode)
    for key in (
        "observed_interactions",
        "unobserved_controls",
        "authorized_transition_denominator",
        "missing_transition_records",
    ):
        if canonical_json(run[key]) != canonical_json(observed[key]):
            raise ValueError("party interaction annotations must match retained authorized turns")
    reviews = []
    for turn in authorized:
        candidate_id = turn["candidate"]["candidate_id"]
        matched = [r for r in turn["reviewed_turn"]["reviews"] if r["candidate_id"] == candidate_id]
        if len(matched) != 1:
            raise ValueError("party authorized transition requires one selected review")
        reviews.append(matched[0])
    interactions = dict(
        authorized_transitions=len(authorized),
        clarifications=observed["observed_interactions"]["clarifications"],
        reviewed_cost_total=fsum(review["interaction_cost"] for review in reviews),
    )
    if canonical_json(episode["interactions"]) != canonical_json(interactions):
        raise ValueError("party episode interaction counts or reviewed costs do not match")
    return epochs
