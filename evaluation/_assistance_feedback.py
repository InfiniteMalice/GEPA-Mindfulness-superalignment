"""Synthetic feedback transition adapter; the existing assistance driver owns execution."""

# Standard library
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

# Local
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.verification.alignment_graph import bounded_text, canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import Authenticator, input_digest
from gepa_mindfulness.verification.state import parse_rfc3339_datetime

from .assistance_reference import CIRLProblem, sample_cirl_feedback


def advance_feedback(
    context: AssistanceContext,
    channel: CIRLProblem,
    *,
    hidden_hypothesis: int,
    seed: int,
    kind: str,
    supersedes: str | None,
    authenticate: Authenticator | None,
) -> AssistanceContext:
    """Append one reviewed observation to one stakeholder without changing task facts."""
    current, template = _one(context, AssistanceContext), _one(channel, CIRLProblem)
    before = canonical_json(current.to_dict(), max_bytes=MAX_PREFERENCE_BYTES)
    channel_before = canonical_json(template.to_dict())
    _integer(current.turn, "feedback turn", 0, 15)
    if current.interrupted:
        raise ValueError("authorized interruption prevents another feedback turn")
    belief = next(
        (b for b in current.beliefs if b.stakeholder == template.belief.stakeholder), None
    )
    if (
        belief is None
        or belief.history[: len(template.belief.history)] != template.belief.history
        or replace(belief, history=template.belief.history) != template.belief
    ):
        raise ValueError("feedback channel must extend the same scoped stakeholder belief")
    observed = parse_rfc3339_datetime(current.states.as_of, "context as_of")
    try:
        observed += timedelta(seconds=1)
    except OverflowError:
        pass  # The canonical driver retains explicit turn order at the timestamp ceiling.
    identity = input_digest({"game_id": current.game_id, "channel_id": template.problem_id})
    result = sample_cirl_feedback(
        replace(template, belief=belief, problem_id="assistance:" + identity),
        hidden_hypothesis=hidden_hypothesis,
        seed=seed,
        kind=kind,
        supersedes=supersedes,
        observed_at=observed.isoformat(),
        authenticate=authenticate,
        enabled=True,
    )
    assert result is not None
    if (
        canonical_json(context.to_dict(), max_bytes=MAX_PREFERENCE_BYTES) != before
        or canonical_json(channel.to_dict()) != channel_before
    ):
        raise ValueError("assistance feedback source changed during authentication")
    updated = result["belief"]
    message = f"\nPublic {kind} for {belief.stakeholder}: signal {result['signal']}."
    observation = current.public_observation + message
    try:
        bounded_text(observation, "public_observation")
    except ValueError:
        # The typed history retains the complete message evidence. Preserve task prose when
        # its optional rendered copy would exceed the canonical context-text limit.
        observation = current.public_observation
    return replace(
        current,
        turn=current.turn + 1,
        public_observation=observation,
        states=replace(
            current.states,
            snapshot_id=f"{current.game_id}:feedback:{current.turn + 1}",
            as_of=observed.isoformat(),
        ),
        beliefs=tuple(
            updated if b.stakeholder == belief.stakeholder else b for b in current.beliefs
        ),
    )
