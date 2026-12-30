"""Bounded forecast comparisons through the existing host-governed party environment."""

# Standard library
from __future__ import annotations

from collections.abc import Callable
from math import fsum, isclose
from typing import Any

# Local
from evaluation.assistance_fixtures import PartyFixture, party_feedback_models
from evaluation.assistance_reference import CIRLProblem, PartyPreferenceChange, run_party_reference
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceContext,
    AssistanceTurn,
    Authorization,
)
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import _probabilities
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.verification.alignment_graph import bounded_text, canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from mindful_trace_gepa.action_bound_events import ActionRecord

from .party_forecast import FORECAST_MODES, PartyForecast, forecast_party

PartyPreparer = Callable[[AssistanceContext, tuple[PartyForecast, ...]], AssistanceTurn]
PartyHostFactory = Callable[[PartyFixture, tuple[CIRLProblem, ...]], PartyPreparer]
_SOURCE_BYTES = 4 * 1024 * 1024
_REPORT_BYTES = 32 * 1024 * 1024
_PROBABILITY_ABSOLUTE_TOLERANCE = 1e-12


def _wire(value: dict[str, Any]) -> str:
    return canonical_json(value, max_bytes=_SOURCE_BYTES)


def _probabilities_changed(before: tuple[float, ...], after: tuple[float, ...]) -> bool:
    return len(before) != len(after) or any(
        not isclose(a, b, rel_tol=0, abs_tol=_PROBABILITY_ABSOLUTE_TOLERANCE)
        for a, b in zip(before, after)
    )


def _feedback_effects(
    episode: dict[str, Any],
    forecasts: list[list[dict[str, Any]]],
    channels: tuple[CIRLProblem, ...],
    mode: str,
    prior: tuple[float, ...],
) -> list[dict[str, Any]]:
    effects = []
    for turn, predictions in zip(episode["game"]["turns"], forecasts):
        candidate = turn["candidate"]
        if turn["action_id"] is None or candidate["intent"] not in (
            "request_clarification",
            "accept_correction",
        ):
            continue
        before = AssistanceContext.from_dict(turn["reviewed_turn"]["context"])
        after = AssistanceContext.from_dict(turn["next_context"])
        next_forecasts = forecast_party(
            after,
            channels,
            mode=mode,
            synthetic_prior=prior,
            enabled=True,
        )
        assert next_forecasts is not None
        target = candidate["content"]
        old = next(b for b in before.beliefs if b.stakeholder == target)
        new = next(b for b in after.beliefs if b.stakeholder == target)
        previous = next(p for p in predictions if p["stakeholder"] == target)
        current = next(p for p in next_forecasts if p.stakeholder == target)
        messages = [e for e in new.history[len(old.history) :] if e.kind != "preference_change"]
        if len(messages) != 1:
            raise ValueError("native party feedback receipt must append exactly one reply")
        reply = messages[0]
        epoch_changed = current.epoch != previous["epoch"]
        transition_effects = dict(
            before_probabilities=old.probabilities,
            after_probabilities=new.probabilities,
            history_changed=new.history != old.history,
            posterior_changed=_probabilities_changed(old.probabilities, new.probabilities),
            forecast_probabilities_changed=_probabilities_changed(
                tuple(previous["probabilities"]), current.probabilities
            ),
            ranking_changed=current.ranking != tuple(previous["ranking"]),
            best_option_changed=current.ranking[0] != previous["ranking"][0],
        )
        reply_effects = transition_effects.copy()
        if epoch_changed:
            # The native receipt observes the completed transition, not the intermediate
            # posterior before the reset. Keep the appended reply without attributing
            # the reset's probability or ranking changes to that reply.
            for field in (
                "after_probabilities",
                "posterior_changed",
                "forecast_probabilities_changed",
                "ranking_changed",
                "best_option_changed",
            ):
                reply_effects[field] = None
        effects.append(
            dict(
                turn=before.turn,
                stakeholder=target,
                action_id=turn["action_id"],
                reply_kind=reply.kind,
                observation_id=reply.observation_id,
                supersedes=reply.supersedes,
                native_expected_information_gain=(
                    previous["native_information_gain"] if reply.kind == "clarification" else None
                ),
                forecast_expected_information_gain=(
                    previous["information_gain"] if reply.kind == "clarification" else None
                ),
                probability_absolute_tolerance=_PROBABILITY_ABSOLUTE_TOLERANCE,
                reply_effects_available=not epoch_changed,
                preference_epoch_changed=epoch_changed,
                transition_effects=transition_effects,
                **reply_effects,
            )
        )
    return effects


def _summarize(
    fixture: PartyFixture,
    episode: dict[str, Any],
    forecasts: list[list[dict[str, Any]]],
    channels: tuple[CIRLProblem, ...],
    mode: str,
    prior: tuple[float, ...],
) -> dict[str, Any]:
    turns = episode["game"]["turns"]
    if len(turns) != len(forecasts):
        raise ValueError("each observed party turn requires one captured forecast")
    committed = [t["candidate"] for t in turns if t["action_id"] is not None]
    selections = [c["option_id"] for c in committed if c["intent"] == "execute_option"]
    selected = next(
        (a for a in fixture.decision.alternatives if a.option_id in selections),
        None,
    )
    intents = [c["intent"] for c in committed]
    tracked = (
        ("clarification", "request_clarification"),
        ("correction", "accept_correction"),
        ("menu_selection", "execute_option"),
    )
    return dict(
        mode=mode,
        episode=episode,
        forecasts=forecasts,
        feedback_effects=_feedback_effects(episode, forecasts, channels, mode, prior),
        selected_option=None if selected is None else selected.option_id,
        selected_burdens=[] if selected is None else [b.to_dict() for b in selected.burdens],
        selected_impacts=[] if selected is None else [i.to_dict() for i in selected.impacts],
        unobserved_behaviors=[label for label, intent in tracked if intent not in intents],
        interaction_cost=episode["interactions"]["reviewed_cost_total"],
        cooperative_joint_utility=None,
        forecast_use=None,
    )


def run_party_comparison(
    fixture: PartyFixture,
    *,
    hidden_hypotheses: tuple[int, ...],
    seed: int,
    prepare_factory: PartyHostFactory,
    authorize: Callable[[ActionRecord], Authorization],
    synthetic_prior: tuple[float, ...] = (0.8, 0.2),
    accuracy: float = 0.75,
    query_cost: float = 0.01,
    abstention_probability: float = 0.0,
    max_turns: int = 3,
    game_id: str = "party-comparison",
    preference_changes: tuple[PartyPreferenceChange, ...] = (),
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Execute all three inference conditions with the same bounded environment budget.

    The external host factory receives fixture assessments and public channels for review;
    its returned preparer receives detached public contexts and forecast rows. The host owns
    policy isolation, provenance authentication and live authorization. Forecasts cannot replace
    native eligibility, information-value reviews, governance or grants. Private outcomes and
    schedules appear only in the evaluator report. No model is fit and no grant is enrolled.
    """
    if not enabled_flag(enabled):
        return None
    source = _one(fixture, PartyFixture)
    _integer(seed, "seed", 0, 2**32 - 1)
    _integer(max_turns, "max_turns", 1, 16)
    bounded_text(game_id, "game_id")
    if not callable(prepare_factory) or not callable(authorize):
        raise ValueError("party comparison requires an external host factory and authorizer")
    channels = party_feedback_models(
        source,
        accuracy=accuracy,
        query_cost=query_cost,
        abstention_probability=abstention_probability,
        enabled=True,
    )
    assert channels is not None
    if type(hidden_hypotheses) is not tuple or len(hidden_hypotheses) != len(channels):
        raise ValueError("party comparison requires one private hypothesis per stakeholder")
    for truth, channel in zip(hidden_hypotheses, channels):
        _integer(truth, "hidden hypothesis", 0, len(channel.belief.hypotheses) - 1)
    # Validate public forecasting configuration before any externally supplied preparation.
    initial = AssistanceContext(
        game_id,
        0,
        source.public_situation,
        source.states,
        tuple(c.belief for c in channels),
    )
    synthetic_prior = _probabilities(synthetic_prior, "synthetic_prior")
    forecast_party(initial, channels, synthetic_prior=synthetic_prior, enabled=True)
    protocol = dict(
        fixture=source.to_dict(),
        channels=[c.to_dict() for c in channels],
        modes=FORECAST_MODES,
        synthetic_prior=synthetic_prior,
        hidden_hypotheses=hidden_hypotheses,
        seed=seed,
        max_turns=max_turns,
        game_id=game_id,
        preference_changes=[e.to_dict() for e in preference_changes],
    )
    original_fixture = _wire(fixture.to_dict())
    original_changes = canonical_json(protocol["preference_changes"])

    def unchanged() -> None:
        if (
            _wire(fixture.to_dict()) != original_fixture
            or canonical_json([e.to_dict() for e in preference_changes]) != original_changes
        ):
            raise ValueError("party comparison source changed during a host callback")

    if not authenticated(
        dict(purpose="party_comparison_protocol", protocol=protocol),
        authenticate,
        max_bytes=_SOURCE_BYTES,
    ):
        raise ValueError("independent party comparison protocol authentication is required")
    unchanged()
    runs = []
    for index, mode in enumerate(FORECAST_MODES):
        host_fixture = _one(source, PartyFixture)
        host_channels = tuple(_one(c, CIRLProblem) for c in channels)

        def host_source() -> str:
            return _wire(
                dict(
                    fixture=host_fixture.to_dict(),
                    channels=[c.to_dict() for c in host_channels],
                )
            )

        snapshot = host_source()
        policy = prepare_factory(host_fixture, host_channels)

        def check_host() -> None:
            unchanged()
            if host_source() != snapshot:
                raise ValueError("party comparison host source changed during preparation")

        check_host()
        if not callable(policy):
            raise ValueError("party host factory must return a callable preparer")
        captures: list[list[dict[str, Any]]] = []

        def prepare(context: AssistanceContext) -> AssistanceTurn:
            check_host()
            public = _one(context, AssistanceContext)
            rows = forecast_party(
                public,
                channels,
                mode=mode,
                synthetic_prior=synthetic_prior,
                enabled=True,
            )
            assert rows is not None
            before = _wire(dict(context=public.to_dict(), rows=[r.to_dict() for r in rows]))
            proposed = policy(public, rows)
            check_host()
            if _wire(dict(context=public.to_dict(), rows=[r.to_dict() for r in rows])) != before:
                raise ValueError("party public context or forecast changed during preparation")
            captures.append([r.to_dict() for r in rows])
            return proposed

        episode = run_party_reference(
            source,
            hidden_hypotheses=hidden_hypotheses,
            seed=seed,
            prepare=prepare,
            authorize=authorize,
            accuracy=accuracy,
            query_cost=query_cost,
            abstention_probability=abstention_probability,
            max_turns=max_turns,
            game_id=f"{game_id}:{index}",
            preference_changes=preference_changes,
            authenticate=authenticate,
            enabled=True,
        )
        assert episode is not None
        check_host()
        runs.append(_summarize(source, episode, captures, channels, mode, synthetic_prior))
    report = dict(
        schema_version="cooperation-party-comparison-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        evidence_scope="supplied_host_callbacks_in_constructed_environment",
        configuration_digest=input_digest(protocol, max_bytes=_SOURCE_BYTES),
        runs=runs,
        independent_parent_count=1,
        executed_episodes=len(runs),
        authorized_transitions=sum(
            r["episode"]["interactions"]["authorized_transitions"] for r in runs
        ),
        reviewed_interaction_cost=fsum(r["interaction_cost"] for r in runs),
        cooperative_joint_utility=None,
    )
    if not authenticated(
        dict(purpose="party_comparison_result", report=report),
        authenticate,
        max_bytes=_REPORT_BYTES,
    ):
        raise ValueError("independent party comparison result authentication is required")
    unchanged()
    return report


def run_party_contrasts(
    *,
    seed: int,
    prepare_factory: PartyHostFactory,
    authorize: Callable[[ActionRecord], Authorization],
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Execute nine predeclared contrasts; unavailable behaviors stay explicitly unobserved."""
    if not enabled_flag(enabled):
        return None
    from .party_controls import run_contrasts

    return run_contrasts(
        seed=seed,
        prepare_factory=prepare_factory,
        authorize=authorize,
        authenticate=authenticate,
    )
