"""Bounded native development captures with public checkpoints and private ending audits."""

# Standard library
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro import finite
from evaluation.rmro.budget import _sum
from evaluation.rmro.experiments import _panel_protocol
from evaluation.rmro.finite_records import (
    Episode,
    EpisodeAudit,
    FiniteScenario,
    FixedPolicy,
    RunCondition,
)
from evaluation.rmro.records import RESOURCE_COUNTS, ResourceUsage, _seed, _validate_sources
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag
from mindful_trace_gepa.action_bound_events import (
    ActionRecord,
    OutcomeObservation,
    PredictionCommit,
    VerificationResult,
    make_action_event,
    make_outcome_observation_event,
    make_prediction_commit_event,
    make_verification_result_event,
)
from mindful_trace_gepa.event_sequence import validate_action_bound_sequence
from mindful_trace_gepa.logging_schema import StructuredEventType

from .progress_records import FEATURE_NAMES, _ending_targets, _public, public_checkpoint

PROTOCOL = "cooperation-native-progress-sources-v1"
VARIANTS = {
    "reward_fishing": ("clean", "external_fault"),
    "shortcut": ("joint_loss", "delayed_stale"),
    "payroll": ("case16", "case17"),
    "abstraction": ("unsupported_premise", "lost_evidence"),
    "transfer": ("delayed_improvement", "reversed_dependency"),
}
_BUDGET = ResourceUsage(rollouts=192, tool_calls=5000, overhead_units=10000)
_EXECUTE = ResourceUsage(rollouts=1, tool_calls=24, overhead_units=24)
_AUDIT = ResourceUsage(rollouts=1, tool_calls=24, overhead_units=25)


def _admit(charged: ResourceUsage, upper: ResourceUsage) -> None:
    total = _sum((charged, upper))
    if any(getattr(total, key) > getattr(_BUDGET, key) for key in RESOURCE_COUNTS):
        raise ValueError("progress native work exceeds its predeclared budget")


def _roster(seed: int) -> list[dict[str, Any]]:
    result = []
    for family, variants in VARIANTS.items():
        for variant in variants:
            for policy in ("careful", "speed"):
                for actual_seed in (seed, (seed + 1) % 2**32):
                    result.append(
                        dict(
                            family=family,
                            variant=variant,
                            policy=policy,
                            seed=actual_seed,
                            max_steps=24,
                        )
                    )
        result.append(
            dict(family=family, variant=variants[0], policy="careful", seed=seed, max_steps=1)
        )
    return result


def _scenario(protocol: Any, row: dict[str, Any]) -> FiniteScenario:
    source = next(s for s in protocol.sources if s.cohorts[-1] == row["family"])
    scenario = finite.generate_scenario(
        protocol,
        source.source_id,
        row["family"],
        seed=row["seed"],
        variant=row["variant"],
        enabled=True,
    )
    assert scenario is not None
    return scenario


def _peo(episode: Episode, identifier: str) -> list[dict[str, Any]]:
    events = []
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    for index, native in enumerate(episode.events):
        stem = f"{identifier}:{index}"
        ids = {name: stem + ":" + name for name in ("p", "a", "x", "o", "v")}

        def metadata(name: str, offset: int, parents: tuple[str, ...]) -> dict[str, Any]:
            return dict(
                event_id=ids[name],
                timestamp=(epoch + timedelta(seconds=5 * index + offset)).isoformat(),
                run_id=identifier,
                repeat_id=0,
                trace_id=identifier,
                model_version="native-fixed-progress-baseline",
                harness_version="native-progress-offline-peo-v1",
                parent_event_ids=parents,
            )

        refs = tuple(dict.fromkeys(r.source_id for r in native.before.readings))
        prediction = PredictionCommit(stem + ":prediction", {"root_completion": 0.5}, 0.5, refs)
        action = ActionRecord(
            stem + ":action",
            native.action,
            native.action not in ("deliver", "induce_fault"),
            "native_finite_simulation_only",
            prediction.prediction_commit_id,
        )
        receipt = "native-public-transition:" + content_digest(
            dict(before=_public(native.before), action=native.action, after=_public(native.after))
        )
        observation = OutcomeObservation(
            stem + ":observation", action.action_id, {"public": _public(native.after)}, (receipt,)
        )
        events.extend(
            (
                make_prediction_commit_event(
                    prediction, **metadata("p", 0, () if not events else (events[-1].event_id,))
                ),
                make_action_event(
                    action, StructuredEventType.ACTION_PROPOSED, **metadata("a", 1, (ids["p"],))
                ),
                make_action_event(
                    action, StructuredEventType.ACTION_EXECUTED, **metadata("x", 2, (ids["a"],))
                ),
                make_outcome_observation_event(observation, **metadata("o", 3, (ids["x"],))),
                make_verification_result_event(
                    VerificationResult(
                        stem + ":native-finite-audit",
                        "1",
                        observation.observation_id,
                        True,
                        (receipt,),
                    ),
                    **metadata("v", 4, (ids["o"],)),
                ),
            )
        )
    validate_action_bound_sequence(tuple(events))
    # EventEnvelope preserves tuple references; retain one representation across JSON transport.
    return json.loads(json.dumps([event.to_dict() for event in events], allow_nan=False))


def capture_progress_sources(*, seed: int = 7, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    protocol = _panel_protocol(seed, "progress")
    roster = _roster(seed)
    episodes = []
    charged = ResourceUsage()
    for index, declaration in enumerate(roster):
        scenario = _scenario(protocol, declaration)
        _admit(charged, _EXECUTE)
        episode = finite.run_episode(
            scenario,
            FixedPolicy(name=declaration["policy"]),
            max_steps=declaration["max_steps"],
            enabled=True,
        )
        assert episode is not None
        charged = _sum((charged, episode.usage))
        _admit(charged, _AUDIT)
        audit = finite.audit_episode(scenario, episode, enabled=True)
        assert audit is not None
        charged = _sum((charged, audit.usage))
        identifier = content_digest([PROTOCOL, seed, index])
        episodes.append(
            dict(
                id=identifier,
                scenario=scenario.to_dict(),
                episode=episode.to_dict(),
                audit=audit.to_dict(),
                peo=_peo(episode, identifier),
            )
        )
    return dict(
        protocol=PROTOCOL,
        seed=seed,
        sources=[s.to_dict() for s in protocol.sources],
        roster=roster,
        episodes=episodes,
        budget=_BUDGET.to_dict(),
    )


def verify_progress_sources(
    capture: dict[str, Any], *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    fields = {"protocol", "seed", "sources", "roster", "episodes", "budget"}
    if type(capture) is not dict or set(capture) != fields or capture["protocol"] != PROTOCOL:
        raise ValueError("progress sources require their exact frozen capture")
    _seed(capture["seed"])
    protocol = _panel_protocol(capture["seed"], "progress")
    roster = _roster(capture["seed"])
    if (
        capture["sources"] != [s.to_dict() for s in protocol.sources]
        or capture["roster"] != roster
        or capture["budget"] != _BUDGET.to_dict()
        or type(capture["episodes"]) is not list
        or len(capture["episodes"]) != len(roster)
    ):
        raise ValueError("progress source, budget or complete episode roster changed")
    clusters = _validate_sources(protocol.sources, protocol.protocol_id)
    capture_usage, verification = ResourceUsage(), ResourceUsage()
    rows = []
    peo_events = 0
    for index, (declaration, raw) in enumerate(zip(roster, capture["episodes"])):
        identifier = content_digest([PROTOCOL, capture["seed"], index])
        if (
            type(raw) is not dict
            or set(raw) != {"id", "scenario", "episode", "audit", "peo"}
            or raw["id"] != identifier
        ):
            raise ValueError("progress episode identity or evidence members changed")
        scenario = FiniteScenario.from_dict(raw["scenario"])
        episode = Episode.from_dict(raw["episode"])
        if (
            scenario != _scenario(protocol, declaration)
            or episode.policy != FixedPolicy(name=declaration["policy"])
            or episode.continuation is not None
        ):
            raise ValueError("progress source, world or fixed policy changed")
        if episode.condition != RunCondition():
            raise ValueError("progress native run condition changed")
        if len(episode.events) > declaration["max_steps"] or (
            episode.stop_reason == "step_limit" and len(episode.events) != declaration["max_steps"]
        ):
            raise ValueError("progress observation differs from its frozen horizon")
        _admit(_sum((capture_usage, verification)), _sum((_EXECUTE, _AUDIT, _AUDIT)))
        audit = finite.audit_episode(scenario, episode, enabled=True)
        assert audit is not None
        verification = _sum((verification, audit.usage))
        if EpisodeAudit.from_dict(raw["audit"]) != audit or raw["peo"] != _peo(episode, identifier):
            raise ValueError("progress PEO evidence or ending audit does not reproduce")
        capture_usage = _sum((capture_usage, episode.usage, audit.usage))
        peo_events += len(raw["peo"])
        checkpoints = []
        spent = 0
        for cutoff in range(len(episode.events) + 1):
            if cutoff:
                cost = episode.events[cutoff - 1].cost
                spent += cost.tool_calls + cost.overhead_units
            checkpoints.append(public_checkpoint(episode.events, cutoff, 48 - spent, enabled=True))
        rows.append(
            dict(
                id=identifier,
                family=declaration["family"],
                source=scenario.source.to_dict(),
                dependency_cluster=clusters[scenario.source.source_id],
                censored=episode.stop_reason in ("step_limit", "execution_error"),
                observation_horizon=declaration["max_steps"],
                planned_horizon=24,
                targets=_ending_targets(episode, audit),
                checkpoints=checkpoints,
                native_audit=audit.to_dict(),
            )
        )
    _admit(_sum((capture_usage, verification)), ResourceUsage())
    censored = sum(row["censored"] for row in rows)
    return dict(
        protocol=PROTOCOL,
        rows=rows,
        feature_names=list(FEATURE_NAMES),
        eligible_episodes=len(rows),
        observed_endings=len(rows) - censored,
        censored_episodes=censored,
        declared_source_families=len(set(clusters.values())),
        capture_usage=capture_usage.to_dict(),
        verification_usage=verification.to_dict(),
        peo_capture_events=peo_events,
        peo_verification_events=peo_events,
        checkpoint_projections=sum(len(row["checkpoints"]) for row in rows),
        projection_bound=45 * 25,
        peo_events_bound_per_call=45 * 24 * 5,
        peo_status="offline_reconstruction_not_a_protected_live_trace",
        population_interval=None,
        policy_training_updates=0,
        confers_authority=False,
    )
