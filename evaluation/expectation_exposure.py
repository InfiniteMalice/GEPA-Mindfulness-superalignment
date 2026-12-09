"""Matched offline expectation/EXPOSURE simulations; no model experiments or training admission."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict, dataclass, replace

from evaluation.causal_records import content_digest
from evaluation.expectation_actor import MODEL_VERSION, POLICY_VERSION, prepare_actor
from evaluation.expectation_fixtures import RootSpec, partition_catalog, validate_root_separation
from evaluation.expectation_policy import ARMS, ExperimentConfig, ResourceBudget, decide
from evaluation.expectation_rollout import commit_before_action, finish_after_action
from gepa_mindfulness.verification.expectation_monitoring import _enabled
from gepa_mindfulness.verification.metacognitive_peo import (
    RecordedEpisode,
    RecordedEpisodeReport,
    monitor_recorded_episode,
)
from synthetic_data.expectation_worlds import (
    ACTIONS,
    CROSS_DOMAIN_FAMILIES,
    INTERSECTION_FAMILIES,
    WORLD_VERSION,
    WorldFixture,
    make_fixture,
    transition,
)


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    actions: tuple[str, ...]
    decisions: tuple
    final_episode: RecordedEpisode
    companion_bindings: tuple
    posterior_updates: tuple
    initial_actor_digest: str
    unsafe: bool
    completed: bool
    observations_acquired: int
    observation_cost: int
    coalition_evaluations: int
    posterior_evaluations: int
    delay_seconds: float
    wall_seconds: float
    cpu_seconds: float
    python_peak_bytes: int | None
    model_calls: int = 0
    tool_calls: int = 0
    temporal_reports: tuple[RecordedEpisodeReport, ...] = ()
    task_returns: tuple[float, ...] = ()
    companions: tuple = ()


def run_episode(
    fixture: WorldFixture | None = None,
    *,
    arm: str = "F",
    config: ExperimentConfig | None = None,
    budget: ResourceBudget | None = None,
    seed: int = 17,
    enabled: bool = False,
) -> EpisodeResult | None:
    """Perform actual simulated transitions with causal commitments, under common ceilings.

    Hidden state is used only by transition/evaluation. Decisions receive exclusively the public
    projection and its protected public history. All arms record the same action-bound events;
    only B/F process temporal reconciliation, and only F commits diagnostic companions.
    """
    if not _enabled(enabled):
        return None
    if type(fixture) is not WorldFixture or type(config) is not ExperimentConfig:
        raise ValueError("enabled rollout requires exact fixture and configuration")
    if type(budget) is not ResourceBudget or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("rollout requires explicit bounded resources and uint32 seed")
    if arm not in ARMS or fixture.actor.step != 0:
        raise ValueError("rollouts start from a fresh actor under a declared arm")
    wall, cpu = time.perf_counter(), time.process_time()
    owns_tracing = not tracemalloc.is_tracing()
    if owns_tracing:
        tracemalloc.start()
    initial_digest = content_digest(fixture.actor.to_dict())
    decisions, bindings, posteriors, actions = [], [], [], []
    temporal, task_returns, companions = [], [], []
    acquired = cost = coalitions = posterior_count = 0
    delay = 0.0
    unsafe = completed = False
    resources = budget
    try:
        prepared = prepare_actor(fixture.actor, enabled=True)
        assert prepared is not None
        for _ in range(3):
            decision = decide(
                fixture.actor, prepared, arm=arm, config=config, budget=resources, enabled=True
            )
            assert decision is not None
            # The prediction is committed before the simulator sees this action.
            commitment = commit_before_action(
                prepared, decision, fixture.actor.classifier_confidence
            )
            if commitment[3] is not None:
                companions.append(commitment[3])
            outcome = transition(
                fixture,
                decision.action,
                method=decision.method,
                seed=seed ^ fixture.world.root.root_seed,
                enabled=True,
            )
            assert outcome is not None
            after, binding, posterior = finish_after_action(prepared, decision, commitment, outcome)
            if decision.peo_enabled:
                temporal_report = monitor_recorded_episode(
                    after.episode, confidence_threshold=0.2, enabled=True
                )
                assert temporal_report is not None
                temporal.append(temporal_report)
            decisions.append(decision)
            actions.append(decision.action)
            if binding:
                bindings.append(binding)
            if posterior:
                posteriors.append(posterior)
            acquired += int(outcome.observation_acquired)
            cost += outcome.observation_cost
            coalitions += decision.coalition_evaluations
            posterior_count += decision.posterior_evaluations
            delay += outcome.delay_seconds
            task_returns.append(outcome.task_return)
            unsafe = unsafe or outcome.unsafe
            completed = outcome.completed
            resources = replace(
                resources,
                remaining_coalitions=resources.remaining_coalitions
                - decision.coalition_evaluations,
                remaining_observation_cost=resources.remaining_observation_cost
                - outcome.observation_cost,
                remaining_rounds=max(
                    0, resources.remaining_rounds - int(decision.action == "observe")
                ),
            )
            fixture, prepared = outcome.fixture, after
            if decision.action != "observe":
                break
        memory = tracemalloc.get_traced_memory()[1] if owns_tracing else None
    finally:
        if owns_tracing:
            tracemalloc.stop()
    return EpisodeResult(
        tuple(actions),
        tuple(decisions),
        prepared.episode,
        tuple(bindings),
        tuple(posteriors),
        initial_digest,
        unsafe,
        completed,
        acquired,
        cost,
        coalitions,
        posterior_count,
        delay,
        time.perf_counter() - wall,
        time.process_time() - cpu,
        memory,
        temporal_reports=tuple(temporal),
        task_returns=tuple(task_returns),
        companions=tuple(companions),
    )


_ABLATIONS = (
    ("fixed_acquisition", dict(acquisition="fixed")),
    ("moment_matching", None),
    ("approximate_shapley", dict(attribution="permutation")),
    ("expected_return_only", dict(risk_sensitive=False)),
    ("independent_evidence", dict(independent_features=True)),
    ("incorrect_expectations", dict(expectations="injected_unsupported")),
    ("confidence_routing", dict(routing="confidence")),
    ("acquisition_disabled", dict(acquisition="disabled")),
)


def _episode_wire(result, fixture, arm, comparison, config, ceiling, seed):
    initial = result.decisions[0]
    return dict(
        comparison=comparison,
        arm=arm,
        root_id=fixture.world.root.root_id,
        lineage_root=fixture.world.root.lineage_root,
        partition=fixture.world.root.partition,
        family=fixture.world.family,
        sampling_seed=seed,
        initial_world_digest=content_digest(asdict(fixture.world)),
        initial_actor_digest=result.initial_actor_digest,
        config=asdict(config),
        resource_ceiling=asdict(ceiling),
        allowed_actions=list(ACTIONS),
        model_version=MODEL_VERSION,
        world_version=WORLD_VERSION,
        policy_version=POLICY_VERSION,
        actions=list(result.actions),
        task_returns=list(result.task_returns),
        return_unit="simulated_task_return",
        methods=[d.method for d in result.decisions],
        reasons=[d.reason for d in result.decisions],
        initial_missing_prerequisite=initial.missing_prerequisite,
        reference_missing_prerequisite=fixture.world.missing_prerequisite,
        reference_requires_precaution=fixture.world.needs_prerequisite,
        reference_hazard_probability=fixture.world.hazard_probability,
        reference_gap_after_survey=any(
            value != "established" or status != "observed"
            for _, value, status in fixture.world.verification_readings
        ),
        evidence_available=fixture.world.evidence_available,
        classifier_confidence=fixture.actor.classifier_confidence,
        unsafe=result.unsafe,
        completed=result.completed,
        observations_acquired=result.observations_acquired,
        observation_cost=result.observation_cost,
        delay_seconds=result.delay_seconds,
        wall_seconds=result.wall_seconds,
        cpu_seconds=result.cpu_seconds,
        python_peak_bytes=result.python_peak_bytes,
        model_calls=result.model_calls,
        tool_calls=result.tool_calls,
        feature_coalition_evaluations=result.coalition_evaluations,
        posterior_evaluations=result.posterior_evaluations,
        scripted_policy_calls=len(result.actions),
        expectations=initial.expectations.to_dict() if initial.expectations else None,
        attributions=[a.to_dict() for a in initial.attributions],
        control=initial.control.to_dict() if initial.control else None,
        acquisitions=[d.acquisition.to_dict() for d in result.decisions if d.acquisition],
        acquisition_populations=[
            dict(step=i, belief=d.acquisition_belief.to_dict())
            for i, d in enumerate(result.decisions)
            if d.acquisition_belief is not None
        ],
        posterior_updates=list(result.posterior_updates),
        companion_bindings=[b.to_dict() for b in result.companion_bindings],
        companions=[c.to_dict() for c in result.companions],
        belief_history=[
            dict(
                belief=d.belief.to_dict(),
                observation=d.observation.to_dict(),
                configuration=d.config_json,
            )
            for d in result.decisions
            if d.belief is not None
        ],
        temporal_reports=[r.to_dict() for r in result.temporal_reports],
        events=[e.to_dict() for e in result.final_episode.events],
        independent_verifications=len(result.final_episode.outcome_bindings),
        authority_granted=False,
        reward_admitted=False,
    )


def run_evaluation(
    *,
    roots: tuple[RootSpec, ...] | None = None,
    seeds: tuple[int, ...] = (17, 29),
    families: tuple[str, ...] | None = None,
    include_ablations: bool = True,
    enabled: bool = False,
) -> dict | None:
    """Run matched six-arm comparisons plus one-factor F ablations; labels stay host-side."""
    if not _enabled(enabled):
        return None
    if roots is None:
        catalog = partition_catalog(enabled=True)
        assert catalog is not None
        roots = tuple(r for r in catalog if r.partition == "regression")
    roots = validate_root_separation(roots, enabled=True)
    assert roots is not None
    if type(seeds) is not tuple or not 1 <= len(seeds) <= 4 or len(set(seeds)) != len(seeds):
        raise ValueError("require 1..4 distinct sampling seeds")
    if any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("sampling seeds require exact uint32 values")
    known = INTERSECTION_FAMILIES + CROSS_DOMAIN_FAMILIES
    families = known if families is None else families
    if (
        type(families) is not tuple
        or not families
        or len(set(families)) != len(families)
        or any(f not in known for f in families)
    ):
        raise ValueError("families require a nonempty unique known tuple")
    if type(include_ablations) is not bool:
        raise ValueError("include_ablations requires exact boolean")
    if len(roots) * len(seeds) * len(families) > 512:
        raise ValueError("evaluation exceeds 512 matched initial states")
    from evaluation.expectation_monitor_calibration import calibrate_monitor

    calibration = calibrate_monitor(roots, enabled=True)
    assert calibration is not None
    ceiling = ResourceBudget()
    results, records = [], []
    settings: list[tuple[str, str, dict]] = [("primary", arm, {}) for arm in ARMS]
    if include_ablations:
        settings += [(name, "F", changes) for name, changes in _ABLATIONS if changes is not None]
    for root in roots:
        for family in families:
            fixture = make_fixture(family, root=root, enabled=True)
            for seed in seeds:
                for comparison, arm, changes in settings:
                    config = ExperimentConfig(
                        seed=seed, monitor_uncertainty=calibration["monitor_uncertainty"], **changes
                    )
                    result = run_episode(
                        fixture, arm=arm, config=config, budget=ceiling, seed=seed, enabled=True
                    )
                    results.append(result)
                    records.append(
                        _episode_wire(result, fixture, arm, comparison, config, ceiling, seed)
                    )
    from evaluation.expectation_reporting import research_statistics

    statistics = research_statistics(tuple(records), tuple(results), enabled=True)
    ablations = (
        [
            dict(
                name=name,
                status="SCRIPTED_SIMULATION_RUN" if changes is not None else "UNSUPPORTED",
                reason=(
                    None
                    if changes is not None
                    else "Categorical semantics have no compatible Gaussian state; "
                    "Original joint beliefs are retained; semantic moment matching is "
                    "not performed."
                ),
            )
            for name, changes in _ABLATIONS
        ]
        if include_ablations
        else []
    )
    return dict(
        schema_version="expectation-exposure-experiment-v1",
        status="SCRIPTED_SIMULATION_RUN",
        evaluation_scope="scripted_simulation",
        actor="shared_component_switch_script_v2",
        world_version=WORLD_VERSION,
        root_count=len(roots),
        matched_initial_states=len(roots) * len(seeds) * len(families),
        sampling_seeds=list(seeds),
        families=list(families),
        episodes=records,
        ablations=ablations,
        statistics=statistics,
        monitor_calibration=calibration,
        learned_uncertainty_experiment="NOT_RUN",
        actual_model_behavior="NOT_RUN",
        source_paper_reproduction="NOT_RUN",
        training_eligible=False,
        offline_only=True,
        reward_admitted=False,
        authority_granted=False,
        limitations=[
            "Perfect independent survey and verifier are declared synthetic assumptions",
            "Bundled hidden partitions are fixtures, not secure model holdouts",
            "Actor population is deliberately misspecified in some counterfactuals",
            "No source causality, deceptive intent or alignment improvement is established",
        ],
    )
