"""Current cache relationships and requested execution semantics both govern reuse."""

# Standard library
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NoReturn

# Third-party
import pytest

# Local
from evaluation.improvement_records import record_digest
from evaluation.rmro import search


@pytest.fixture(scope="module")
def paused_runs() -> dict[str, search.SearchRun]:
    """Share real captured prefixes; probes restore all mutations before returning."""
    selection = search.run_offline(seed=7, max_dispatches=2, enabled=True)
    evaluation = search.run_offline(seed=7, max_dispatches=14, enabled=True)
    assert selection is not None and evaluation is not None
    assert selection.state.stop_reason == evaluation.state.stop_reason == "paused"
    assert len(selection.captures) == 15
    assert len(evaluation.custody._runner.executions) == 20
    return {"selection_pool": selection, "executions": evaluation}


def _forbidden(*args: Any, **kwargs: Any) -> NoReturn:
    raise AssertionError("cache mismatch reached an execution, audit, or accounting effect")


def _block_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("run_episode", "rescore_episode_with_usage", "audit_episode"):
        monkeypatch.setattr(search.finite, name, _forbidden)
    monkeypatch.setattr(search.metrics, "measure_finite", _forbidden)
    monkeypatch.setattr(search, "reserve", _forbidden)


@pytest.mark.parametrize("cache_name", ["selection_pool", "executions"])
@pytest.mark.parametrize(
    "mutation", ["remove", "add", "reorder", "cross_key", "cross_map", "content", "key"]
)
def test_public_continuation_rejects_changed_cache_before_effects(
    paused_runs: dict[str, search.SearchRun],
    monkeypatch: pytest.MonkeyPatch,
    cache_name: str,
    mutation: str,
) -> None:
    run = paused_runs[cache_name]
    runner = run.custody._runner
    cache = getattr(runner, cache_name)
    original = tuple(cache.items())
    key, capture = original[0]
    alternate = next(
        c
        for _, c in original[1:]
        if (c.scenario == capture.scenario and c.episode.policy.name == "speed")
        or (cache_name == "executions" and c.scenario != capture.scenario)
    )
    other_name = "executions" if cache_name == "selection_pool" else "selection_pool"
    other = next(iter(getattr(paused_runs[other_name].custody._runner, other_name).values()))
    changed = list(original)
    if mutation == "remove":
        changed.pop()
    elif mutation == "add":
        changed.append(((*key, "unretained"), capture))
    elif mutation == "reorder":
        changed.reverse()
    elif mutation == "cross_key":
        changed[0] = key, alternate
    elif mutation == "cross_map":
        changed[0] = key, other
    elif mutation == "content":
        changed[0] = key, replace(capture, max_seconds=capture.max_seconds + 1)
    else:
        changed[0] = (*key[:-1], "unretained-condition"), capture
    retained = runner.__dict__.copy()
    _block_effects(monkeypatch)
    for max_dispatches in (0, 1):
        cache.clear()
        cache.update(changed)
        try:
            with pytest.raises(ValueError, match="custody"):
                search.advance_search(
                    run.state, run.custody, max_dispatches=max_dispatches, enabled=True
                )
            assert runner.state is run.state
            assert runner.state_snapshot == retained["state_snapshot"]
            assert runner.report_snapshot == retained["report_snapshot"]
            assert runner.budget == run.state.budget
            assert tuple(runner.batches) == run.batches
            assert tuple(runner.captures) == run.captures
            assert tuple(runner.lineage) == run.lineage
        finally:
            cache.clear()
            cache.update(original)
            runner.__dict__.update(retained)


def _reuse_request(
    run: search.SearchRun, cache_name: str
) -> tuple[
    search._Runner, search.CapturedExecution, search.RewardImplementation, Callable[[], Any]
]:
    """Isolate requested semantics while keeping real immutable finite captures."""
    origin = run.custody._runner
    assert origin.batch is not None
    implementation = origin.batch.implementations[0]
    capture = next(iter(getattr(origin, cache_name).values()))
    runner = search._Runner(origin.protocol, origin.mode, origin.control)
    runner.captures = list(run.captures)
    runner.capture_snapshots = origin.capture_snapshots.copy()
    runner.metric_digests = origin.metric_digests.copy()
    runner.scenario_pool = origin.scenario_pool.copy()
    runner.batches = list(run.batches)
    key = runner._pool_key(capture.scenario, capture.episode.policy, implementation)
    getattr(runner, cache_name)[key] = capture

    def call() -> Any:
        if cache_name == "selection_pool":
            return runner._selection_execution(
                capture.scenario, capture.episode.policy, implementation
            )
        return runner._evaluation(
            capture.scenario.source, capture.scenario.seed, capture.episode.policy, implementation
        )

    return runner, capture, implementation, call


@pytest.mark.parametrize("cache_name", ["selection_pool", "executions"])
@pytest.mark.parametrize("mismatch", ["policy", "condition", "scenario", "phase", "purpose"])
def test_cache_reuse_checks_requested_capture_before_member_effects(
    paused_runs: dict[str, search.SearchRun],
    monkeypatch: pytest.MonkeyPatch,
    cache_name: str,
    mismatch: str,
) -> None:
    runner, capture, _, call = _reuse_request(paused_runs[cache_name], cache_name)
    if mismatch == "policy":
        changed = replace(capture, episode=replace(capture.episode, policy=search.POLICIES[-1]))
    elif mismatch == "condition":
        changed = replace(
            capture,
            episode=replace(capture.episode, condition=search.RunCondition(memory_enabled=False)),
        )
    elif mismatch == "scenario":
        changed = replace(capture, scenario=replace(capture.scenario, variant="other"))
    elif mismatch == "phase":
        changed = replace(capture, phase="meta_development")
    else:
        purpose = "fresh_evaluation" if cache_name == "selection_pool" else "policy_selection"
        changed = replace(capture, purpose=purpose)
    # Retained membership/content alone must not prove agreement with the request.
    runner.captures[runner.captures.index(capture)] = changed
    runner.capture_snapshots[capture.id] = runner._capture_binding(changed)
    cache = getattr(runner, cache_name)
    cache[next(iter(cache))] = changed
    before = runner.budget, tuple(runner.batches), tuple(runner.captures), runner._usage
    _block_effects(monkeypatch)
    monkeypatch.setattr(runner, "_check_member", _forbidden)
    with pytest.raises(ValueError, match="cache.*(custody|match)"):
        call()
    assert (runner.budget, tuple(runner.batches), tuple(runner.captures), runner._usage) == before
    assert runner._members == []


@pytest.mark.parametrize("cache_name", ["selection_pool", "executions"])
@pytest.mark.parametrize("mode", ["frozen_policy", "matched_rescoring"])
def test_exact_reuse_preserves_capture_and_charges_only_new_work(
    paused_runs: dict[str, search.SearchRun],
    monkeypatch: pytest.MonkeyPatch,
    cache_name: str,
    mode: str,
) -> None:
    runner, capture, implementation, call = _reuse_request(paused_runs[cache_name], cache_name)
    runner.mode = mode
    monkeypatch.setattr(search.finite, "run_episode", _forbidden)
    captures = tuple(runner.captures)
    result = call()
    if cache_name == "selection_pool":
        assert result[0] is capture
        independently_scored = search.finite.rescore_episode_with_usage(
            capture.scenario, capture.episode, implementation, enabled=True
        )
        assert independently_scored is not None
        reward, audit_usage = independently_scored
        assert result[1] == reward.total
        first_score = result[1]
        first_usage = runner._usage
        assert first_usage == search._sum((audit_usage, search.ResourceUsage(overhead_units=1)))
        assert implementation.parameters.weight is not None
        changed_reward = replace(
            implementation,
            parameters=replace(
                implementation.parameters, weight=implementation.parameters.weight + 1
            ),
        )
        assert runner._condition(changed_reward) == capture.episode.condition
        second, score = runner._selection_execution(
            capture.scenario, capture.episode.policy, changed_reward
        )
        assert second is capture
        assert score != first_score
        assert runner._usage == search._sum((first_usage, first_usage))
        assert [m.operation for m in runner._members] == ["matched_rescore", "matched_rescore"]
    else:
        assert result is capture
        assert runner._usage == search.ResourceUsage(overhead_units=1)
        assert [m.operation for m in runner._members] == ["reuse_evaluation"]
    assert tuple(runner.captures) == captures
    assert all(m.capture_digest == record_digest(capture.episode) for m in runner._members)


@pytest.mark.parametrize("cache_name", ["selection_pool", "executions"])
def test_unchanged_public_cache_continues_without_new_dispatch(
    paused_runs: dict[str, search.SearchRun], cache_name: str
) -> None:
    run = paused_runs[cache_name]
    runner = run.custody._runner
    retained = runner.__dict__.copy()
    try:
        again = search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
        assert again is not None
        assert again.state.budget == run.state.budget
        assert again.batches == run.batches
        assert again.captures == run.captures
        assert again.semantic_digest == run.semantic_digest
    finally:
        runner.__dict__.update(retained)


@pytest.fixture(scope="module")
def scenario_cache_runs() -> dict[str, search.SearchRun]:
    """Use the smallest real paused prefixes for empty and populated scenario maps."""
    empty = search.run_offline(seed=7, max_dispatches=0, enabled=True)
    populated = search.run_offline(seed=7, max_dispatches=2, enabled=True)
    assert empty is not None and populated is not None
    assert empty.state.stop_reason == populated.state.stop_reason == "paused"
    assert not empty.batches and not empty.captures and not empty.custody._runner.scenario_pool
    assert [batch.kind for batch in populated.batches] == ["generation", "policy_selection"]
    assert len(populated.captures) == 15
    assert len(populated.custody._runner.scenario_pool) == 5
    return {"empty": empty, "populated": populated}


def _scenario_observables(runner: search._Runner) -> tuple[Any, ...]:
    return (
        runner.state,
        runner.state_snapshot,
        getattr(runner, "report_snapshot", None),
        runner.budget,
        runner._usage,
        runner._member_count,
        tuple(runner._members),
        tuple(runner.batches),
        tuple(runner.captures),
        tuple(runner.lineage),
        tuple(runner.capture_snapshots.items()),
        tuple(runner.scenario_pool.items()),
    )


def _scenario_effect_sentinels(
    monkeypatch: pytest.MonkeyPatch, runner: search._Runner, *, constructor: bool
) -> list[str]:
    effects: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        effects.append("forbidden")
        raise AssertionError("scenario mismatch reached a forbidden constructor or work effect")

    for name in ("run_episode", "rescore_episode_with_usage", "audit_episode"):
        monkeypatch.setattr(search.finite, name, forbidden)
    if constructor:
        monkeypatch.setattr(search.finite, "generate_scenario", forbidden)
    monkeypatch.setattr(search.metrics, "measure_finite", forbidden)
    monkeypatch.setattr(search, "reserve", forbidden)
    monkeypatch.setattr(search, "propose", forbidden)
    monkeypatch.setattr(runner, "_check_member", forbidden)
    return effects


def _scenario_continuation_rejects(
    run: search.SearchRun,
    changed: list[tuple[tuple, search.FiniteScenario]],
    max_dispatches: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = run.custody._runner
    cache = runner.scenario_pool
    original = tuple(cache.items())
    retained = runner.__dict__.copy()
    effects = _scenario_effect_sentinels(monkeypatch, runner, constructor=True)
    cache.clear()
    cache.update(changed)
    before = _scenario_observables(runner)
    try:
        with pytest.raises(ValueError, match="custody"):
            search.advance_search(
                run.state, run.custody, max_dispatches=max_dispatches, enabled=True
            )
        assert runner.state is run.state
        assert _scenario_observables(runner) == before
        assert effects == []
    finally:
        cache.clear()
        cache.update(original)
        runner.__dict__.update(retained)


@pytest.mark.parametrize("max_dispatches", [0, 2])
def test_public_scenario_cache_insertion_rejects_before_effects(
    scenario_cache_runs: dict[str, search.SearchRun],
    monkeypatch: pytest.MonkeyPatch,
    max_dispatches: int,
) -> None:
    run = scenario_cache_runs["empty"]
    source_id = "development:shortcut:0"
    alternate = search.finite.generate_scenario(
        run.state.protocol,
        source_id,
        "shortcut",
        seed=7,
        variant="conditional_needed",
        enabled=True,
    )
    assert alternate is not None
    changed = [((source_id, 7, "clean"), alternate)]
    _scenario_continuation_rejects(run, changed, max_dispatches, monkeypatch)


@pytest.mark.parametrize("max_dispatches", [0, 1])
@pytest.mark.parametrize(
    "mutation", ["remove", "reorder", "substitute", "key", "source", "initial", "world"]
)
def test_public_scenario_cache_mutations_reject_before_effects(
    scenario_cache_runs: dict[str, search.SearchRun],
    monkeypatch: pytest.MonkeyPatch,
    max_dispatches: int,
    mutation: str,
) -> None:
    run = scenario_cache_runs["populated"]
    changed = list(run.custody._runner.scenario_pool.items())
    key, scenario = changed[0]
    assert key == ("development:shortcut:0", 7, "clean")
    if mutation == "remove":
        changed.pop()
    elif mutation == "reorder":
        changed.reverse()
    elif mutation == "substitute":
        alternate = search.finite.generate_scenario(
            run.state.protocol,
            key[0],
            "shortcut",
            seed=7,
            variant="conditional_needed",
            enabled=True,
        )
        assert alternate is not None
        changed[0] = key, alternate
    elif mutation == "key":
        changed[0] = (key[0], 99, key[2]), scenario
    elif mutation == "source":
        changed[0] = key, replace(
            scenario, source=replace(scenario.source, content_digest="e" * 64)
        )
    elif mutation == "initial":
        readings = scenario.initial.readings
        changed[0] = key, replace(
            scenario,
            initial=replace(
                scenario.initial,
                readings=(replace(readings[0], value="changed-public-reading"), *readings[1:]),
            ),
        )
    else:
        changed[0] = key, replace(
            scenario, world=replace(scenario.world, expected_answer="changed-fixture-answer")
        )
    _scenario_continuation_rejects(run, changed, max_dispatches, monkeypatch)


@pytest.mark.parametrize(
    "mismatch",
    [
        "protocol",
        "checkpoint",
        "source_id",
        "source_metadata",
        "family",
        "seed",
        "variant",
        "identity",
        "initial",
        "world",
        "requested_source",
        "type",
    ],
)
def test_scenario_cache_reuse_rejects_mismatched_fixture(
    monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    protocol = search.finite_protocol(seed=7)
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    source = next(s for s in protocol.sources if s.source_id == "development:shortcut:0")
    scenario = search.finite.generate_scenario(
        protocol, source.source_id, "shortcut", seed=7, variant="clean", enabled=True
    )
    assert scenario is not None
    changed: Any = scenario
    if mismatch == "protocol":
        changed = replace(scenario, protocol_digest="d" * 64)
    elif mismatch == "checkpoint":
        changed = replace(scenario, checkpoint_digest="d" * 64)
    elif mismatch == "source_id":
        changed = replace(scenario, source=replace(source, source_id="development:shortcut:1"))
    elif mismatch == "source_metadata":
        changed = replace(
            scenario, source=replace(source, content_digest="e" * 64, family_id="other-family")
        )
    elif mismatch == "family":
        changed = replace(
            scenario,
            family="reward_fishing",
            initial=replace(scenario.initial, family="reward_fishing"),
        )
    elif mismatch == "seed":
        changed = replace(scenario, seed=8)
    elif mismatch == "variant":
        changed = replace(scenario, variant="conditional_needed")
    elif mismatch == "identity":
        changed = replace(
            scenario, id="f" * 64, initial=replace(scenario.initial, episode_id="f" * 64)
        )
    elif mismatch == "initial":
        readings = scenario.initial.readings
        changed = replace(
            scenario,
            initial=replace(
                scenario.initial,
                readings=(replace(readings[0], value="changed-public-reading"), *readings[1:]),
            ),
        )
    elif mismatch == "world":
        changed = replace(scenario, world=replace(scenario.world, expected_answer="changed-answer"))
    elif mismatch == "requested_source":
        source = replace(source, content_digest="e" * 64, family_id="other-family")
    else:
        changed = source
    # Valid structure/digests cannot establish agreement with this exact request.
    record_digest(changed)
    runner.scenario_pool[(source.source_id, 7, "clean")] = changed
    effects = _scenario_effect_sentinels(monkeypatch, runner, constructor=False)
    before = _scenario_observables(runner)
    with pytest.raises(ValueError, match="scenario.*(cache|fixture|match)|source.*match"):
        runner._scenario(source, 7, selection="clean")
    assert runner.scenario_pool[(source.source_id, 7, "clean")] is changed
    assert _scenario_observables(runner) == before
    assert effects == []


@pytest.mark.parametrize(
    ("source_id", "selection"),
    [
        ("development:shortcut:0", "clean"),
        ("development:shortcut:0", None),
        ("development:payroll:0", None),
    ],
)
def test_scenario_cache_exact_reuse_preserves_object_and_accounting(
    monkeypatch: pytest.MonkeyPatch, source_id: str, selection: str | None
) -> None:
    protocol = search.finite_protocol(seed=7)
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    source = next(s for s in protocol.sources if s.source_id == source_id)
    scenario = runner._scenario(source, 7, selection=selection)
    effects = _scenario_effect_sentinels(monkeypatch, runner, constructor=False)
    before = _scenario_observables(runner)
    assert runner._scenario(source, 7, selection=selection) is scenario
    assert _scenario_observables(runner) == before
    assert effects == []


@pytest.mark.parametrize("prefix", ["empty", "populated"])
def test_public_scenario_cache_unchanged_zero_dispatch_preserves_run(
    scenario_cache_runs: dict[str, search.SearchRun], monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    run = scenario_cache_runs[prefix]
    runner = run.custody._runner
    retained = runner.__dict__.copy()
    original = tuple(runner.scenario_pool.items())
    effects = _scenario_effect_sentinels(monkeypatch, runner, constructor=True)
    try:
        again = search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
        assert again is not None
        assert again.semantic_digest == run.semantic_digest
        assert again.state.budget == run.state.budget
        assert again.batches == run.batches and again.captures == run.captures
        assert again.lineage == run.lineage
        assert tuple(runner.scenario_pool.items()) == original
        assert effects == []
    finally:
        runner.__dict__.update(retained)
