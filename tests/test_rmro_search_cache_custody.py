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
