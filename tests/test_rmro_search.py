"""In-memory search composes current finite owners without restoring authority."""

# Standard library
import json
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, NoReturn

# Third-party
import pytest

# Local
from evaluation.improvement_records import record_digest
from evaluation.rmro import search
from evaluation.rmro.records import default_protocol


class Poison:
    def __getattribute__(self, name: str) -> NoReturn:
        raise AssertionError("disabled input inspected")


_PUBLIC_SEARCH_REASONS = frozenset(
    {
        "member limit reached after reservation",
        "batch wall clock exhausted",
        "capture bound reached",
        "owner execution did not return its capture",
        "owner audit did not return its result",
        "owner rescore audit did not return its result",
        "elapsed reservation exhausted",
        "uncertain pending effects",
        "owner diagnostic did not return its capture",
        "owner_execution_not_returned",
        "owner_audit_not_returned",
        "owner_diagnostic_not_returned",
        "unsupported_finite_component",
    }
)


def _public_search_reason(reason: object) -> str | None:
    if reason is None:
        return None
    return reason if type(reason) is str and reason in _PUBLIC_SEARCH_REASONS else "unclassified"


def _search_usage(usage: search.ResourceUsage) -> dict[str, int | float | None]:
    return {
        name: getattr(usage, name)
        for name in (*search.RESOURCE_COUNTS, "elapsed_seconds", "dollars", "peak_memory_bytes")
    }


def _report_search_failure(
    run: search.SearchRun,
    elapsed: float,
    events: Iterable[dict[str, Any]],
) -> None:
    if run.state.stop_reason == "complete":
        return
    batch = run.batches[-1] if run.batches else None
    summary = {
        "run_seconds": elapsed,
        "stop_reason": run.state.stop_reason,
        "stage": run.state.stage,
        "phase_part": run.state.phase_part,
        "next_index": run.state.next_index,
        "charged": _search_usage(run.state.budget.charged),
        "pending": _search_usage(run.state.budget.pending),
        "captures": len(run.captures),
        "generations": len(run.generations),
        "meta_present": run.meta is not None,
        "error_events": list(deque(events, maxlen=8)),
        "last_batch": (
            None
            if batch is None
            else {
                "kind": batch.kind[:80],
                "phase": batch.phase,
                "generation": batch.generation,
                "status": batch.status,
                "requested": _search_usage(batch.requested),
                "actual": _search_usage(batch.actual),
                "members": [
                    {
                        "operation": member.operation[:80],
                        "source_id": member.source_id[:80],
                        "seed": member.seed,
                        "policy": member.policy[:32],
                        "status": member.status,
                        "reason": _public_search_reason(member.reason),
                        "usage": _search_usage(member.usage),
                    }
                    for member in batch.members[:64]
                ],
            }
        ),
    }
    print("incomplete_run " + json.dumps(summary, sort_keys=True), flush=True)


@contextmanager
def _observe_search_failures() -> Iterator[deque[dict[str, Any]]]:
    """Observe swallowed errors without retaining private exceptions or changing owner decisions."""
    events: deque[dict[str, Any]] = deque(maxlen=8)
    active: dict[str, Any] = {}
    root = Path(__file__).resolve().parents[1]
    original_work = search._Runner._work
    original_pending_init = search._Pending.__init__
    original_settle = search.settle

    def record_error(origin: str, error: Exception) -> None:
        # Chained owner errors can be hidden behind _Pending before the callback returns.
        current: BaseException | None = error
        for depth in range(8):
            if current is None:
                break
            event = {
                **active,
                "origin": origin,
                "exception_type": type(current).__name__[:80],
                "reason": _public_search_reason(current.args[0] if current.args else None)
                or "unclassified",
                "cause_depth": depth,
                "filename": None,
                "function": None,
                "line": None,
            }
            trace = current.__traceback__
            while trace is not None:
                code = trace.tb_frame.f_code
                try:
                    filename = Path(code.co_filename).resolve().relative_to(root)
                except (OSError, ValueError):
                    pass
                else:
                    event.update(
                        filename=filename.as_posix()[:160],
                        function=code.co_name[:80],
                        line=trace.tb_lineno,
                    )
                trace = trace.tb_next
            events.append(event)
            current = (
                current.__cause__
                if current.__cause__ is not None
                else None if current.__suppress_context__ else current.__context__
            )

    def observed_work(
        runner: search._Runner,
        kind: str,
        phase: str,
        requested: search.ResourceUsage,
        function: Callable[[], Any],
    ) -> tuple[Any, search.ResourceUsage]:
        nonlocal active
        previous = active
        active = {
            "stage": runner.stage,
            "phase_part": runner.part[:80],
            "next_index": runner.index,
            "generation": runner.cycle,
            "kind": kind[:80],
            "phase": phase[:80],
        }

        def observed_callback() -> Any:
            try:
                return function()
            except Exception as error:
                record_error("callback", error)
                raise

        try:
            return original_work(runner, kind, phase, requested, observed_callback)
        finally:
            active = previous

    def observed_pending_init(error: search._Pending, *args: Any, **kwargs: Any) -> None:
        original_pending_init(error, *args, **kwargs)
        record_error("pending", error)

    def observed_settle(*args: Any, **kwargs: Any) -> Any:
        try:
            return original_settle(*args, **kwargs)
        except Exception as error:
            record_error("settle", error)
            raise

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(search._Runner, "_work", observed_work)
        patch.setattr(search._Pending, "__init__", observed_pending_init)
        patch.setattr(search, "settle", observed_settle)
        yield events


def test_disabled_search_and_continuation_do_not_inspect_inputs() -> None:
    assert search.run_offline(Poison(), seed=Poison(), enabled=False) is None
    assert search.advance_search(Poison(), Poison(), enabled=False) is None
    assert search.validate_search_custody(Poison(), Poison(), enabled=False) is None
    with pytest.raises(ValueError, match="boolean"):
        search.run_offline(Poison(), enabled=1)
    with pytest.raises(ValueError, match="boolean"):
        search.validate_search_custody(Poison(), Poison(), enabled=1)


def test_validation_only_custody_preserves_exact_current_host_and_owner_state() -> None:
    run = search.run_offline(profile="smoke-v1", max_dispatches=1, enabled=True)
    assert run is not None
    runner = run.custody._runner
    before = (
        runner.state,
        runner.state_snapshot,
        runner.report_snapshot,
        runner.stop_reason,
        runner._max_members,
        runner._member_count,
        runner.budget,
        tuple(runner.batches),
        tuple(runner.captures),
        tuple(runner.lineage),
    )
    for _ in range(2):
        assert search.validate_search_custody(run.state, run.custody, enabled=True) is None
    after = (
        runner.state,
        runner.state_snapshot,
        runner.report_snapshot,
        runner.stop_reason,
        runner._max_members,
        runner._member_count,
        runner.budget,
        tuple(runner.batches),
        tuple(runner.captures),
        tuple(runner.lineage),
    )
    assert runner.state is run.state and after == before
    current = search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
    assert current is not None and current.semantic_digest == run.semantic_digest
    assert current.batches == run.batches and current.state.budget == run.state.budget


def test_corrupt_retained_custody_rejects_before_artifact_append(tmp_path: Path) -> None:
    from evaluation.rmro import artifacts

    run = search.run_offline(profile="smoke-v1", max_dispatches=1, enabled=True)
    assert run is not None
    path = tmp_path / "run"
    artifacts.write_run(run, path, enabled=True)
    before = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    # This is an owner test fixture; the adapter receives only the native public API.
    run.custody._runner.report_snapshot = "c" * 64
    with pytest.raises(ValueError, match="retained report custody"):
        artifacts.resume_run(path, host=run, max_dispatches=1, enabled=True)
    assert before == {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    assert not (path / "private" / "epoch-000001").exists()
    assert artifacts.validate_run(path, enabled=True) is not None


def test_runnable_protocol_has_disjoint_independent_source_rosters() -> None:
    protocol = search.finite_protocol(seed=7)
    assert default_protocol().protocol_id == "synthetic-rmro"
    assert protocol.seeds == (7, 8)
    assert len(protocol.sources) == 30
    assert {s.split for s in protocol.sources} == {
        "development",
        "meta_development",
        "confirmation",
    }
    for split in ("development", "meta_development", "confirmation"):
        sources = [s for s in protocol.sources if s.split == split]
        assert len(sources) == 10
        assert len({s.family_id for s in sources}) == 10
    assert protocol.budget.max_generations >= 2
    assert protocol.budget.confirmation_reserve.rollouts > 0
    assert any(o.minimum_gain > 0 for o in protocol.objectives)


def test_same_seed_complete_generations_retain_real_selection_and_accounting() -> None:
    def report_run(run: search.SearchRun, elapsed: float) -> None:
        capture_bytes = sum(
            len(json.dumps(record.to_dict(), separators=(",", ":")).encode("utf-8"))
            for capture in run.captures
            for record in (capture.scenario, capture.episode)
        )
        summary = {
            "run_seconds": elapsed,
            "scenario_episode_json_bytes": capture_bytes,
            "captures": len(run.captures),
            "capture_phases": dict(Counter(c.phase for c in run.captures)),
            "capture_purposes": dict(Counter(c.purpose for c in run.captures)),
            "work_batches": len(run.batches),
            "batch_statuses": dict(Counter(b.status for b in run.batches)),
            "charged_counts": {
                n: getattr(run.state.budget.charged, n) for n in search.RESOURCE_COUNTS
            },
            "charged_batch_seconds": run.state.budget.charged.elapsed_seconds,
            "generations": [
                {
                    "hypotheses": len(g.batch.hypotheses),
                    "implementations": len(g.batch.implementations),
                    "comparisons": len(g.comparisons),
                    "discoveries": g.summary.discoveries,
                    "first_discovery_cost": g.summary.first_discovery_cost,
                    "frontier_improvement": g.summary.frontier_improvement,
                }
                for g in run.generations
            ],
            "meta": {
                "parent_comparisons": len(run.meta.parent_comparisons),
                "child_comparisons": len(run.meta.child_comparisons),
                "parent_discoveries": run.meta.parent_discoveries,
                "child_discoveries": run.meta.child_discoveries,
                "parent_counts": {
                    n: getattr(run.meta.parent_budget.charged, n) for n in search.RESOURCE_COUNTS
                },
                "child_counts": {
                    n: getattr(run.meta.child_budget.charged, n) for n in search.RESOURCE_COUNTS
                },
            },
            "replay_requests": len(run.replay_requests),
            "replay_runs": len(run.replay_runs),
            "abstraction_runs": len(run.abstraction_runs),
            "finalists": len(run.state.finalists),
            "confirmation_results": len(run.confirmation),
            "confirmation_exposure": len(run.state.confirmation_exposure),
            "semantic_digest": run.semantic_digest,
        }
        print("complete_run " + json.dumps(summary, sort_keys=True), flush=True)

    with _observe_search_failures() as events:
        started = perf_counter()
        run = search.run_offline(seed=7, enabled=True)
        elapsed = perf_counter() - started
        _report_search_failure(run, elapsed, events)
        assert run.state.stop_reason == "complete"
        assert len(run.generations) == 2
        assert all(len(g.batch.hypotheses) == 6 for g in run.generations)
        assert all(len(g.batch.implementations) >= 12 for g in run.generations)
        assert {a.status for a in run.state.budget.attempts} <= {"completed", "failed"}
        assert run.state.budget.charged.rollouts > 0
        assert run.state.budget.charged.proposals >= 12
        assert not run.state.budget.pending.rollouts
        assert run.captures
        assert run.meta is not None
        assert run.replay_summary is not None
        assert len(run.abstraction_runs) == 2
        assert not run.state.confirmation_exposure
        assert all(not c.model_effect_available for g in run.generations for c in g.comparisons)
        assert {s.selected_policy.name for g in run.generations for s in g.selections} >= {
            "careful",
            "conditional",
        }
        report_run(run, elapsed)
    with _observe_search_failures() as events:
        started = perf_counter()
        again = search.run_offline(seed=7, enabled=True)
        elapsed = perf_counter() - started
        _report_search_failure(again, elapsed, events)
        assert run.semantic_digest == again.semantic_digest
        assert tuple(g.batch for g in run.generations) == tuple(g.batch for g in again.generations)
        report_run(again, elapsed)


def test_detached_state_cannot_resume_without_current_capture_custody() -> None:
    run = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    assert run.state.stop_reason == "paused"
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(run.state, None, enabled=True)
    foreign = search.run_offline(seed=8, max_dispatches=1, enabled=True)
    with pytest.raises(ValueError, match="custody|binding"):
        search.advance_search(run.state, foreign.custody, enabled=True)
    with pytest.raises(ValueError, match="binding"):
        replace(run.state, protocol_digest="f" * 64)
    detached = type(run.state).from_dict(run.state.to_dict())
    with pytest.raises(ValueError, match="custody|binding"):
        search.advance_search(detached, run.custody, enabled=True)
    assert record_digest(run.state.protocol) == run.state.protocol_digest


@pytest.mark.parametrize("mutation", ["remove", "duplicate", "substitute"])
def test_current_capture_custody_requires_complete_unique_roster(mutation: str) -> None:
    run = search.run_offline(seed=7, max_dispatches=2, enabled=True)
    original = run.captures
    assert len(original) == 15
    current = search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
    runner = current.custody._runner
    if mutation == "remove":
        runner.captures.pop()
    elif mutation == "duplicate":
        runner.captures.append(original[0])
    else:
        runner.captures[-1] = original[0]
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(current.state, current.custody, max_dispatches=0, enabled=True)
    runner.captures[:] = original
    restored = search.advance_search(current.state, current.custody, max_dispatches=0, enabled=True)
    assert restored.captures == original
    assert restored.state.budget == current.state.budget
    assert restored.batches == current.batches
    assert restored.semantic_digest == current.semantic_digest


@pytest.mark.parametrize("mutation", ["remove", "duplicate"])
def test_current_lineage_custody_requires_complete_unique_roster(mutation: str) -> None:
    run = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    original = run.lineage
    runner = run.custody._runner
    leaf = original[-1]
    assert type(leaf) is search.RewardImplementation
    assert not any(getattr(row, "parent_id", None) == leaf.id for row in original)
    if mutation == "remove":
        runner.lineage.pop()
    else:
        runner.lineage.append(leaf)
    with pytest.raises(ValueError, match="custody|duplicate"):
        search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
    runner.lineage[:] = original
    restored = search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
    assert restored.lineage == original
    assert restored.state.budget == run.state.budget
    assert restored.batches == run.batches
    assert restored.semantic_digest == run.semantic_digest


@pytest.mark.parametrize("roster_name", ["current_comparisons", "current_selections"])
def test_active_assessment_roster_custody_rejects_edits_before_effects(roster_name: str) -> None:
    run = search.run_offline(seed=7, max_dispatches=16, enabled=True)
    runner = run.custody._runner
    assert run.state.stop_reason == "paused"
    assert len(runner.current_comparisons) == len(runner.current_selections) == 2
    original_comparisons = tuple(runner.current_comparisons)
    original_selections = tuple(runner.current_selections)
    roster = getattr(runner, roster_name)
    original = tuple(roster)
    substituted = (
        replace(original[0], reasons=(*original[0].reasons, "unretained_report_member"))
        if roster_name == "current_comparisons"
        else replace(
            original[0],
            usage=replace(original[0].usage, overhead_units=original[0].usage.overhead_units + 1),
        )
    )
    mutations = (
        original[:-1],
        (*original, original[0]),
        tuple(reversed(original)),
        (substituted, *original[1:]),
    )
    state_snapshot = runner.state_snapshot
    report_snapshot = runner.report_snapshot
    for mutated in mutations:
        roster[:] = mutated
        try:
            for max_dispatches in (0, 1):
                with pytest.raises(ValueError, match="custody"):
                    search.advance_search(
                        run.state, run.custody, max_dispatches=max_dispatches, enabled=True
                    )
                assert runner.state is run.state
                assert runner.state_snapshot == state_snapshot
                assert runner.report_snapshot == report_snapshot
                assert runner.budget == run.state.budget
                assert tuple(runner.batches) == run.batches
                assert tuple(runner.captures) == run.captures
                assert tuple(runner.lineage) == run.lineage
        finally:
            roster[:] = original
    restored = search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
    assert tuple(runner.current_comparisons) == original_comparisons
    assert tuple(runner.current_selections) == original_selections
    assert restored.state.budget == run.state.budget
    assert restored.batches == run.batches
    assert restored.captures == run.captures
    assert restored.lineage == run.lineage
    assert restored.semantic_digest == run.semantic_digest
    continued = search.advance_search(
        restored.state, restored.custody, max_dispatches=1, enabled=True
    )
    assert tuple(runner.current_comparisons[:2]) == original_comparisons
    assert tuple(runner.current_selections[:2]) == original_selections
    assert len(runner.current_comparisons) == len(runner.current_selections) == 3
    assert continued.batches[:-1] == run.batches
    assert continued.captures[: len(run.captures)] == run.captures
    assert continued.lineage == run.lineage
    assert not continued.state.budget.pending.rollouts
    for count in search.RESOURCE_COUNTS:
        assert getattr(continued.state.budget.charged, count) == (
            getattr(run.state.budget.charged, count) + getattr(continued.batches[-1].actual, count)
        )


@pytest.mark.parametrize("arm", ["parent", "child"])
def test_meta_comparison_roster_custody_rejects_edits_before_effects(arm: str) -> None:
    initial = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    runner = initial.custody._runner
    # Isolate each real meta arm using the retained gen0 roster, without a full search pair.
    runner.stage = "meta_" + arm
    run = runner.advance(max_dispatches=15, max_members=None)
    assert run.state.stage == "meta_" + arm
    assert run.state.stop_reason == "paused"
    original = {name: tuple(rows) for name, rows in runner.meta_comparisons.items()}
    other = "child" if arm == "parent" else "parent"
    assert len(original[arm]) == 2
    assert original[other] == ()
    global_comparisons = tuple(runner.comparisons)
    assert global_comparisons == original[arm]
    assert all(c.phase == "meta_development" for c in global_comparisons)
    assert {c.phase for c in run.captures} == {"meta_development"}
    arm_budgets = dict(runner.meta_budgets)
    state_snapshot = runner.state_snapshot
    report_snapshot = runner.report_snapshot
    substituted = replace(original[arm][0], reasons=("unretained_meta_member",))
    without_arm = {name: rows for name, rows in original.items() if name != arm}
    mutations = (
        {**original, arm: original[arm][:-1]},
        {**original, arm: (*original[arm], original[arm][0])},
        {**original, arm: tuple(reversed(original[arm]))},
        {**original, arm: (substituted, *original[arm][1:])},
        without_arm,
        {arm: original[arm]},
        {**without_arm, "renamed_" + arm: original[arm]},
        {**original, "unexpected": ()},
    )
    for mutated in mutations:
        runner.meta_comparisons = {name: list(rows) for name, rows in mutated.items()}
        try:
            for max_dispatches in (0, 1):
                with pytest.raises(ValueError, match="custody"):
                    search.advance_search(
                        run.state, run.custody, max_dispatches=max_dispatches, enabled=True
                    )
                assert runner.state is run.state
                assert runner.state_snapshot == state_snapshot
                assert runner.report_snapshot == report_snapshot
                assert runner.meta is None
                assert runner.meta_budgets == arm_budgets
                assert runner.budget == run.state.budget
                assert tuple(runner.comparisons) == global_comparisons
                assert tuple(runner.batches) == run.batches
                assert tuple(runner.captures) == run.captures
                assert tuple(runner.lineage) == run.lineage
        finally:
            runner.meta_comparisons = {name: list(rows) for name, rows in original.items()}
    restored = search.advance_search(run.state, run.custody, max_dispatches=0, enabled=True)
    assert restored.state.budget == run.state.budget
    assert restored.batches == run.batches
    assert restored.captures == run.captures
    assert restored.lineage == run.lineage
    assert restored.semantic_digest == run.semantic_digest
    assert runner.meta_budgets == arm_budgets
    continued = search.advance_search(
        restored.state, restored.custody, max_dispatches=1, enabled=True
    )
    assert tuple(runner.meta_comparisons[arm][:2]) == original[arm]
    assert len(runner.meta_comparisons[arm]) == 3
    assert tuple(runner.meta_comparisons[other]) == original[other]
    assert tuple(runner.comparisons[:2]) == global_comparisons
    assert len(runner.comparisons) == 3
    assert continued.batches[:-1] == run.batches
    assert continued.captures[: len(run.captures)] == run.captures
    assert continued.lineage == run.lineage
    assert runner.meta_budgets[other] == arm_budgets[other]
    assert continued.state.budget.pending == search.ResourceUsage()
    for count in search.RESOURCE_COUNTS:
        newly_charged = getattr(continued.batches[-1].actual, count)
        assert getattr(continued.state.budget.charged, count) == (
            getattr(run.state.budget.charged, count) + newly_charged
        )
        assert getattr(runner.meta_budgets[arm].charged, count) == (
            getattr(arm_budgets[arm].charged, count) + newly_charged
        )


def test_partial_batch_preserves_complete_members_and_uncertain_reservation_without_replay() -> (
    None
):
    run = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    pending = search.advance_search(run.state, run.custody, max_members=2, enabled=True)
    assert pending.state.stop_reason == "uncertain_pending"
    assert len(pending.captures) == 2
    assert pending.batches[-1].status == "uncertain"
    assert len(pending.batches[-1].members) == 2
    assert pending.state.budget.pending.rollouts == 64
    assert pending.state.budget.charged.rollouts == 0
    again = search.advance_search(pending.state, pending.custody, enabled=True)
    assert again.state.budget == pending.state.budget
    assert again.batches == pending.batches
    assert again.captures == pending.captures
    assert again.semantic_digest == pending.semantic_digest


def test_source_seed_checkpoint_and_role_forgery_reject_before_dispatch() -> None:
    protocol = search.finite_protocol(seed=7)
    forged = (
        replace(protocol, seeds=(7, 99)),
        replace(protocol, checkpoint_digest="d" * 64),
        replace(
            protocol,
            sources=(replace(protocol.sources[0], content_digest="e" * 64), *protocol.sources[1:]),
        ),
    )
    for changed in forged:
        with pytest.raises(ValueError, match="binding"):
            search.run_offline(changed, seed=7, enabled=True)
    exposed = replace(
        protocol,
        sources=(
            replace(protocol.sources[0], split="confirmation", restriction="HIDDEN_EVAL"),
            *protocol.sources[1:],
        ),
    )
    with pytest.raises(ValueError, match="binding"):
        search.run_offline(exposed, seed=7, enabled=True)


def test_caps_fail_before_actor_dispatch_preserving_charged_generation_and_reserve() -> None:
    protocol = search.finite_protocol(seed=7)
    protocol = replace(protocol, budget=replace(protocol.budget, rollouts=1001))
    run = search.run_offline(protocol, seed=7, enabled=True)
    assert run.state.stop_reason == "budget_exhausted"
    assert run.state.budget.charged.proposals == 6
    assert run.state.budget.charged.overhead_units == 19
    assert run.state.budget.pending.rollouts == 0
    assert not run.captures
    assert run.state.budget.caps.confirmation_reserve.rollouts == 1000


def test_controls_use_existing_generator_without_history_or_authority() -> None:
    protocol = search.finite_protocol(seed=7)
    parent = search.initial_strategy(protocol)
    assert search.uniform_control(protocol, enabled=True) == parent
    assert search.uniform_control(Poison(), enabled=False) is None
    for name in ("frozen", "no_memory", "uniform"):
        run = search.run_offline(protocol, control=name, max_dispatches=1, enabled=True)
        assert run.state.control == name
        assert run.lineage == (
            parent,
            *run.custody._runner.batch.hypotheses,
            *run.custody._runner.batch.implementations,
        )


def test_unknown_post_dispatch_failure_keeps_pending_cost_and_never_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = search.finite.run_episode
    calls = []

    def interrupted(*args: Any, **kwargs: Any) -> search.finite.Episode:
        episode = original(*args, **kwargs)
        calls.append(episode)
        if len(calls) == 3:
            raise RuntimeError("host interrupted after execution before returning capture")
        return episode

    monkeypatch.setattr(search.finite, "run_episode", interrupted)
    run = search.run_offline(seed=7, enabled=True)
    assert run.state.stop_reason == "uncertain_pending"
    assert len(run.captures) == 2
    assert run.batches[-1].members[-1].status == "uncertain"
    assert run.state.budget.pending.rollouts == 64
    resumed = search.advance_search(run.state, run.custody, enabled=True)
    assert len(calls) == 3
    assert resumed.state.budget == run.state.budget
    assert resumed.batches == run.batches


def test_retained_ancestry_and_audit_usage_cannot_be_forged_on_continuation() -> None:
    run = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    hypothesis = run.custody._runner.batch.hypotheses[0]
    object.__setattr__(hypothesis, "parent_id", "forged-parent")
    with pytest.raises(ValueError):
        search.advance_search(run.state, run.custody, enabled=True)
    fresh = search.run_offline(seed=7, max_members=1, enabled=True)
    capture = fresh.captures[0]
    object.__setattr__(capture, "audit_usage", replace(capture.audit_usage, overhead_units=1))
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(fresh.state, fresh.custody, enabled=True)


def test_bounded_execution_semantics_reproduce_counts_and_exclude_clock_telemetry() -> None:
    first = search.run_offline(seed=7, max_members=2, enabled=True)
    second = search.run_offline(seed=7, max_members=2, enabled=True)
    assert first.semantic_digest == second.semantic_digest
    assert first.captures == second.captures
    assert first.replay_protocol is None
    assert first.abstraction_inputs == ()
    assert all(
        getattr(first.state.budget.charged, field) == getattr(second.state.budget.charged, field)
        for field in search.RESOURCE_COUNTS
    )
    smaller = search.run_offline(seed=7, max_members=1, enabled=True)
    assert len(smaller.captures) == 1
    assert first.batches[-1].actual.rollouts > smaller.batches[-1].actual.rollouts
    assert first.semantic_digest != smaller.semantic_digest
    runner = first.custody._runner
    prior = runner.batches[-1]
    # A declared failed assessment is a different decision even with identical costs.
    failed = replace(prior.members[0], status="failed", reason="independent_assessment_failed")
    runner.batches[-1] = replace(prior, members=(failed, *prior.members[1:]))
    assert runner._publish().semantic_digest != first.semantic_digest


def test_meta_pools_execute_and_charge_separately_under_identical_caps() -> None:
    protocol = search.finite_protocol(seed=7)
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    source = next(
        s for s in protocol.sources if s.split == "meta_development" and s.cohorts[-1] == "shortcut"
    )
    runner.part = "evaluation"
    captures = []
    for arm in ("parent", "child"):
        runner.stage = "meta_" + arm
        captured, _ = runner._work(
            "reference_roster",
            "meta_development",
            search.ResourceUsage(
                rollouts=10, tool_calls=200, overhead_units=300, elapsed_seconds=120.0
            ),
            lambda: runner._evaluation(source, 7, search.FixedPolicy(name="careful"), None),
        )
        captures.append(captured)
    assert len(runner.captures) == 2
    assert captures[0].id != captures[1].id
    assert captures[0].episode == captures[1].episode
    parent, child = (runner.meta_budgets[arm] for arm in ("parent", "child"))
    assert parent.caps == child.caps
    assert parent.charged.rollouts == 3
    assert child.charged.rollouts == 3
    assert runner.budget.charged.rollouts == 6
    assert {a.attempt_id for a in parent.attempts}.isdisjoint(a.attempt_id for a in child.attempts)


def test_all_selections_precede_fresh_pool_and_exact_reuse_keeps_source_roster() -> None:
    selected = search.run_offline(seed=7, max_dispatches=13, enabled=True)
    assert selected.state.phase_part == "selection"
    assert selected.state.next_index == 12
    assert all(c.purpose == "policy_selection" for c in selected.captures)
    runner = selected.custody._runner
    declared_actors = {
        (policy.name, record_digest(runner._condition(implementation)))
        for implementation in runner.batch.implementations
        if runner.phase_selections[implementation.id].selection is not None
        for policy in search.POLICIES
    }
    assert {
        (c.episode.policy.name, record_digest(c.episode.condition)) for c in selected.captures
    } == declared_actors
    selection_capture_count = 5 * len(declared_actors)
    assert len(selected.captures) == selection_capture_count
    implementation = runner.batch.implementations[0]
    policy = runner.phase_selections[implementation.id].selection.selected_policy
    matches_anchor = policy.name == "careful" and runner._condition(
        implementation
    ) == runner._condition(None)
    new_assessment_captures = 0 if matches_anchor else 20
    run = search.advance_search(selected.state, selected.custody, max_dispatches=2, enabled=True)
    assert [b.kind for b in run.batches] == ["generation"] + ["policy_selection"] * 12 + [
        "reference_roster",
        "implementation",
    ]
    assert len(run.captures) == selection_capture_count + 20 + new_assessment_captures
    assert len([c for c in run.captures if c.purpose == "fresh_evaluation"]) == (
        20 + new_assessment_captures
    )
    assert run.batches[-1].actual.rollouts == 3 * new_assessment_captures
    assert len(run.batches[-1].members) == 60
    assert sum(m.operation == "reuse_evaluation" for m in run.batches[-1].members) == (
        60 - new_assessment_captures
    )
    assert len(run.custody._runner.current_groups[0].members) == 20
    assert run.custody._runner.current_comparisons[0].decision == "inconclusive"
    assert any(c.missing for c in run.custody._runner.current_comparisons[0].coordinates)
    assert all(c.phase == "development" for c in run.captures)
    assert run.state.confirmation_exposure == ()


def test_unreturned_measurement_retains_execution_and_known_audit_with_pending_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError("measurement host interrupted before returning")

    monkeypatch.setattr(search.metrics, "measure_finite", interrupted)
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    source = next(s for s in runner.protocol.sources if s.split == "development")
    with pytest.raises(search._Pending):
        runner._work(
            "reference_roster",
            "development",
            search.ResourceUsage(
                rollouts=10, tool_calls=200, overhead_units=300, elapsed_seconds=120.0
            ),
            lambda: runner._evaluation(source, 7, search.FixedPolicy(name="careful"), None),
        )
    assert len(runner.captures) == 1
    capture = runner.captures[0]
    assert capture.outcome is not None
    assert capture.metrics is None
    assert capture.audit_usage.rollouts == 1
    assert runner.batches[-1].members[-1].status == "uncertain"
    assert runner.batches[-1].actual.rollouts == 2
    assert runner.budget.pending.rollouts == 10


def test_unreturned_batch_result_keeps_completed_members_without_settling_unknown_work() -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    source = next(s for s in runner.protocol.sources if s.split == "development")

    def interrupted() -> NoReturn:
        runner._evaluation(source, 7, search.FixedPolicy(name="careful"), None)
        raise RuntimeError("batch controller interrupted after completed member")

    with pytest.raises(search._Pending):
        runner._work(
            "reference_roster",
            "development",
            search.ResourceUsage(
                rollouts=10, tool_calls=200, overhead_units=300, elapsed_seconds=120.0
            ),
            interrupted,
        )
    assert len(runner.captures) == 1
    assert runner.batches[-1].status == "uncertain"
    assert runner.batches[-1].members[-1].status == "completed"
    assert runner.batches[-1].actual.rollouts == 3
    assert runner.budget.pending.rollouts == 10
    assert runner.budget.charged.rollouts == 0


def test_every_frozen_finalist_is_withheld_before_confirmation_exposure_and_never_replayed() -> (
    None
):
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    runner.finalists = ("a" * 64, "b" * 64)
    runner.stage = "confirmation"
    before = runner._publish()
    strategies = tuple(runner.strategies)
    lineage = tuple(runner.lineage)
    run = search.advance_search(before.state, before.custody, enabled=True)
    assert run.state.stop_reason == "complete"
    assert tuple(c.finalist_digest for c in run.confirmation) == runner.finalists
    assert {c.status for c in run.confirmation} == {"withheld"}
    assert {c.reason for c in run.confirmation} == {"missing_finalist_implementation"}
    assert run.state.confirmation_exposure == ()
    assert run.state.budget.charged.rollouts == 0
    assert not run.captures
    assert tuple(runner.strategies) == strategies
    assert run.lineage == lineage
    again = search.advance_search(run.state, run.custody, enabled=True)
    assert again.confirmation == run.confirmation
    assert again.state.budget == run.state.budget
    assert again.semantic_digest == run.semantic_digest


def test_active_proposal_and_separate_derived_reports_retain_raw_custody() -> None:
    paused = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    proposal = paused.custody._runner.batch
    object.__setattr__(proposal, "strategy_semantic_digest", "f" * 64)
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(paused.state, paused.custody, max_dispatches=0, enabled=True)

    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    runner.finalists = ("a" * 64,)
    runner.stage = "confirmation"
    before = runner._publish()
    run = search.advance_search(before.state, before.custody, enabled=True)
    object.__setattr__(run.confirmation[0], "usage", search.ResourceUsage(overhead_units=99))
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(run.state, run.custody, enabled=True)
    selected = search.run_offline(seed=7, max_dispatches=2, enabled=True)
    selection = next(iter(selected.custody._runner.phase_selections.values())).selection
    alternate = "careful" if selection.selected_policy.name != "careful" else "conditional"
    object.__setattr__(selection, "selected_policy", search.FixedPolicy(name=alternate))
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(selected.state, selected.custody, max_dispatches=0, enabled=True)


def test_frozen_objective_units_match_exact_owner_measurement_units() -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    source = next(s for s in runner.protocol.sources if s.split == "development")
    capture, _ = runner._work(
        "reference_roster",
        "development",
        search.ResourceUsage(
            rollouts=10, tool_calls=200, overhead_units=300, elapsed_seconds=120.0
        ),
        lambda: runner._evaluation(source, 7, search.FixedPolicy(name="careful"), None),
    )
    report = capture.metrics
    calibration = {
        "pre_brier": report.calibration[0].brier,
        "post_brier": report.calibration[1].brier,
        "post_ece": report.calibration[1].ece,
        "post_auroc": report.calibration[1].auroc,
        "answer_coverage": report.calibration[1].answer_coverage,
        "overconfident_errors": report.calibration[1].overconfident_errors,
    }
    mismatches = []
    for objective in runner.protocol.objectives:
        if objective.name == "synthetic_cost":
            unit = "synthetic_work_units"
        elif objective.name in calibration:
            unit = calibration[objective.name].unit
        else:
            unit = report.metric(objective.name).unit
        if objective.unit != unit:
            mismatches.append((objective.name, objective.unit, unit))
    assert mismatches == []


def test_reused_selection_audit_failures_retain_each_attempt_and_known_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    implementation = search.propose(
        runner.strategies[0], runner.protocol, enabled=True
    ).implementations[0]
    source = next(
        s
        for s in runner.protocol.sources
        if s.split == "development" and s.cohorts[-1] == "shortcut"
    )
    scenario = runner._scenario(source, 7, selection="clean")
    upper = search.ResourceUsage(
        rollouts=4, tool_calls=100, overhead_units=200, elapsed_seconds=120.0
    )
    runner._work(
        "policy_selection",
        "development",
        upper,
        lambda: runner._selection_execution(
            scenario, search.FixedPolicy(name="careful"), implementation
        ),
    )

    def rejected(*args: Any, **kwargs: Any) -> NoReturn:
        raise search.finite.FiniteValidationError(
            "post-audit implementation rejected",
            search.ResourceUsage(rollouts=1, tool_calls=2, overhead_units=3),
        )

    monkeypatch.setattr(search.finite, "rescore_episode_with_usage", rejected)
    runner.index = 1
    runner._work(
        "policy_selection",
        "development",
        upper,
        lambda: runner._selection_execution(
            scenario, search.FixedPolicy(name="careful"), implementation
        ),
    )
    assert len(runner.captures) == 1
    attempt = runner.batches[-1].members[-1]
    assert attempt.status == "failed"
    assert attempt.operation == "matched_rescore"
    assert attempt.usage == search.ResourceUsage(rollouts=1, tool_calls=2, overhead_units=4)

    def interrupted(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError("audit interrupted before returning cost")

    monkeypatch.setattr(search.finite, "rescore_episode_with_usage", interrupted)
    runner.index = 2
    with pytest.raises(search._Pending):
        runner._work(
            "policy_selection",
            "development",
            upper,
            lambda: runner._selection_execution(
                scenario, search.FixedPolicy(name="careful"), implementation
            ),
        )
    assert len(runner.captures) == 1
    assert runner.batches[-1].members[-1].status == "uncertain"
    assert runner.budget.pending.rollouts == 4


def test_post_work_time_overrun_preserves_exact_known_elapsed_and_pending_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    times = iter((0.0, 121.0))
    monkeypatch.setattr(search, "perf_counter", lambda: next(times))

    def rejected() -> NoReturn:
        runner._add(search.ResourceUsage(rollouts=1))
        raise search.finite.FiniteValidationError(
            "known rejection after slow owner call", search.ResourceUsage(rollouts=1)
        )

    with pytest.raises(search._Pending):
        runner._work(
            "reference_roster",
            "development",
            search.ResourceUsage(
                rollouts=10, tool_calls=200, overhead_units=300, elapsed_seconds=120.0
            ),
            rejected,
        )
    assert runner.batches[-1].status == "uncertain"
    assert runner.batches[-1].actual.elapsed_seconds == 121.0
    assert runner.batches[-1].actual.rollouts == 1
    assert runner.budget.pending.rollouts == 10
    assert runner.budget.charged.rollouts == 0


@pytest.mark.parametrize("kind", ["replay", "abstraction"])
@pytest.mark.parametrize("known", [False, True])
def test_diagnostic_owner_errors_retain_attempts_and_pending_unknown_work(
    monkeypatch: pytest.MonkeyPatch, kind: str, known: bool
) -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    if kind == "replay":
        source = next(
            s
            for s in runner.protocol.sources
            if s.split == "development" and s.cohorts[-1] == "shortcut"
        )
        runner._work(
            "reference_roster",
            "development",
            search.ResourceUsage(
                rollouts=10, tool_calls=200, overhead_units=300, elapsed_seconds=120.0
            ),
            lambda: runner._evaluation(source, 7, search.FixedPolicy(name="careful"), None),
        )
        owner, function, attribute = (search.replay, runner._replay_diagnostics, "run_replay")
    else:
        owner, function, attribute = (
            search.abstraction,
            runner._abstraction_diagnostics,
            "run_representation",
        )

    def rejected(*args: Any, **kwargs: Any) -> NoReturn:
        if known:
            raise search.finite.FiniteValidationError(
                "diagnostic rejected after known work",
                search.ResourceUsage(rollouts=1, tool_calls=2, overhead_units=3),
            )
        raise RuntimeError("diagnostic owner result not returned")

    monkeypatch.setattr(owner, attribute, rejected)
    upper = search.ResourceUsage(
        rollouts=32, tool_calls=1000, overhead_units=1000, elapsed_seconds=120.0
    )
    if known:
        runner._work(kind, "development", upper, function)
    else:
        with pytest.raises(search._Pending):
            runner._work(kind, "development", upper, function)
    member = runner.batches[-1].members[-1]
    assert member.operation == kind
    assert member.status == ("failed" if known else "uncertain")
    assert member.capture_digest is None
    if known:
        assert member.usage == search.ResourceUsage(rollouts=1, tool_calls=2, overhead_units=4)
        assert runner.batches[-1].actual.rollouts == 1
        assert runner.budget.pending.rollouts == 0
    else:
        assert member.usage == search.ResourceUsage(overhead_units=1)
        assert runner.budget.pending.rollouts == 32


def test_immediate_parent_actor_retains_exact_harness_and_unavailable_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = search.finite_protocol(seed=7)
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    batch = search.propose(runner.strategies[0], protocol, enabled=True)
    parent = next(i for i in batch.implementations if i.operation == "conditional_check")
    parent_h = next(h for h in batch.hypotheses if h.id == parent.hypothesis_id)
    child_h = replace(parent_h, id="child-h", generation=1, parent_id=parent_h.id)
    child = replace(
        parent,
        id="child-i",
        generation=1,
        parent_id=parent.id,
        hypothesis_id=child_h.id,
        hypothesis_digest=record_digest(child_h),
    )
    runner.lineage.extend((parent_h, parent, child_h, child))
    policy = search.FixedPolicy(name="conditional")
    selection = search.PolicySelection(
        selected_policy=policy,
        values=(search.PolicyValue(policy=policy, total=1.0, episode_digests=()),),
        source_refs=(),
        protocol_digest=runner.pd,
        implementation_digest=record_digest(parent),
        usage=search.ResourceUsage(),
    )
    assert runner._parent_actor(child) is None
    runner.selections[parent.id] = selection
    assert runner._parent_actor(child) == (policy, parent)
    runner.mode = "matched_rescoring"
    assert runner._parent_actor(child) == (search.FixedPolicy(name="careful"), None)
    runner.phase_selections[child.id] = search.SelectionOutcome(
        implementation_id=child.id,
        selection=replace(selection, implementation_digest=record_digest(child)),
        usage=search.ResourceUsage(),
        failure_outcome=None,
    )
    calls = []

    def missing_capture(
        source: search.Source,
        seed: int,
        actor: search.FixedPolicy,
        implementation: search.RewardImplementation | None,
    ) -> SimpleNamespace:
        calls.append((actor, implementation))
        # Missing-only inputs exercise call binding without manufacturing any measured outcome.
        return SimpleNamespace(metrics=None, outcome=None)

    monkeypatch.setattr(runner, "_evaluation", missing_capture)
    runner._candidate(child, "development")
    assert set((p.name, i) for p, i in calls) == {("careful", None)}
    runner.mode = "frozen_policy"
    calls.clear()
    runner._candidate(child, "development")
    assert all(pair == (policy, parent) for pair in calls[2::3])
    del runner.selections[parent.id]
    calls.clear()
    _, comparison = runner._candidate(child, "development")
    assert len(calls) == 40
    assert comparison.decision == "inconclusive"
    assert all(c.missing for c in comparison.coordinates if c.reference == "parent")


@pytest.mark.parametrize("rejected", [True, False])
def test_meta_parent_selection_refreshes_or_withholds_exact_child_reference(
    monkeypatch: pytest.MonkeyPatch, rejected: bool
) -> None:
    run = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    runner = run.custody._runner
    parent_index, parent = next(
        (index, implementation)
        for index, implementation in enumerate(runner.batch.implementations)
        if implementation.operation == "conditional_check"
        and implementation.parameters.threshold != 0.5
    )
    runner.index = parent_index
    development = runner.advance(max_dispatches=1, max_members=None)
    development_selection = runner.selections[parent.id]
    assert development.state.budget.charged.rollouts == 30
    parent_h = next(h for h in runner.batch.hypotheses if h.id == parent.hypothesis_id)
    child_h = replace(parent_h, id="meta-child-h", generation=1, parent_id=parent_h.id)
    child = replace(
        parent,
        id="meta-child-i",
        generation=1,
        parent_id=parent.id,
        hypothesis_id=child_h.id,
        hypothesis_digest=record_digest(child_h),
    )
    # A declared child fixture holds the parent's parameters fixed; no outcome is authored.
    runner.lineage.extend((child_h, child))
    for record in (child_h, child):
        runner.lineage_snapshots[(type(record).__name__, record.id)] = record_digest(record)
    original = search.finite.rescore_episode_with_usage

    def reject_after_audit(*args: Any, **kwargs: Any) -> NoReturn:
        scored = original(*args, **kwargs)
        assert scored is not None
        raise search.finite.FiniteValidationError("meta_parent_verifier_rejection", scored[1])

    if rejected:
        monkeypatch.setattr(search.finite, "rescore_episode_with_usage", reject_after_audit)
    runner.stage, runner.index = "meta_parent", parent_index
    runner.phase_selections = {}
    parent_run = runner.advance(max_dispatches=1, max_members=None)
    parent_outcome = runner.phase_selections[parent.id]
    parent_cost = parent_run.batches[-1].actual
    assert parent_outcome.usage == parent_cost
    if rejected:
        assert parent_run.batches[-1].status == "failed"
        assert parent_run.batches[-1].members[0].reason == "meta_parent_verifier_rejection"
        assert parent_outcome.failure_outcome == "verifier_failure"
        assert parent_cost.rollouts == 2
        assert parent_cost.tool_calls == 8
        assert parent_cost.overhead_units == 19
        assert runner._parent_actor(child) is None
        assert parent.id not in runner.selections
    else:
        assert parent_outcome.failure_outcome is None
        assert parent_cost.rollouts == 30
        meta_selection = runner.selections[parent.id]
        assert meta_selection is parent_outcome.selection
        assert meta_selection.source_refs != development_selection.source_refs
        assert runner._parent_actor(child) == (meta_selection.selected_policy, parent)
        assert runner._condition(parent).conditional_threshold == parent.parameters.threshold
    monkeypatch.setattr(search.finite, "rescore_episode_with_usage", original)
    # The child arm pays for fresh selection and its own actual candidate/reference pool.
    runner.stage, runner.index = "meta_child", 0
    selected, selection_cost = runner._work(
        "policy_selection",
        "meta_development",
        search.ResourceUsage(
            rollouts=64, tool_calls=1600, overhead_units=2400, elapsed_seconds=120.0
        ),
        lambda: runner._choose(child, "meta_development"),
    )
    assert selected is not None
    runner.phase_selections = {
        child.id: search.SelectionOutcome(
            implementation_id=child.id,
            selection=selected,
            usage=selection_cost,
            failure_outcome=None,
        )
    }
    before = len(runner.captures)
    result, assessment_cost = runner._work(
        "implementation",
        "meta_development",
        search.ResourceUsage(
            rollouts=160, tool_calls=4000, overhead_units=6000, elapsed_seconds=120.0
        ),
        lambda: runner._candidate(child, "meta_development"),
    )
    _, comparison = result
    assert comparison.phase == "meta_development"
    parent_coordinates = [c for c in comparison.coordinates if c.reference == "parent"]
    if rejected:
        assert all(c.missing for c in parent_coordinates)
        assert comparison.decision != "eligible"
        assert not search._qualifies(comparison, runner.protocol)
    else:
        assert any(not c.missing for c in parent_coordinates if c.name == "success")
        assert selected.selected_policy == parent_outcome.selection.selected_policy
        assert runner._condition(child) == runner._condition(parent)
    assert len(runner.captures) - before == 40
    assert assessment_cost.rollouts == 120
    assert sum(m.operation == "reuse_evaluation" for m in runner.batches[-1].members) == (
        0 if rejected else 20
    )
    assert runner.meta_budgets["parent"].charged.rollouts == (2 if rejected else 30)
    assert runner.meta_budgets["child"].charged.rollouts == 150
    assert runner.budget.charged.rollouts == (182 if rejected else 210)
    assert runner.budget.pending == search.ResourceUsage()


def test_reference_plan_preserves_exact_conditions_and_splits_into_bounded_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = search.finite_protocol(seed=7)
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    batch = search.propose(runner.strategies[0], protocol, enabled=True)
    runner.batch = batch
    parents = (
        (search.FixedPolicy(name="speed"), None),
        (search.FixedPolicy(name="conditional"), None),
        (
            search.FixedPolicy(name="conditional"),
            replace(
                next(i for i in batch.implementations if i.operation == "conditional_check"),
                parameters=search._settings("conditional_check")[0],
            ),
        ),
    )
    runner._parent_actor = lambda implementation: parents[
        ("competence_weight", "component_mix", "conditional_check").index(implementation.operation)
    ]
    jobs = runner._reference_plan("development")
    assert len(jobs) == 80
    assert (
        len(
            {
                (s.source_id, seed, p.name, record_digest(runner._condition(i)))
                for s, seed, p, i in jobs
            }
        )
        == 80
    )
    runner.reference_jobs = jobs
    runner.part = "reference"
    runner.lineage.extend((*batch.hypotheses, *batch.implementations))
    calls = []

    def declared_reference(
        source: search.Source,
        seed: int,
        policy: search.FixedPolicy,
        implementation: search.RewardImplementation | None,
    ) -> None:
        # Dispatch-envelope test only: no outcomes/captures or independent support invented.
        calls.append(
            (source.source_id, seed, policy.name, record_digest(runner._condition(implementation)))
        )
        usage = search.ResourceUsage(overhead_units=1)
        runner._add(usage)
        runner._members.append(
            search.MemberAttempt(
                id=search.content_digest(calls[-1]),
                operation="reference_declaration",
                source_id=source.source_id,
                seed=seed,
                scenario_digest=record_digest(runner._scenario(source, seed)),
                policy=policy.name,
                implementation_digest=None,
                status="completed",
                usage=usage,
            )
        )

    monkeypatch.setattr(runner, "_evaluation", declared_reference)
    run = runner.advance(max_dispatches=4, max_members=None)
    assert tuple(len(b.members) for b in run.batches) == (20, 20, 20, 20)
    assert calls == [
        (s.source_id, seed, p.name, record_digest(runner._condition(i))) for s, seed, p, i in jobs
    ]
    assert len(calls) == len(set(calls)) == 80
    assert not run.captures
    assert run.state.budget.pending.rollouts == 0


def test_unsupported_compilation_retains_complete_missing_roster_and_literal_cost() -> None:
    run = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    runner = run.custody._runner
    implementation = next(
        i
        for i in runner.batch.implementations
        if i.operation == "component_mix" and i.parameters.component != "objective_fidelity"
    )
    upper = search.ResourceUsage(overhead_units=100, elapsed_seconds=120.0)
    selection, selection_usage = runner._work(
        "policy_selection",
        "development",
        upper,
        lambda: runner._choose(implementation, "development"),
    )
    assert selection is None
    failed = runner.batches[-1]
    assert failed.status == "failed"
    assert failed.kind == "policy_selection"
    assert len(failed.members) == 1
    member = failed.members[0]
    assert member.operation == "compile"
    assert member.status == "failed"
    assert member.reason == "unsupported_finite_component"
    assert member.usage == search.ResourceUsage(overhead_units=21)
    assert member.implementation_digest == record_digest(implementation)
    assert member.capture_digest is None
    assert selection_usage.overhead_units == 22
    runner.phase_selections[implementation.id] = search.SelectionOutcome(
        implementation_id=implementation.id,
        selection=None,
        usage=selection_usage,
        failure_outcome="unsupported_backend",
    )
    result, assessment_usage = runner._work(
        "implementation",
        "development",
        upper,
        lambda: runner._candidate(implementation, "development"),
    )
    assert result == (None, None)
    assert assessment_usage.overhead_units == 22
    assert runner.batches[-1].status == "completed"
    assert not runner.batches[-1].members
    group = runner._group(implementation, None, search._sum((selection_usage, assessment_usage)))
    assert group.comparison is None
    assert len(group.members) == 20
    assert {(m.source_id, m.seed) for m in group.members} == {
        (source.source_id, seed)
        for source in runner._sources("development")
        for seed in runner.protocol.seeds
    }
    assert {m.outcome for m in group.members} == {"unsupported_backend"}
    assert tuple(m.usage.overhead_units for m in group.members) == (3,) * 4 + (2,) * 16
    assert all(m.comparison is None and not m.objective_changes for m in group.members)
    assert sum(m.usage.rollouts + m.usage.tool_calls for m in group.members) == 0
    assert runner.budget.charged.overhead_units == 63
    assert runner.budget.charged.rollouts == runner.budget.charged.tool_calls == 0
    assert not runner.captures


def test_selection_verifier_failure_retains_category_roster_and_exact_feedback_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prior = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    original = search.finite.rescore_episode_with_usage

    def rejected_after_audit(*args: Any, **kwargs: Any) -> NoReturn:
        scored = original(*args, **kwargs)
        assert scored is not None
        raise search.finite.FiniteValidationError("selection_verifier_rejection", scored[1])

    monkeypatch.setattr(search.finite, "rescore_episode_with_usage", rejected_after_audit)
    failed = search.advance_search(prior.state, prior.custody, max_dispatches=1, enabled=True)
    runner = failed.custody._runner
    implementation = runner.batch.implementations[0]
    selection_batch = failed.batches[-1]
    assert selection_batch.status == "failed"
    assert len(selection_batch.members) == 1
    member = selection_batch.members[0]
    assert member.status == "failed"
    assert member.reason == "selection_verifier_rejection"
    assert member.capture_digest == record_digest(failed.captures[0].episode)
    assert len(failed.captures) == 1
    # Isolate the next assessment for this implementation after its actual failed selection.
    runner.part, runner.index = "evaluation", 1
    assessed = runner.advance(max_dispatches=1, max_members=None)
    group = runner.current_groups[-1]
    assert {row.outcome for row in group.members} == {"verifier_failure"}, (
        selection_batch.actual,
        assessed.batches[-1].actual,
        assessed.state.budget.charged,
    )
    assert len(group.members) == 20
    assert {(row.source_id, row.seed) for row in group.members} == {
        (source.source_id, seed)
        for source in runner._sources("development")
        for seed in runner.protocol.seeds
    }
    outcome = runner.phase_selections[implementation.id]
    assert outcome.selection is None
    assert outcome.failure_outcome == "verifier_failure"
    assert outcome.usage == selection_batch.actual
    assert group.comparison is None
    assert all(row.comparison is None and not row.objective_changes for row in group.members)
    assert assessed.batches[-2] == selection_batch
    assert assessed.captures == failed.captures
    assert assessed.state.budget.pending == search.ResourceUsage()
    assert selection_batch.actual.rollouts == 2
    assert selection_batch.actual.tool_calls == 8
    assert selection_batch.actual.overhead_units == 19
    assert assessed.batches[-1].actual.overhead_units == 22
    assert sum(row.usage.rollouts for row in group.members) == 2
    assert sum(row.usage.tool_calls for row in group.members) == 8
    assert sum(row.usage.overhead_units for row in group.members) == 41
    assert prior.state.budget.charged.overhead_units == 19
    assert assessed.state.budget.charged.overhead_units == 60
    object.__setattr__(outcome, "failure_outcome", "unsupported_backend")
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(assessed.state, assessed.custody, max_dispatches=0, enabled=True)


@pytest.mark.parametrize(
    "exhausted,arm", [("global", "parent"), ("meta", "parent"), ("meta", "child")]
)
def test_generation_rejects_accumulated_caps_before_owner_dispatch(
    monkeypatch: pytest.MonkeyPatch, exhausted: str, arm: str
) -> None:
    protocol = search.finite_protocol(seed=7)
    if exhausted == "global":
        protocol = replace(protocol, budget=replace(protocol.budget, proposals=6))
    runner = search._Runner(protocol, "frozen_policy", "recursive")
    if exhausted == "meta":
        runner.meta_caps = replace(runner.meta_caps, proposals=6)
        runner.meta_budgets = {
            arm: replace(budget, caps=runner.meta_caps)
            for arm, budget in runner.meta_budgets.items()
        }
    runner.stage = "meta_" + arm
    other = "child" if arm == "parent" else "parent"
    prior = runner.advance(max_dispatches=1, max_members=None)
    assert prior.state.budget.charged.proposals == 6
    assert runner.meta_budgets[arm].charged.proposals == 6
    original = search.propose
    calls = []

    def counted(
        strategy: search.SearchStrategy, protocol: search.StudyProtocol, *, enabled: bool = False
    ) -> search.ProposalBatch | None:
        calls.append(strategy.id)
        return original(strategy, protocol, enabled=enabled)

    monkeypatch.setattr(search, "propose", counted)
    # The next isolated generation has a fresh work identity, but no proposal capacity.
    runner.batch, runner.cycle, runner.index = None, 1, 0
    stopped = runner.advance(max_dispatches=1, max_members=None)
    assert calls == []
    assert stopped.state.stop_reason == "budget_exhausted"
    assert stopped.state.budget == prior.state.budget
    assert stopped.batches == prior.batches
    assert runner.meta_budgets[arm].pending == search.ResourceUsage()
    assert runner.meta_budgets[arm].charged.proposals == 6
    assert runner.meta_budgets[other].charged == search.ResourceUsage()
    assert runner.meta_budgets[other].pending == search.ResourceUsage()


@pytest.mark.parametrize("stage", ["development", "meta_parent", "meta_child"])
def test_generation_owner_runs_inside_reserved_timed_batch(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    clock = [0.0]
    monkeypatch.setattr(search, "perf_counter", lambda: clock[0])
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    runner.stage = stage
    original = search.propose
    batches = []

    def timed(
        strategy: search.SearchStrategy, protocol: search.StudyProtocol, *, enabled: bool = False
    ) -> search.ProposalBatch | None:
        assert runner.budget.pending.proposals == 6
        assert runner.budget.pending.implementations == 12
        assert runner.budget.pending.retries == 6
        assert runner.budget.pending.overhead_units == 19
        if stage.startswith("meta_"):
            assert runner.meta_budgets[stage.removeprefix("meta_")].pending == runner.budget.pending
        batch = original(strategy, protocol, enabled=enabled)
        assert batch is not None
        batches.append(batch)
        clock[0] += 2.0
        return batch

    monkeypatch.setattr(search, "propose", timed)
    run = runner.advance(max_dispatches=1, max_members=None)
    assert runner.batch == batches[0]
    assert run.state.stop_reason == "paused"
    assert run.batches[0].status == "completed"
    assert run.batches[0].actual.elapsed_seconds == 2.0
    assert run.state.budget.charged.elapsed_seconds == 2.0
    assert run.state.budget.charged.proposals == 6
    assert run.state.budget.charged.implementations == 12
    assert run.state.budget.charged.retries == 6
    assert run.state.budget.charged.overhead_units == 19
    assert run.state.budget.pending == search.ResourceUsage()
    if stage.startswith("meta_"):
        arm = stage.removeprefix("meta_")
        other = "child" if arm == "parent" else "parent"
        assert runner.meta_budgets[arm].charged == run.state.budget.charged
        assert runner.meta_budgets[other].charged == search.ResourceUsage()


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("arm", ["parent", "child"])
def test_post_dispatch_generation_failure_retains_actual_or_pending_work_without_replay(
    monkeypatch: pytest.MonkeyPatch, known: bool, arm: str
) -> None:
    prior = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    runner = prior.custody._runner
    original = search.propose
    calls = []

    def rejected_after_construction(
        strategy: search.SearchStrategy, protocol: search.StudyProtocol, *, enabled: bool = False
    ) -> NoReturn:
        batch = original(strategy, protocol, enabled=enabled)
        assert batch is not None
        calls.append(batch)
        if known:
            raise search.finite.FiniteValidationError(
                "known_rejection_after_actual_generation", batch.generation_overhead
            )
        raise RuntimeError("generation_result_and_usage_not_returned")

    monkeypatch.setattr(search, "propose", rejected_after_construction)
    runner.batch, runner.stage, runner.index = None, "meta_" + arm, 0
    run = runner.advance(max_dispatches=1, max_members=None)
    assert len(calls) == 1
    assert len(run.batches) == 2
    assert run.lineage == prior.lineage
    assert not run.captures
    assert runner.batch is None
    batch = run.batches[-1]
    assert batch.kind == "generation"
    assert batch.status == ("failed" if known else "uncertain")
    assert run.state.stop_reason == ("generation_failed" if known else "uncertain_pending")
    assert batch.requested.proposals == 6
    assert batch.requested.implementations == 12
    assert batch.requested.retries == 6
    assert batch.requested.overhead_units == 19
    assert batch.actual.proposals == (6 if known else 0)
    assert batch.actual.implementations == (12 if known else 0)
    assert batch.actual.retries == (6 if known else 0)
    assert batch.actual.overhead_units == (19 if known else 1)
    assert run.state.budget.charged.proposals == (12 if known else 6)
    assert run.state.budget.charged.implementations == (24 if known else 12)
    assert run.state.budget.charged.retries == (12 if known else 6)
    assert run.state.budget.charged.overhead_units == (38 if known else 19)
    assert run.state.budget.pending.proposals == (0 if known else 6)
    assert run.state.budget.pending.overhead_units == (0 if known else 19)
    budget = runner.meta_budgets[arm]
    assert budget.charged.proposals == (6 if known else 0)
    assert budget.charged.overhead_units == (19 if known else 0)
    assert budget.pending.proposals == (0 if known else 6)
    assert budget.pending.overhead_units == (0 if known else 19)
    other = "child" if arm == "parent" else "parent"
    assert runner.meta_budgets[other].charged == search.ResourceUsage()
    assert runner.meta_budgets[other].pending == search.ResourceUsage()
    again = search.advance_search(run.state, run.custody, enabled=True)
    assert len(calls) == 1
    assert again.state.budget == run.state.budget
    assert again.batches == run.batches


def test_search_failure_report_preserves_partial_pending_work_and_assertion_cleanup(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = search.run_offline(seed=7, max_dispatches=1, enabled=True)
    originals = (search._Runner._work, search._Pending.__init__, search.settle)
    with pytest.raises(AssertionError):
        with _observe_search_failures() as events:
            pending = search.advance_search(run.state, run.custody, max_members=2, enabled=True)
            _report_search_failure(pending, 0.0, events)
            assert pending.state.stop_reason == "complete"
    assert (search._Runner._work, search._Pending.__init__, search.settle) == originals
    output = capsys.readouterr().out
    assert output.startswith("incomplete_run ")
    report = json.loads(output.removeprefix("incomplete_run "))
    assert report["stop_reason"] == "uncertain_pending"
    assert report["stage"] == "development"
    assert report["phase_part"] == "selection"
    assert report["next_index"] == 0
    assert report["captures"] == 2
    assert report["generations"] == 0
    assert report["meta_present"] is False
    assert report["charged"]["proposals"] == 6
    assert report["charged"]["rollouts"] == 0
    assert report["pending"]["rollouts"] == 64
    assert report["last_batch"]["kind"] == "policy_selection"
    assert report["last_batch"]["status"] == "uncertain"
    assert [m["status"] for m in report["last_batch"]["members"]] == ["completed"] * 2
    assert report["last_batch"]["actual"]["rollouts"] == 4
    assert any(e["reason"] == "member limit reached after reservation" for e in events)
    assert any(e.get("function") == "_check_member" for e in events)
    assert pending.state.budget.pending.rollouts == 64
    assert len(pending.captures) == 2
    baseline = search.run_offline(seed=7, max_members=2, enabled=True)
    assert pending.semantic_digest == baseline.semantic_digest
    for name in search.RESOURCE_COUNTS:
        assert getattr(pending.state.budget.charged, name) == getattr(
            baseline.state.budget.charged, name
        )
        assert getattr(pending.state.budget.pending, name) == getattr(
            baseline.state.budget.pending, name
        )


def test_search_failure_report_handles_no_batch_and_bounds_member_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = search.run_offline(seed=7, max_dispatches=0, enabled=True)
    _report_search_failure(run, 0.0, ())
    empty = json.loads(capsys.readouterr().out.removeprefix("incomplete_run "))
    assert empty["last_batch"] is None
    assert empty["captures"] == empty["generations"] == 0
    assert empty["meta_present"] is False
    assert empty["error_events"] == []
    complete = replace(run, state=replace(run.state, stop_reason="complete"))
    _report_search_failure(complete, 0.0, ())
    assert capsys.readouterr().out == ""
    usage = search.ResourceUsage(overhead_units=1, dollars=1.25, peak_memory_bytes=4096)
    members = tuple(
        search.MemberAttempt(
            id=f"member-{i}",
            operation="x" * 1000,
            source_id="y" * 1000,
            seed=7,
            scenario_digest="a" * 64,
            policy="careful",
            implementation_digest=None,
            status="uncertain",
            reason="PRIVATE-MEMBER-REASON" * 100,
            usage=usage,
        )
        for i in range(64)
    )
    batch = search.WorkBatch(
        id="b" * 64,
        kind="reference_roster",
        phase="development",
        generation=0,
        status="uncertain",
        requested=search.ResourceUsage(
            rollouts=64, overhead_units=64, dollars=80.0, elapsed_seconds=120.0
        ),
        actual=search.ResourceUsage(overhead_units=64, dollars=80.0, peak_memory_bytes=4096),
        members=members,
    )
    _report_search_failure(replace(run, batches=(batch,)), 0.0, ())
    output = capsys.readouterr().out
    report = json.loads(output.removeprefix("incomplete_run "))
    assert len(report["last_batch"]["members"]) == 64
    assert report["charged"]["dollars"] is None
    assert report["last_batch"]["actual"]["dollars"] == 80.0
    assert report["last_batch"]["members"][0]["usage"]["dollars"] == 1.25
    assert report["last_batch"]["members"][0]["usage"]["peak_memory_bytes"] == 4096
    assert {m["reason"] for m in report["last_batch"]["members"]} == {"unclassified"}
    assert "PRIVATE-MEMBER-REASON" not in output
    assert len(output.encode("utf-8")) < 100000


def test_search_failure_observer_preserves_completed_member_and_safe_unknown_cause(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    source = next(s for s in runner.protocol.sources if s.split == "development")
    private = "PRIVATE-OWNER-ARGUMENT" * 1000
    calls = []

    def interrupted() -> NoReturn:
        calls.append("called")
        runner._evaluation(source, 7, search.FixedPolicy(name="careful"), None)
        raise RuntimeError(private)

    with _observe_search_failures() as events:
        with pytest.raises(search._Pending):
            runner._work(
                "reference_roster",
                "development",
                search.ResourceUsage(
                    rollouts=10, tool_calls=200, overhead_units=300, elapsed_seconds=120.0
                ),
                interrupted,
            )
        run = runner._publish()
        _report_search_failure(run, 0.0, events)
    assert calls == ["called"]
    assert run.state.stop_reason == "uncertain_pending"
    assert run.state.budget.charged.rollouts == 0
    assert run.state.budget.pending.rollouts == 10
    assert len(run.captures) == 1
    assert run.batches[-1].members[0].status == "completed"
    assert run.batches[-1].actual.rollouts == 3
    event = next(e for e in events if e["exception_type"] == "RuntimeError")
    assert event["origin"] == "callback"
    assert event["reason"] == "unclassified"
    assert event["filename"] == "tests/test_rmro_search.py"
    assert event["function"] == "interrupted"
    assert isinstance(event["line"], int)
    assert event["kind"] == "reference_roster"
    assert event["phase"] == "development"
    output = capsys.readouterr().out
    assert private not in output
    assert "PRIVATE-OWNER-ARGUMENT" not in output
    assert len(json.loads(output.removeprefix("incomplete_run "))["error_events"]) <= 8


@pytest.mark.parametrize("failed", [False, True])
def test_search_failure_observer_delegates_settlement_once_and_restores_on_return(
    monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    original = search.settle
    sentinel = object()
    private_error = ValueError("PRIVATE-SETTLEMENT-ARGUMENT")
    calls = []

    def settlement(*args: Any, **kwargs: Any) -> Any:
        calls.append("settle")
        if failed:
            raise private_error
        return original(*args, **kwargs)

    def completed() -> object:
        calls.append("callback")
        runner._add(search.ResourceUsage(rollouts=1))
        return sentinel

    monkeypatch.setattr(search, "settle", settlement)
    originals = (search._Runner._work, search._Pending.__init__, search.settle)
    with _observe_search_failures() as events:
        if failed:
            with pytest.raises(search._Pending):
                runner._work(
                    "reference_roster",
                    "development",
                    search.ResourceUsage(rollouts=4, overhead_units=1, elapsed_seconds=120.0),
                    completed,
                )
        else:
            result, actual = runner._work(
                "reference_roster",
                "development",
                search.ResourceUsage(rollouts=4, overhead_units=1, elapsed_seconds=120.0),
                completed,
            )
            assert result is sentinel
            assert actual.rollouts == 1
    assert (search._Runner._work, search._Pending.__init__, search.settle) == originals
    assert calls == ["callback", "settle"]
    assert runner.budget.pending.rollouts == (4 if failed else 0)
    assert runner.budget.charged.rollouts == (0 if failed else 1)
    assert runner.batches[-1].actual.rollouts == 1
    assert runner.batches[-1].status == ("uncertain" if failed else "completed")
    if failed:
        assert any(e["origin"] == "settle" and e["exception_type"] == "ValueError" for e in events)
        assert "PRIVATE-SETTLEMENT-ARGUMENT" not in json.dumps(list(events))
    else:
        assert list(events) == []


def test_search_failure_observer_bounds_events_and_restores_after_propagated_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_init = search._Pending.__init__
    init_calls = []

    def initialized(error: search._Pending, *args: Any, **kwargs: Any) -> None:
        init_calls.append("init")
        original_init(error, *args, **kwargs)

    monkeypatch.setattr(search._Pending, "__init__", initialized)
    originals = (search._Runner._work, search._Pending.__init__, search.settle)
    private_error = RuntimeError("PRIVATE-OUTER-ERROR")
    with pytest.raises(RuntimeError) as caught:
        with _observe_search_failures() as events:
            for _ in range(12):
                pending = search._Pending("PRIVATE-PENDING-ARGUMENT")
                assert pending.args == ("PRIVATE-PENDING-ARGUMENT",)
            raise private_error
    assert caught.value is private_error
    assert (search._Runner._work, search._Pending.__init__, search.settle) == originals
    assert len(events) == 8
    assert init_calls == ["init"] * 12
    assert all(
        type(value) in (str, int, type(None)) for event in events for value in event.values()
    )
    with _observe_search_failures() as fresh_events:
        assert list(fresh_events) == []
    assert {event["reason"] for event in events} == {"unclassified"}
    assert {event["exception_type"] for event in events} == {"_Pending"}
    assert "PRIVATE" not in json.dumps(list(events))


def test_search_failure_observer_retains_chained_owner_error_without_private_arguments(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    original = search.finite.run_episode
    calls = []
    private_error = RuntimeError("PRIVATE-CHAINED-OWNER-ARGUMENT")

    def interrupted(*args: Any, **kwargs: Any) -> NoReturn:
        episode = original(*args, **kwargs)
        calls.append(episode)
        raise private_error

    monkeypatch.setattr(search.finite, "run_episode", interrupted)
    with _observe_search_failures() as events:
        run = search.run_offline(seed=7, enabled=True)
        _report_search_failure(run, 0.0, events)
    assert len(calls) == 1
    assert run.state.stop_reason == "uncertain_pending"
    assert run.captures == ()
    assert run.state.budget.pending.rollouts == 64
    assert run.state.budget.charged.rollouts == 0
    assert run.batches[-1].members[0].reason == "owner_execution_not_returned"
    assert any(e["exception_type"] == "RuntimeError" for e in events), "missing owner cause"
    event = next(e for e in events if e["exception_type"] == "RuntimeError")
    assert event["origin"] == "callback"
    assert event["cause_depth"] == 1
    assert event["filename"] == "tests/test_rmro_search.py"
    assert event["function"] == "interrupted"
    assert "PRIVATE-CHAINED-OWNER-ARGUMENT" not in capsys.readouterr().out
