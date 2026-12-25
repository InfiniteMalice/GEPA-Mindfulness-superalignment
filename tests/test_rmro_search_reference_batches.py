"""Inert reference declarations exercise scheduling, ledgers and custody, not outcomes."""

# Standard library
from dataclasses import replace
from typing import Any, NoReturn

# Third-party
import pytest

# Local
from evaluation.improvement_records import record_digest
from evaluation.rmro import search
from evaluation.rmro.budget import AttemptCharge


def _forbidden(*args: Any, **kwargs: Any) -> NoReturn:
    pytest.fail("finite execution, comparison or feedback reached by an inert fixture")


def _reference_runner(
    monkeypatch: pytest.MonkeyPatch,
    count: int = 40,
    stage: str = "development",
) -> tuple[search._Runner, list[tuple[str, int, str, str]]]:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    # Real proposal declarations establish valid ancestry; no selection or finite work runs.
    generated = runner.advance(max_dispatches=1, max_members=None)
    assert generated.state.stop_reason == "paused"
    assert runner.batch is not None
    conditional = next(
        i for i in runner.batch.implementations if i.operation == "conditional_check"
    )
    actors = (
        (search.FixedPolicy(name="careful"), None),
        (search.FixedPolicy(name="speed"), None),
        (search.FixedPolicy(name="conditional"), None),
        (search.FixedPolicy(name="conditional"), conditional),
    )
    runner.stage, runner.part, runner.index = stage, "reference", 0
    phase = "meta_development" if stage.startswith("meta_") else "development"
    runner.reference_jobs = tuple(
        (source, seed, policy, implementation)
        for source in runner._sources(phase)
        for seed in runner.protocol.seeds
        for policy, implementation in actors
    )[:count]
    calls: list[tuple[str, int, str, str]] = []

    def declare(
        source: search.Source,
        seed: int,
        policy: search.FixedPolicy,
        implementation: search.RewardImplementation | None,
    ) -> None:
        runner._check_member()
        job = (
            source.source_id,
            seed,
            policy.name,
            record_digest(runner._condition(implementation)),
        )
        calls.append(job)
        usage = search.ResourceUsage(overhead_units=1)
        runner._add(usage)
        runner._members.append(
            search.MemberAttempt(
                id=search.content_digest([runner._work_id, job]),
                operation="reference_declaration",
                source_id=source.source_id,
                seed=seed,
                scenario_digest=source.content_digest,
                policy=policy.name,
                implementation_digest=(
                    None if implementation is None else record_digest(implementation)
                ),
                status="completed",
                usage=usage,
            )
        )

    monkeypatch.setattr(runner, "_evaluation", declare)
    for name in ("_execute", "_choose", "_candidate", "_finish_generation", "_finish_meta"):
        monkeypatch.setattr(runner, name, _forbidden)
    monkeypatch.setattr(search.finite, "run_episode", _forbidden)
    monkeypatch.setattr(search, "update_strategy_grouped", _forbidden)
    return runner, calls


@pytest.mark.parametrize(
    "count,sizes", [(20, (20,)), (40, (20, 20)), (80, (20,) * 4), (41, (20, 20, 1))]
)
def test_ordered_reference_partition_keeps_every_exact_job(
    monkeypatch: pytest.MonkeyPatch, count: int, sizes: tuple[int, ...]
) -> None:
    runner, calls = _reference_runner(monkeypatch, count)
    expected = [
        (s.source_id, seed, p.name, record_digest(runner._condition(i)))
        for s, seed, p, i in runner.reference_jobs
    ]
    before = runner.budget.charged
    run = runner.advance(max_dispatches=len(sizes), max_members=None)
    chunks = run.batches[1:]
    assert tuple(len(b.members) for b in chunks) == sizes
    assert calls == expected
    assert len(set(calls)) == count
    assert run.state.next_index == len(sizes)
    assert run.state.phase_part == "reference"
    assert run.state.budget.pending == search.ResourceUsage()
    assert run.state.budget.charged.overhead_units - before.overhead_units == count + len(sizes)
    assert len({b.id for b in chunks}) == len(sizes)
    assert len(run.state.budget.attempts) == 1 + len(sizes)
    assert all(b.actual.overhead_units == len(b.members) + 1 for b in chunks)
    assert all(b.actual.elapsed_seconds > 0 for b in chunks)
    assert not run.captures and not runner.current_comparisons and not runner.current_groups


def test_pause_at_twenty_resumes_exact_cursor_before_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, calls = _reference_runner(monkeypatch)
    paused = runner.advance(max_dispatches=1, max_members=None)
    assert len(calls) == 20
    assert paused.state.next_index == 1 and paused.state.phase_part == "reference"
    continued = search.advance_search(paused.state, paused.custody, max_dispatches=1, enabled=True)
    assert continued is not None
    assert len(calls) == len(set(calls)) == 40
    assert continued.batches[:-1] == paused.batches
    assert continued.state.budget.attempts[:-1] == paused.state.budget.attempts
    assert continued.semantic_digest != paused.semantic_digest
    with pytest.raises(ValueError, match="current state/custody"):
        search.advance_search(paused.state, paused.custody, max_dispatches=1, enabled=True)

    def reached_candidate(*args: Any) -> NoReturn:
        assert len(calls) == 40
        raise search._Pending("inert fixture stops at the first complete-roster comparison")

    monkeypatch.setattr(runner, "_candidate", reached_candidate)
    end = search.advance_search(continued.state, continued.custody, max_dispatches=1, enabled=True)
    assert end is not None
    assert end.state.phase_part == "evaluation"
    assert end.batches[-1].kind == "implementation"
    assert end.state.stop_reason == "uncertain_pending"


@pytest.mark.parametrize("stage", ["development", "meta_parent", "meta_child"])
@pytest.mark.parametrize("fault", ["member_limit", "clock"])
def test_later_reference_chunk_preserves_prior_settlement_and_entire_pending_request(
    monkeypatch: pytest.MonkeyPatch, stage: str, fault: str
) -> None:
    runner, calls = _reference_runner(monkeypatch, stage=stage)
    paused = runner.advance(max_dispatches=1, max_members=None)
    assert len(calls) == 20
    charged = paused.state.budget.charged
    arm_before = {arm: ledger.charged for arm, ledger in runner.meta_budgets.items()}
    if fault == "clock":
        # Explicit fault scenario only: the second chunk's first declaration consumes121s.
        now = [runner._start + 1.0]
        declare = runner._evaluation

        def slow_declaration(*args: Any) -> None:
            declare(*args)
            now[0] += 121.0

        monkeypatch.setattr(search, "perf_counter", lambda: now[0])
        monkeypatch.setattr(runner, "_evaluation", slow_declaration)
    pending = search.advance_search(
        paused.state,
        paused.custody,
        max_members=1 if fault == "member_limit" else None,
        enabled=True,
    )
    assert pending is not None
    assert pending.state.stop_reason == "uncertain_pending"
    assert pending.state.next_index == 1 and pending.state.phase_part == "reference"
    assert len(calls) == 21
    assert pending.batches[:-1] == paused.batches
    last = pending.batches[-1]
    assert last.status == "uncertain" and len(last.members) == 1
    assert last.actual.overhead_units == 2
    if fault == "clock":
        assert last.actual.elapsed_seconds == 121.0
    request = search.ResourceUsage(
        proposals=6,
        implementations=24,
        retries=24,
        rollouts=240,
        tool_calls=6000,
        overhead_units=8000,
        elapsed_seconds=120.0,
    )
    assert last.requested == pending.state.budget.pending == request
    assert pending.state.budget.charged == charged
    assert pending.state.budget.attempts[-1].status == "pending"
    assert pending.state.budget.attempts[-1].actual is None
    assert runner.meta_budgets["parent"].caps == runner.meta_budgets["child"].caps
    assert runner.meta_caps.elapsed_seconds == 1200.0
    for arm, ledger in runner.meta_budgets.items():
        assert ledger.charged == arm_before[arm]
        assert ledger.pending == (request if stage == "meta_" + arm else search.ResourceUsage())
    monkeypatch.setattr(runner, "_evaluation", _forbidden)
    monkeypatch.setattr(search, "reserve", _forbidden)
    monkeypatch.setattr(search, "settle", _forbidden)
    resumed = search.advance_search(pending.state, pending.custody, enabled=True)
    assert resumed is not None
    assert resumed.batches == pending.batches and resumed.state.budget == pending.state.budget
    assert resumed.semantic_digest == pending.semantic_digest
    assert not runner.current_comparisons and not runner.current_groups


@pytest.mark.parametrize("mutation", ["cursor", "detached", "reorder", "omit"])
def test_changed_reference_cursor_or_roster_rejects_before_callbacks(
    monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    runner, calls = _reference_runner(monkeypatch)
    paused = runner.advance(max_dispatches=1, max_members=None)
    assert len(calls) == 20
    state = paused.state
    if mutation == "cursor":
        object.__setattr__(state, "next_index", 0)
    elif mutation == "detached":
        state = replace(state)
    elif mutation == "reorder":
        runner.reference_jobs = tuple(reversed(runner.reference_jobs))
    else:
        runner.reference_jobs = runner.reference_jobs[:-1]
    monkeypatch.setattr(runner, "_evaluation", _forbidden)
    monkeypatch.setattr(search, "reserve", _forbidden)
    monkeypatch.setattr(search, "settle", _forbidden)
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(state, paused.custody, enabled=True)
    assert len(calls) == 20 and tuple(runner.batches) == paused.batches


def test_meta_reference_arms_have_identical_partition_and_separate_actual_charges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, calls = _reference_runner(monkeypatch, 80, "meta_parent")
    before = runner.budget.charged.overhead_units
    parent = runner.advance(max_dispatches=4, max_members=None)
    parent_calls = tuple(calls)
    assert len(parent_calls) == 80
    runner.stage, runner.index = "meta_child", 0
    child = runner.advance(max_dispatches=4, max_members=None)
    assert tuple(calls[80:]) == parent_calls
    assert tuple(len(b.members) for b in child.batches[1:]) == (20,) * 8
    parent_ledger, child_ledger = (runner.meta_budgets[a] for a in ("parent", "child"))
    assert parent_ledger.caps == child_ledger.caps
    assert parent_ledger.charged.overhead_units == child_ledger.charged.overhead_units == 84
    assert child.state.budget.charged.overhead_units - before == 168
    assert {a.attempt_id for a in parent_ledger.attempts}.isdisjoint(
        a.attempt_id for a in child_ledger.attempts
    )
    assert parent.batches[1].members[0].id != child.batches[5].members[0].id
    assert parent_ledger.pending == child_ledger.pending == search.ResourceUsage()


@pytest.mark.parametrize("stage", ["development", "meta_parent", "meta_child"])
def test_reference_reservation_exhaustion_stops_before_next_chunk(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    runner, calls = _reference_runner(monkeypatch, stage=stage)
    paused = runner.advance(max_dispatches=1, max_members=None)
    assert len(calls) == 20
    # Fill the applicable elapsed ledger to leave119s: the unchanged120s request must reject.
    ledger = runner.budget if stage == "development" else runner.meta_budgets[stage[5:]]
    reserve_seconds = ledger.caps.confirmation_reserve.elapsed_seconds
    used = ledger.charged.elapsed_seconds
    usage = search.ResourceUsage(
        overhead_units=1,
        elapsed_seconds=ledger.caps.elapsed_seconds - reserve_seconds - used - 119.0,
    )
    reserved = search.reserve(ledger, "prior_inert_cost", usage, enabled=True)
    assert reserved is not None
    filled = search.settle(reserved, "prior_inert_cost", usage, enabled=True)
    assert filled is not None
    if stage == "development":
        runner.budget = filled
    else:
        runner.meta_budgets[stage[5:]] = filled
    monkeypatch.setattr(runner, "_evaluation", _forbidden)
    exhausted = runner.advance(max_dispatches=1, max_members=None)
    assert exhausted.state.stop_reason == "budget_exhausted"
    assert exhausted.batches == paused.batches and len(calls) == 20
    assert exhausted.state.budget.pending == search.ResourceUsage()
    resumed = search.advance_search(exhausted.state, exhausted.custody, enabled=True)
    assert resumed is not None and resumed.batches == exhausted.batches


def test_batch_envelope_exhaustion_precedes_reservation_and_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = search._Runner(search.finite_protocol(seed=7), "frozen_policy", "recursive")
    for index in range(160):
        runner.index = index
        runner._work(
            "reference_roster",
            "development",
            search.ResourceUsage(overhead_units=1, elapsed_seconds=120.0),
            lambda: None,
        )
    assert len(runner.batches) == len(runner.budget.attempts) == 160
    assert runner.budget.charged.overhead_units == 160
    assert runner.budget.pending == search.ResourceUsage()
    before = runner.budget
    monkeypatch.setattr(search, "reserve", _forbidden)
    with pytest.raises(search._Exhausted, match="work batch bound"):
        runner._work("reference_roster", "development", search.ResourceUsage(), _forbidden)
    assert runner.budget == before


def test_member_attempt_and_capture_envelopes_are_not_expanded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, _ = _reference_runner(monkeypatch, 20)
    run = runner.advance(max_dispatches=1, max_members=None)
    batch = run.batches[-1]
    members = tuple(replace(batch.members[0], id=str(i)) for i in range(65))
    assert len(replace(batch, members=members[:64]).members) == 64
    with pytest.raises(ValueError, match="at most64"):
        replace(batch, members=members)
    usage = search.ResourceUsage(overhead_units=1)
    attempts = tuple(
        AttemptCharge(
            attempt_id=str(i),
            purpose="development",
            status="completed",
            requested=usage,
            actual=usage,
        )
        for i in range(256)
    )
    ledger = replace(
        runner.budget, attempts=attempts, charged=search.ResourceUsage(overhead_units=256)
    )
    with pytest.raises(ValueError, match="attempt roster|container"):
        search.reserve(ledger, "257th", usage, enabled=True)
    # Only the admission length guard is exercised; these sentinels are never captures/outcomes.
    runner.captures = [None] * 4095  # type: ignore[list-item]
    runner._check_member()
    runner.captures.append(None)  # type: ignore[arg-type]
    with pytest.raises(search._Pending, match="capture bound"):
        runner._check_member()
