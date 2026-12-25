from dataclasses import replace

import pytest

from evaluation.rmro.budget import new_budget, reserve, resume_budget, settle, summarize_budget
from evaluation.rmro.records import RESOURCE_COUNTS, ResourceUsage, default_protocol


class Hostile:
    def __getattribute__(self, name):
        raise AssertionError(name)


def test_disabled_checks_enablement_before_inputs():
    h = Hostile()
    assert new_budget(h) is None
    assert reserve(h, h, h) is None
    assert settle(h, h, h) is None
    assert resume_budget(h, h) is None
    assert summarize_budget(h) is None
    for fn, args in (
        (new_budget, (h,)),
        (reserve, (h, h, h)),
        (settle, (h, h, h)),
        (resume_budget, (h, h)),
        (summarize_budget, (h,)),
    ):
        with pytest.raises(ValueError):
            fn(*args, enabled=1)


def test_reservation_settlement_and_roundtrip():
    protocol = default_protocol()
    state = new_budget(protocol, enabled=True)
    requested = ResourceUsage(rollouts=3, overhead_units=2, elapsed_seconds=2.0)
    pending = reserve(state, "a", requested, enabled=True)
    assert pending.pending == requested
    assert resume_budget(pending, protocol, enabled=True) == pending
    with pytest.raises(ValueError):
        reserve(pending, "a", requested, enabled=True)
    actual = ResourceUsage(rollouts=1, overhead_units=1, elapsed_seconds=1.0)
    done = settle(pending, "a", actual, status="failed", enabled=True)
    assert done.charged == actual
    assert done.pending.overhead_units == 0
    with pytest.raises(ValueError):
        settle(done, "a", actual, enabled=True)
    assert type(done).from_dict(done.to_dict()) == done
    assert summarize_budget(done, enabled=True)["charged"] == actual.to_dict()


@pytest.mark.parametrize("name", (*RESOURCE_COUNTS, "elapsed_seconds"))
def test_caps_and_confirmation_reserve(name):
    protocol = default_protocol()
    state = new_budget(protocol, enabled=True)
    cap = getattr(protocol.budget, name)
    # Confirmation has access to the full cap, but no request may exceed it.
    kwargs = {name: cap + 1, "overhead_units": 1}
    if name == "overhead_units":
        kwargs[name] = cap + 1
    with pytest.raises(ValueError):
        reserve(state, "x", ResourceUsage(**kwargs), purpose="confirmation", enabled=True)
    if getattr(protocol.budget.confirmation_reserve, name):
        kwargs[name] = cap
        with pytest.raises(ValueError):
            reserve(state, "x", ResourceUsage(**kwargs), enabled=True)


def test_integrity_and_no_refund_on_overrun():
    protocol = default_protocol()
    state = new_budget(protocol, enabled=True)
    pending = reserve(state, "x", ResourceUsage(overhead_units=2, tokens=2), enabled=True)
    with pytest.raises(ValueError):
        settle(pending, "x", ResourceUsage(overhead_units=1, tokens=3), enabled=True)
    assert pending.pending.tokens == 2
    with pytest.raises(ValueError):
        replace(pending, pending=ResourceUsage())
    with pytest.raises(ValueError):
        resume_budget(pending, replace(protocol, checkpoint_digest="a" * 64), enabled=True)
    with pytest.raises(ValueError):
        reserve(state, "zero", ResourceUsage(), enabled=True)


def test_safe_ceilings_and_unknown_telemetry():
    p = default_protocol()
    with pytest.raises(ValueError):
        new_budget(replace(p, budget=replace(p.budget, tokens=1_000_001)), enabled=True)
    state = new_budget(p, enabled=True)
    state = reserve(state, "x", ResourceUsage(overhead_units=1), enabled=True)
    state = settle(
        state,
        "x",
        ResourceUsage(overhead_units=1, dollars=None, peak_memory_bytes=10),
        enabled=True,
    )
    assert state.charged.dollars is None
    assert state.charged.peak_memory_bytes == 10


def test_restore_rejects_tampered_totals_and_pending_is_not_replayed():
    protocol = default_protocol()
    pending = reserve(
        new_budget(protocol, enabled=True),
        "p",
        ResourceUsage(overhead_units=2, tokens=3),
        enabled=True,
    )
    payload = pending.to_dict()
    payload["pending"]["tokens"] = 0
    with pytest.raises(ValueError):
        type(pending).from_dict(payload)
    restored = type(pending).from_dict(pending.to_dict())
    with pytest.raises(ValueError):
        reserve(
            resume_budget(restored, protocol, enabled=True),
            "p",
            ResourceUsage(overhead_units=1),
            enabled=True,
        )


@pytest.mark.parametrize(
    "field,value", [("elapsed_seconds", 86401.0), ("max_generations", 33), ("max_depth", 33)]
)
def test_other_safe_ceilings(field, value):
    protocol = default_protocol()
    with pytest.raises(ValueError):
        new_budget(
            replace(protocol, budget=replace(protocol.budget, **{field: value})), enabled=True
        )


def test_elapsed_cap_rejects_positive_work_below_float_resolution():
    state = new_budget(default_protocol(), enabled=True)
    state = reserve(
        state,
        "full",
        ResourceUsage(overhead_units=1, elapsed_seconds=60.0),
        purpose="confirmation",
        enabled=True,
    )
    with pytest.raises(ValueError):
        reserve(
            state,
            "extra",
            ResourceUsage(overhead_units=1, elapsed_seconds=1e-15),
            purpose="confirmation",
            enabled=True,
        )


def test_elapsed_development_reserve_rejects_positive_work_beyond_share():
    state = new_budget(default_protocol(), enabled=True)
    state = reserve(
        state, "full", ResourceUsage(overhead_units=1, elapsed_seconds=55.0), enabled=True
    )
    with pytest.raises(ValueError):
        reserve(
            state, "extra", ResourceUsage(overhead_units=1, elapsed_seconds=1e-15), enabled=True
        )


def test_elapsed_settlement_and_restoration_round_up():
    import math

    state = new_budget(default_protocol(), enabled=True)
    for attempt, elapsed in (("a", 1.0), ("b", 1e-17)):
        usage = ResourceUsage(overhead_units=1, elapsed_seconds=elapsed)
        state = reserve(state, attempt, usage, enabled=True)
        state = settle(state, attempt, usage, enabled=True)
    assert state.charged.elapsed_seconds == math.nextafter(1.0, math.inf)
    assert type(state).from_dict(state.to_dict()) == state
    payload = state.to_dict()
    payload["charged"]["elapsed_seconds"] = 1.0
    with pytest.raises(ValueError):
        type(state).from_dict(payload)
