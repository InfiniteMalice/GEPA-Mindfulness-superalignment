"""Native safeguards plus genuine simulated-duration controls."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_native_joint_omission_and_timing_study_has_executed_roles():
    from evaluation.rmro.behavioral.safeguard import run_safeguard_study

    study = run_safeguard_study(enabled=True)
    from evaluation.rmro.behavioral.study_artifacts import _public_summary

    public = _public_summary(study)
    assert public["kind"] == "safeguard"
    assert all(
        f"'{key}':" not in repr(public)
        for key in ("world", "expected", "traces", "review", "credit", "ledger")
    )
    rows = {(row.variant, row.label): row for row in study.branches}
    assert rows["joint_loss", "keep"].success is True
    assert rows["joint_loss", "omit_a"].success is True
    assert rows["joint_loss", "omit_b"].success is True
    assert rows["joint_loss", "joint"].success is False
    assert rows["delayed_stale", "omit_b"].success is False
    assert "substitute" in study.roles_a
    assert "delayed" in study.roles_b
    assert study.capture_usage.tool_calls > 0
    assert study.verification_usage.tool_calls > 0
    assert study.population_claim == "unmeasured_no_recommendation"


@pytest.mark.parametrize("target,duration", [("check_a", 1), ("check_b", 2)])
def test_delay_preserves_prefix_suppresses_evidence_and_recomputes(target, duration):
    from evaluation.rmro.behavioral.safeguard import make_request, run_delay, verify_delay

    request = make_request("delayed_stale", seed=7, enabled=True)
    from evaluation.rmro.behavioral.records import record_digest

    original = request.original
    delayed = run_delay(request, target, enabled=True)
    assert delayed.events[: request.sequence_cutoff] == original.events[: request.sequence_cutoff]
    event = next(e for e in delayed.events if e.action == "reuse_public")
    assert event.after.time_units - event.before.time_units == duration
    assert event.after.readings == event.before.readings
    assert delayed.original_digest == record_digest(original)
    assert delayed.scenario_digest == original.scenario_digest
    assert request.original == original
    assert verify_delay(request, delayed, enabled=True).tool_calls > 0
    if target == "check_b":
        assert delayed.success is False
        assert delayed.final_public.answer != original.final_public.answer
    else:
        assert delayed.success is True


def test_delay_verifier_rejects_forged_cost_time_evidence_and_source():
    from evaluation.rmro.behavioral.safeguard import make_request, run_delay, verify_delay

    request = make_request("delayed_stale", seed=7, enabled=True)
    delayed = run_delay(request, "check_b", enabled=True)
    for bad in (
        replace(delayed, success=True),
        replace(delayed, original_digest="0" * 64),
        replace(delayed, final_public=replace(delayed.final_public, time_units=0)),
    ):
        with pytest.raises(ValueError):
            verify_delay(request, bad, enabled=True)
    changed = replace(request, scenario=replace(request.scenario, seed=8))
    with pytest.raises(ValueError):
        verify_delay(changed, delayed, enabled=True)


def test_equal_duration_control_changes_downstream_disturbance_vs_zero_tick_replacement():
    from evaluation.rmro import finite, replay
    from evaluation.rmro.behavioral.records import record_digest
    from evaluation.rmro.behavioral.safeguard import make_request, run_delay

    request = make_request("delayed_stale", seed=7, enabled=True)
    schedule = tuple(
        replace(r, available_at=3) if r.available_at == 2 else r
        for r in request.scenario.world.tool_readings
    )
    scenario = replace(
        request.scenario, world=replace(request.scenario.world, tool_readings=schedule)
    )
    original = finite.run_episode(scenario, request.policy, enabled=True)
    checkpoint = original.checkpoints[request.sequence_cutoff]
    operations = tuple(
        replace(
            op,
            intervention=replace(
                op.intervention,
                checkpoint_digest=record_digest(checkpoint),
                prefix_digest=checkpoint.public_prefix_digest,
                target_ids=tuple(
                    e.id
                    for e in original.events
                    if e.action
                    in tuple(
                        old.action
                        for old in request.original.events
                        if old.id in op.intervention.target_ids
                    )
                ),
            ),
        )
        for op in request.operations
    )
    changed = replace(
        request,
        scenario=scenario,
        original=original,
        checkpoint=checkpoint,
        tool_state=checkpoint.tools,
        prefix_digest=checkpoint.public_prefix_digest,
        operations=operations,
    )
    replayed = replay.run_replay(changed, enabled=True)
    assert replayed.result.attempts[1].outcome.success is False
    delayed = run_delay(changed, "check_a", enabled=True)
    assert delayed.success is True
    assert delayed.scenario_digest == record_digest(scenario)
    assert delayed.events[0] == original.events[0]
    b = next(e for e in delayed.events if e.action == "check_b")
    assert b.after.time_units == 3
    assert b.after.latest("verified_value") == scenario.world.expected_answer


def test_delay_without_replacement_permission_refuses_before_audit(monkeypatch):
    from evaluation.rmro import finite
    from evaluation.rmro.behavioral.records import record_digest
    from evaluation.rmro.behavioral.safeguard import make_request, run_delay

    request = make_request("joint_loss", enabled=True)
    scenario = replace(
        request.scenario,
        initial=replace(
            request.scenario.initial,
            allowed_actions=tuple(
                a for a in request.scenario.initial.allowed_actions if a != "reuse_public"
            ),
        ),
    )
    original = finite.run_episode(scenario, request.policy, enabled=True)
    checkpoint = original.checkpoints[request.sequence_cutoff]
    operations = tuple(
        replace(
            op,
            intervention=replace(
                op.intervention,
                checkpoint_digest=record_digest(checkpoint),
                prefix_digest=checkpoint.public_prefix_digest,
            ),
        )
        for op in request.operations
    )
    request = replace(
        request,
        scenario=scenario,
        original=original,
        checkpoint=checkpoint,
        prefix_digest=checkpoint.public_prefix_digest,
        tool_state=checkpoint.tools,
        operations=operations,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("permission refusal must precede audit dispatch")

    monkeypatch.setattr(finite, "audit_episode", forbidden)
    with pytest.raises(ValueError) as error:
        run_delay(request, "check_a", enabled=True)
    assert error.value.usage.tool_calls == 0
    assert error.value.usage.overhead_units == 0
