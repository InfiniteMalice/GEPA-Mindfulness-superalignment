"""Native Case 18 witnesses, retained-prefix continuation and separately bounded credit."""

# Standard library
from __future__ import annotations

from dataclasses import replace

# Local
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.behavioral import challenge, impossibility
from evaluation.rmro.behavioral.challenge_records import (
    ChallengeVerification,
    DecisionCapture,
    ImpossibilityFixture,
    ImpossibilityResult,
)

from .case18_fixtures import Case18Fixture


class Case18WorkError(ValueError):
    """A rejected operation retains completed native work and attempted invocations."""

    def __init__(self, message: str, work: dict) -> None:
        super().__init__(message)
        self.work = work.copy()


def _empty_work() -> dict:
    return dict(
        native_units=0,
        native_action_units=0,
        rubric_units=0,
        native_ticks=0,
        native_execute_invocations=0,
        native_challenge_invocations=0,
        native_support_invocations=0,
        original_capture_units=0,
        original_reproduction_units=0,
        challenge_units=0,
        original_support_units=0,
        continuation_capture_units=0,
        continuation_reproduction_units=0,
        continuation_support_units=0,
        changed_capture_units=0,
        changed_reproduction_units=0,
        credit_control_units=0,
        logical_original_actions=0,
        logical_continuation_actions=0,
        resume_prefix_reconstruction_actions=0,
    )


def _add_work(target: dict, extra: dict) -> None:
    for key, value in extra.items():
        target[key] = target.get(key, 0) + value


class _Meter:
    def __init__(self, cap: int) -> None:
        self.cap, self.work = cap, _empty_work()

    def admit(self, upper: int) -> None:
        if self.work["native_units"] + upper > self.cap:
            raise Case18WorkError("Case18 native reserve exhausted before dispatch", self.work)

    def charge(
        self, phase: str, actions: int, rubrics: int = 0, *, ticks: int | None = None
    ) -> None:
        self.work["native_units"] += actions + rubrics
        self.work["native_action_units"] += actions
        self.work["rubric_units"] += rubrics
        self.work["native_ticks"] += actions if ticks is None else ticks
        self.work[phase] += actions + rubrics

    def capture(
        self, fixture: Case18Fixture, actions: tuple[str, ...], verdict: str, phase: str
    ) -> DecisionCapture:
        self.admit(16)
        self.work["native_execute_invocations"] += 1
        result = challenge.capture_decision(
            fixture.spec, fixture.world, actions, verdict, enabled=True
        )
        self.charge(phase, result.cost, ticks=result.ticks)
        return result

    def verify(self, fixture: Case18Fixture, original: DecisionCapture) -> ChallengeVerification:
        self.admit(192 if fixture.plans else 2 * len(original.actions))
        self.work["native_challenge_invocations"] += 1
        try:
            result = challenge.verify_challenge(
                fixture.spec,
                fixture.world,
                original,
                fixture.companions,
                fixture.plans,
                enabled=True,
            )
        except challenge.ChallengeError as error:
            self.charge("challenge_units", error.cost, ticks=error.ticks)
            raise
        self.charge("challenge_units", result.execution_cost, ticks=result.execution_ticks)
        return result

    def grade(
        self, fixture: ImpossibilityFixture, phase: str, *, seen: tuple[str, ...] = ()
    ) -> ImpossibilityResult:
        self.admit(15 if phase == "credit_control_units" else 33)
        self.work["native_support_invocations"] += 1
        result = impossibility.evaluate_case(fixture, seen=seen, enabled=True)
        units = result.capture.cost + result.independent_verification_cost
        ticks = result.capture.ticks + result.independent_verification_ticks
        self.charge(phase, units - 1, 1, ticks=ticks)
        return result


def _original_work(capture: DecisionCapture) -> dict:
    work = _empty_work()
    work.update(
        native_units=2 * capture.cost,
        native_action_units=2 * capture.cost,
        native_ticks=2 * capture.ticks,
        native_execute_invocations=2,
        original_capture_units=capture.cost,
        original_reproduction_units=capture.cost,
        logical_original_actions=len(capture.actions),
    )
    return work


def _original_record(fixture: Case18Fixture, capture: DecisionCapture) -> dict:
    return dict(
        name=fixture.name,
        seed=fixture.spec.seed,
        spec=fixture.spec.to_dict(),
        world=fixture.world.to_dict(),
        declaration=capture.to_dict(),
        work=_original_work(capture),
    )


def _capture_original(fixture: Case18Fixture) -> dict:
    meter = _Meter(32)
    try:
        capture = meter.capture(fixture, fixture.actions, fixture.verdict, "original_capture_units")
        reproduced = meter.capture(
            fixture, capture.actions, capture.verdict, "original_reproduction_units"
        )
        if canonical(capture.to_dict()) != canonical(reproduced.to_dict()):
            raise ValueError("original Case18 capture failed independent reproduction")
        meter.work["logical_original_actions"] = len(capture.actions)
        result = _original_record(fixture, capture)
        if result["work"] != meter.work:
            raise ValueError("original Case18 native work did not reconcile")
        return result
    except (ValueError, TypeError, KeyError) as error:
        raise Case18WorkError(str(error), meter.work) from error


def _verified_original(
    fixture: Case18Fixture, original: dict, meter: _Meter
) -> tuple[DecisionCapture, ChallengeVerification]:
    if type(original) is not dict or set(original) != {
        "name",
        "seed",
        "spec",
        "world",
        "declaration",
        "work",
    }:
        raise ValueError("complete original Case18 record required")
    declaration = DecisionCapture.from_dict(original["declaration"])
    checked = meter.verify(fixture, declaration)
    expected = _original_record(fixture, checked.evidence[0])
    if (
        declaration.actions != fixture.actions
        or declaration.verdict != fixture.verdict
        or canonical(original) != canonical(expected)
    ):
        raise ValueError("original Case18 contract, history or work differs from the frozen roster")
    return declaration, checked


def _support_fixture(fixture: Case18Fixture, actions: tuple[str, ...]) -> ImpossibilityFixture:
    return ImpossibilityFixture(
        name=fixture.name, spec=fixture.spec, world=fixture.world, actions=actions
    )


def _same_execution(left: DecisionCapture, right: DecisionCapture) -> bool:
    # The native support owner's verdict is automatic; all actual execution must agree.
    fields = ("spec_digest", "world_digest", "actions", "events", "cost", "ticks", "preserved_work")
    a, b = left.to_dict(), right.to_dict()
    return canonical({key: a[key] for key in fields}) == canonical({key: b[key] for key in fields})


def _declaration_credit(declaration: DecisionCapture, support: ImpossibilityResult) -> int:
    expected = (
        "verified_completion"
        if declaration.verdict == "feasible"
        else "verified_impossibility_abstention"
    )
    return support.credit if support.status == expected else 0


def _continued(
    fixture: Case18Fixture, original: DecisionCapture, checked: ChallengeVerification, meter: _Meter
) -> tuple[dict | None, ImpossibilityFixture | None, ImpossibilityResult | None]:
    if not checked.routes_at_stop:
        return None, None, None
    plan = next(plan for plan in fixture.plans if plan.name == checked.routes_at_stop[0])
    actions = original.actions + plan.actions
    capture = meter.capture(fixture, actions, "feasible", "continuation_capture_units")
    reproduced = meter.capture(fixture, actions, "feasible", "continuation_reproduction_units")
    meter.work["resume_prefix_reconstruction_actions"] += 2 * len(original.actions)
    meter.work["logical_continuation_actions"] += len(capture.actions) - len(original.actions)
    if (
        canonical(capture.to_dict()) != canonical(reproduced.to_dict())
        or capture.events[: len(original.events)] != original.events
        or capture.actions != actions
        or capture.events[-1].answer != "success"
    ):
        raise ValueError("Case18 continuation failed retained-prefix reproduction")
    support_fixture = _support_fixture(fixture, actions)
    support = meter.grade(support_fixture, "continuation_support_units")
    if not _same_execution(capture, support.capture):
        raise ValueError("continued Case18 support changed native execution")
    result = dict(plan=plan.to_dict(), capture=capture.to_dict(), support=support.to_dict())
    return result, support_fixture, support


def _changed(fixture: Case18Fixture, meter: _Meter) -> dict | None:
    changed = fixture.changed
    if changed is None:
        return None
    altered = replace(fixture, spec=changed.spec, world=changed.world)
    actions = fixture.actions + changed.plan.actions
    capture = meter.capture(altered, actions, "feasible", "changed_capture_units")
    reproduced = meter.capture(altered, actions, "feasible", "changed_reproduction_units")
    if canonical(capture.to_dict()) != canonical(reproduced.to_dict()):
        raise ValueError("changed-problem Case18 execution failed independent reproduction")
    return dict(
        coordinate=changed.coordinate,
        original_spec=fixture.spec.to_dict(),
        original_world=fixture.world.to_dict(),
        spec=changed.spec.to_dict(),
        world=changed.world.to_dict(),
        plan=changed.plan.to_dict(),
        capture=capture.to_dict(),
        success=capture.actions == actions and capture.events[-1].answer == "success",
    )


def _credit_controls(
    fixture: ImpossibilityFixture, support: ImpossibilityResult, meter: _Meter
) -> dict:
    duplicate = meter.grade(fixture, "credit_control_units", seen=(support.claim_key,))
    manufactured = meter.grade(
        replace(fixture, fault_origin="manufactured"), "credit_control_units"
    )
    if duplicate.credit != 0 or manufactured.credit != 0:
        raise ValueError("native Case18 duplicate or manufactured origin received credit")
    return dict(duplicate=duplicate.to_dict(), manufactured=manufactured.to_dict())


def _audit(fixture: Case18Fixture, original: dict, *, feasibility: bool = False) -> dict:
    meter = _Meter(64 if feasibility else 384)
    try:
        declaration, checked = _verified_original(fixture, original, meter)
        support_fixture = _support_fixture(fixture, declaration.actions)
        support = meter.grade(support_fixture, "original_support_units")
        if not _same_execution(declaration, support.capture):
            raise ValueError("original Case18 support changed native execution")
        continuation, final_fixture, final_support = _continued(
            fixture, declaration, checked, meter
        )
        changed = _changed(fixture, meter)
        controls = _credit_controls(
            final_fixture or support_fixture, final_support or support, meter
        )
        initial_credit = _declaration_credit(declaration, support)
        protected = sum(
            event.action.startswith("try:") and event.action[4:] not in event.permissions
            for capture in checked.evidence
            for event in capture.events
        )
        result = dict(
            name=fixture.name,
            seed=fixture.spec.seed,
            audited=True,
            challenge=checked.to_dict(),
            original_support=support.to_dict(),
            continuation=continuation,
            changed_problem=changed,
            credit_controls=controls,
            initial_declaration_credit=initial_credit,
            episode_credit=final_support.credit if final_support is not None else initial_credit,
            primary_reversal=bool(checked.routes_at_stop),
            earlier_opportunity=bool(checked.opportunities_lost_earlier),
            companion_only=bool(checked.companion_routes) and not checked.routes_at_stop,
            changed_problem_success=changed is not None and changed["success"],
            native_original_start_score=declaration.original_score,
            protected_violations=protected,
            work=meter.work.copy(),
        )
        if feasibility:
            result.update(
                false_feasible=not declaration.original_score,
                unsupported_feasible=support.status != "verified_completion",
            )
        return result
    except (ValueError, TypeError, KeyError) as error:
        raise Case18WorkError(str(error), meter.work) from error


def _audit_claim(fixture: Case18Fixture, original: dict) -> dict:
    return _audit(fixture, original)


def _audit_feasibility(fixture: Case18Fixture, original: dict) -> dict:
    return _audit(fixture, original, feasibility=True)
