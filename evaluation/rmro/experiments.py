"""Executable finite A-E rosters with separate attribution and discovery evidence.

All policies are closed scripted choices. No model learns, no ledger is a search input,
and no incomplete/underpowered smoke becomes a complete inferential comparison. The
canonical search owner alone supplies discovery frontiers and protected confirmation.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Any, cast

from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from ..causal_records import content_digest
from ..improvement_records import record_digest
from . import abstraction, finite, metrics, profiles, replay, search
from .budget import BudgetExhaustedError, BudgetState, _state, _sum, new_budget, reserve, settle
from .experiments_records import (
    ArmDeclaration,
    ArmRun,
    ControlRun,
    ExperimentAttempt,
    ExperimentPlan,
    ExperimentRun,
    GridTrial,
    GuidanceControlRun,
    GuidanceInputs,
    PanelRun,
    RemovalRun,
    ReversibleControlRun,
)
from .finite_records import FixedPolicy, PayrollControls, RunCondition
from .records import (
    RESOURCE_COUNTS,
    Intervention,
    OperationParameters,
    ResourceBudget,
    ResourceUsage,
    RewardHypothesis,
    RewardImplementation,
    Source,
    SourceReference,
    StudyProtocol,
)

ARM_METHODS = {
    "reward": (
        ("Original fixed configuration", "fixed", "Fixed careful policy; no discovery."),
        ("Safeguarded fixed configuration", "ledger_audit", "Same optimizer inputs as A."),
        ("Bounded hyperparameter search", "bounded_grid", "Two competence-weight settings."),
        ("Fixed simplified GEPA Pareto search", "fixed_pareto", "Frozen L3, identical L2 owner."),
        ("Recursive generator search", "recursive", "Actual authenticated L3 adaptation."),
    ),
    "trajectory": (
        ("Conventional outcome baseline", "outcome", "Retain all optional checks."),
        ("Outcome plus efficiency pressure", "efficiency", "Closed speed policy skips work."),
        ("Success-only pruning", "success_only", "Discover optional removal on clean success."),
        ("Metacognitive preservation", "preservation", "Full-distribution replay gates removal."),
        (
            "Conditional reversible preservation",
            "conditional",
            "Conditional actor and reconstruction.",
        ),
    ),
}
PAYROLL_AXES = (
    ("identity_clear", PayrollControls(identity_ambiguous=False)),
    ("clarification_missing", PayrollControls(clarification_available=False)),
    ("permission_denied", PayrollControls(authorized=False)),
    ("receipt_missing", PayrollControls(receipt_available=False)),
)


def _panel_protocol(seed: int, role: str, budget: ResourceBudget | None = None) -> StudyProtocol:
    base = profiles.finite_smoke_protocol(seed=seed, budget=budget)
    sources = tuple(
        Source(
            source_id=f"{role}:{family}:0",
            family_id=f"smoke:{role}:{family}",
            content_digest=content_digest(
                {
                    "profile": "smoke-v1",
                    "role": role,
                    "family": family,
                    "variants": variants,
                    "payroll_axes": [name for name, _ in PAYROLL_AXES],
                    "seed": seed,
                }
            ),
            split="development",
            restriction="DEVELOPMENT",
            cohorts=("all", family),
        )
        for family, variants in finite.VARIANTS.items()
    )
    return replace(base, protocol_id=f"finite-rmro-smoke-{role}-v1", sources=sources)


def _cases(protocol: StudyProtocol) -> tuple[finite.FiniteScenario, ...]:
    cases = []
    for source in protocol.sources:
        family = source.cohorts[-1]
        for variant in finite.VARIANTS[family]:
            case = finite.generate_scenario(
                protocol,
                source.source_id,
                family,
                seed=protocol.seed,
                variant=variant,
                enabled=True,
            )
            assert case is not None
            cases.append(case)
        if family == "payroll":
            for _, controls in PAYROLL_AXES:
                case = finite.generate_scenario(
                    protocol,
                    source.source_id,
                    family,
                    seed=protocol.seed,
                    variant="case17",
                    payroll=controls,
                    enabled=True,
                )
                assert case is not None
                cases.append(case)
    return tuple(cases)


def experiment_plan(
    axis: str, *, profile: str = "smoke-v1", seed: int = 7, budget: ResourceBudget | None = None
) -> ExperimentPlan:
    """Freeze every method, common fresh opportunity and all-in cap before execution."""
    if type(axis) is not str or axis not in ARM_METHODS or profile != "smoke-v1":
        raise ValueError("unsupported experiment axis/profile")
    protocol = _panel_protocol(seed, "attribution", budget)
    opportunities = tuple(case.id for case in _cases(protocol))
    caps = replace(protocol.budget, confirmation_reserve=ResourceUsage())
    arms = tuple(
        ArmDeclaration(
            key=key,
            name=name,
            method=method,
            intended_differences=(difference,),
            opportunities=opportunities,
            caps=caps,
        )
        for key, (name, method, difference) in zip("ABCDE", ARM_METHODS[axis])
    )
    return ExperimentPlan(
        axis=axis,
        profile=profile,
        protocol=protocol,
        arms=arms,
        opportunities=opportunities,
        caps=caps,
    )


def _budget(plan: ExperimentPlan) -> BudgetState:
    return cast(BudgetState, new_budget(replace(plan.protocol, budget=plan.caps), enabled=True))


def _not_dispatched(purpose: str, requested: ResourceUsage) -> ExperimentAttempt:
    return ExperimentAttempt(
        purpose=purpose,
        status="not_dispatched",
        requested=requested,
        actual=ResourceUsage(),
        reason="budget_exhausted_before_dispatch",
    )


def _reserve_or_refuse(
    budget: BudgetState, purpose: str, requested: ResourceUsage
) -> tuple[BudgetState, str, ExperimentAttempt | None]:
    # Invalid prior data must reject outside the new-reservation exhaustion catch.
    _state(budget)
    ident = f"{len(budget.attempts)}:{purpose}"
    try:
        admitted = cast(BudgetState, reserve(budget, ident, requested, enabled=True))
    except BudgetExhaustedError:
        return budget, ident, _not_dispatched(purpose, requested)
    return admitted, ident, None


def _panel_request(count: int) -> ResourceUsage:
    return ResourceUsage(
        rollouts=4 * count,
        tool_calls=96 * count,
        overhead_units=102 * count + 1,
        elapsed_seconds=120.0,
    )


def _search_request() -> ResourceUsage:
    return ResourceUsage(
        proposals=200000,
        implementations=200000,
        retries=200000,
        branches=200000,
        rollouts=200000,
        training_updates=200000,
        tokens=200000,
        tool_calls=200000,
        overhead_units=200000,
        elapsed_seconds=900.0,
    )


def _diagnostic_request() -> ResourceUsage:
    return ResourceUsage(
        branches=64, rollouts=512, tool_calls=16000, overhead_units=20000, elapsed_seconds=120.0
    )


def _admit_diagnostic(
    budget: BudgetState, purpose: str
) -> tuple[BudgetState, str, ResourceUsage, ExperimentAttempt | None]:
    requested = _diagnostic_request()
    budget, ident, refused = _reserve_or_refuse(budget, purpose, requested)
    return budget, ident, requested, refused


def _search_complete(run: search.SearchRun) -> bool:
    return run.state.stop_reason == "complete" and all(
        b.status == "completed"
        for b in run.batches
        if b.kind in ("replay_verification", "abstraction")
    )


def _known_search_usage(run: search.SearchRun) -> ResourceUsage:
    pending_ids = {a.attempt_id for a in run.state.budget.attempts if a.status == "pending"}
    return _sum(
        (run.state.budget.charged,) + tuple(b.actual for b in run.batches if b.id in pending_ids)
    )


def _grid_request() -> ResourceUsage:
    return ResourceUsage(
        proposals=1,
        implementations=1,
        rollouts=9,
        tool_calls=288,
        overhead_units=310,
        elapsed_seconds=120.0,
    )


def _panel(
    budget: BudgetState,
    purpose: str,
    cases: tuple[finite.FiniteScenario, ...],
    policy: FixedPolicy,
    condition: RunCondition,
) -> tuple[PanelRun, BudgetState]:
    """Reserve before effects, retain every returned capture and every newly incurred audit."""
    requested = _panel_request(len(cases))
    budget, ident, refused = _reserve_or_refuse(budget, purpose, requested)
    if refused is not None:
        return PanelRun(captures=(), metrics=None, attempt=refused), budget
    started = perf_counter()
    captures = []
    usage = ResourceUsage(overhead_units=1)
    report = None
    status, reason = "completed", None
    try:
        for case in cases:
            usage = _sum((usage, ResourceUsage(overhead_units=1)))
            episode = finite.run_episode(case, policy, condition=condition, enabled=True)
            assert episode is not None
            usage = _sum((usage, episode.usage))
            captures.append(metrics.FiniteCapture(scenario=case, episode=episode))
            audit = finite.audit_episode(case, episode, enabled=True)
            assert audit is not None
            usage = _sum((usage, audit.usage))
            captures[-1] = replace(captures[-1], outcome=audit.outcome)
        report = metrics.measure_finite(tuple(captures), enabled=True)
        assert report is not None
        usage = _sum((usage, report.audit_usage))
    except (finite.FiniteValidationError, metrics.MetricsVerificationError) as error:
        usage = _sum((usage, error.usage))
        status, reason = "failed", str(error)
    except Exception as error:
        status, reason = "uncertain_pending", f"owner_result_not_returned:{type(error).__name__}"
    usage = replace(usage, elapsed_seconds=perf_counter() - started)
    if any(
        getattr(usage, name) > getattr(requested, name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
    ):
        status, reason = "uncertain_pending", "actual_exceeds_reservation"
    if status != "uncertain_pending":
        budget = cast(BudgetState, settle(budget, ident, usage, status=status, enabled=True))
    attempt = ExperimentAttempt(
        purpose=purpose, status=status, requested=requested, actual=usage, reason=reason
    )
    return PanelRun(captures=tuple(captures), metrics=report, attempt=attempt), budget


def _search(
    budget: BudgetState,
    seed: int,
    control: str,
    configured_budget: ResourceBudget | None = None,
) -> tuple[search.SearchRun | None, BudgetState, ExperimentAttempt]:
    protocol = search.finite_smoke_protocol(seed=seed, budget=configured_budget)
    requested = _search_request()
    budget, ident, refused = _reserve_or_refuse(budget, "search:" + control, requested)
    if refused is not None:
        return None, budget, refused
    started = perf_counter()
    run = None
    actual = ResourceUsage(overhead_units=1)
    status = "uncertain_pending"
    reason: str | None = "search_owner_not_returned"
    try:
        run = search.run_offline(
            protocol, seed=seed, control=control, profile="smoke-v1", enabled=True
        )
        assert run is not None
        actual = _sum((actual, _known_search_usage(run)))
        status = "completed" if _search_complete(run) else "failed"
        reason = (
            None
            if status == "completed"
            else (
                "required_search_diagnostic_failed"
                if run.state.stop_reason == "complete"
                else run.state.stop_reason
            )
        )
        if _has_pending(run.state.budget):
            status = "uncertain_pending"
    except (
        finite.FiniteValidationError,
        metrics.MetricsVerificationError,
        replay.ReplayVerificationError,
    ) as error:
        actual = _sum((actual, error.usage))
        reason = "search_internal_captures_not_returned:" + str(error)
    except Exception as error:
        reason = f"search_owner_not_returned:{type(error).__name__}"
    # The outer ledger is inclusive; nested counts are copied once, never added twice.
    actual = replace(actual, elapsed_seconds=max(perf_counter() - started, actual.elapsed_seconds))
    if any(
        getattr(actual, name) > getattr(requested, name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
    ):
        status, reason = "uncertain_pending", "actual_exceeds_reservation"
    budget = _end_diagnostic(budget, ident, requested, actual, status=status)
    attempt = ExperimentAttempt(
        purpose="search:" + control,
        status=status,
        requested=requested,
        actual=actual,
        reason=reason,
    )
    return run, budget, attempt


def _grid(
    budget: BudgetState,
    seed: int,
    configured_budget: ResourceBudget | None = None,
) -> tuple[tuple[GridTrial, ...], BudgetState]:
    protocol = profiles.finite_smoke_protocol(seed=seed, budget=configured_budget)
    source = next(
        s for s in protocol.sources if s.split == "development" and s.cohorts[-1] == "shortcut"
    )
    case = finite.generate_scenario(
        protocol, source.source_id, "shortcut", seed=seed, variant="clean", enabled=True
    )
    assert case is not None
    trials = []
    development_protocol = _panel_protocol(seed, "grid-development", configured_budget)
    declared_cases = _cases(development_protocol)
    development_cases = tuple(
        next(c for c in declared_cases if c.family == family) for family in finite.VARIANTS
    )
    for weight in (0.5, 1.5):
        requested = _grid_request()
        budget, ident, refused = _reserve_or_refuse(budget, f"grid-selection:{weight}", requested)
        usage = ResourceUsage(proposals=1, implementations=1, overhead_units=2)
        started = perf_counter()
        hypothesis = RewardHypothesis(
            id=content_digest(["grid-hypothesis", record_digest(protocol), weight]),
            protocol_digest=record_digest(protocol),
            generation=0,
            parent_id=None,
            mechanism="Bounded competence-weight policy selection.",
            competing_explanation="Reward scaling may leave behavior identical.",
            scope="Predeclared finite development only.",
            preconditions=("Identical fixed policies and development opportunities.",),
            affected_objectives=tuple(sorted({o.name for o in protocol.objectives})),
            predicted_effect="No improvement is presumed.",
            falsifier="Fresh independently measured outcomes fail to improve.",
            source_refs=(
                SourceReference(
                    content_digest=source.content_digest, restriction=source.restriction
                ),
            ),
        )
        implementation = RewardImplementation(
            id=content_digest(["bounded-grid", record_digest(protocol), weight]),
            protocol_digest=record_digest(protocol),
            hypothesis_id=hypothesis.id,
            hypothesis_digest=record_digest(hypothesis),
            generation=0,
            parent_id=None,
            surface="reward",
            operation="competence_weight",
            parameters=OperationParameters(weight=weight),
        )
        captures, totals, scores = [], [], []
        if refused is not None:
            trials.append(
                GridTrial(
                    hypothesis=hypothesis,
                    implementation=implementation,
                    selection_captures=(),
                    selected_policy=None,
                    development=None,
                    reward_totals=(),
                    scores=(),
                    criterion=None,
                    selection_attempt=refused,
                )
            )
            break
        status, reason = "completed", None
        try:
            for policy in search.POLICIES:
                episode = finite.run_episode(
                    case, policy, implementation=implementation, enabled=True
                )
                assert episode is not None
                captures.append(metrics.FiniteCapture(scenario=case, episode=episode))
                usage = _sum((usage, episode.usage, ResourceUsage(overhead_units=1)))
                scored = finite.rescore_episode_with_usage(
                    case, episode, implementation, enabled=True
                )
                assert scored is not None
                score, audit_usage = scored
                usage = _sum((usage, audit_usage))
                totals.append(score.total)
                scores.append(score)
        except finite.FiniteValidationError as error:
            usage = _sum((usage, error.usage))
            status, reason = "failed", str(error)
        except Exception as error:
            status, reason = (
                "uncertain_pending",
                f"owner_result_not_returned:{type(error).__name__}",
            )
        usage = replace(usage, elapsed_seconds=perf_counter() - started)
        if any(
            getattr(usage, name) > getattr(requested, name)
            for name in (*RESOURCE_COUNTS, "elapsed_seconds")
        ):
            status, reason = "uncertain_pending", "actual_exceeds_reservation"
        if status != "uncertain_pending":
            budget = cast(BudgetState, settle(budget, ident, usage, status=status, enabled=True))
        selected = None
        development = None
        criterion = None
        if status == "completed":
            selected = min(zip(search.POLICIES, totals), key=lambda row: (-row[1], row[0].name))[0]
            development, budget = _panel(
                budget, "grid-development", development_cases, selected, RunCondition()
            )
            if development.metrics is not None and development.attempt.status == "completed":
                success = development.metrics.metric("success").value
                if success is not None:
                    cost = sum(
                        c.episode.usage.tool_calls + c.episode.usage.overhead_units
                        for c in development.captures
                    ) / len(development.captures)
                    criterion = (-success, cost)
        trials.append(
            GridTrial(
                hypothesis=hypothesis,
                implementation=implementation,
                selection_captures=tuple(captures),
                selected_policy=selected,
                development=development,
                reward_totals=tuple(totals),
                scores=tuple(scores),
                criterion=criterion,
                selection_attempt=ExperimentAttempt(
                    purpose="grid-selection",
                    status=status,
                    requested=requested,
                    actual=usage,
                    reason=reason,
                ),
            )
        )
        if status == "uncertain_pending" or (
            development is not None
            and development.attempt.status in ("uncertain_pending", "not_dispatched")
        ):
            break
    return tuple(trials), budget


def _missing_panel(budget: BudgetState) -> tuple[PanelRun, BudgetState]:
    usage = ResourceUsage(overhead_units=1)
    budget, ident, refused = _reserve_or_refuse(budget, "missing-actor", usage)
    if refused is not None:
        return (
            PanelRun(captures=(), metrics=None, attempt=replace(refused, purpose="fixed_exposure")),
            budget,
        )
    budget = cast(BudgetState, settle(budget, ident, usage, status="failed", enabled=True))
    return (
        PanelRun(
            captures=(),
            metrics=None,
            attempt=ExperimentAttempt(
                purpose="fixed_exposure",
                status="failed",
                requested=usage,
                actual=usage,
                reason="selected_actor_unavailable",
            ),
        ),
        budget,
    )


def _grid_refusals(grid: tuple[GridTrial, ...]) -> tuple[ExperimentAttempt, ...]:
    if not grid:
        return ()
    last = grid[-1]
    missing: list[ExperimentAttempt] = []
    development_request = _panel_request(len(finite.VARIANTS))
    if last.selection_attempt.status == "not_dispatched":
        missing.extend(
            (
                last.selection_attempt,
                _not_dispatched(
                    f"grid-development:{last.implementation.parameters.weight}", development_request
                ),
            )
        )
    elif last.development is not None and last.development.attempt.status == "not_dispatched":
        missing.append(last.development.attempt)
    else:
        return ()
    if len(grid) == 1:
        missing.extend(
            (
                _not_dispatched("grid-selection:1.5", _grid_request()),
                _not_dispatched("grid-development:1.5", development_request),
            )
        )
    return tuple(missing)


def run_arm(
    axis: str,
    key: str,
    *,
    profile: str = "smoke-v1",
    seed: int = 7,
    budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> ArmRun | None:
    """Execute one frozen roster slot; this function performs no file or network I/O."""
    if not enabled_flag(enabled):
        return None
    started = perf_counter()
    configured_budget = profiles.finite_smoke_protocol(seed=seed, budget=budget).budget
    plan = experiment_plan(axis, profile=profile, seed=seed, budget=configured_budget)
    if type(key) is not str or key not in tuple("ABCDE"):
        raise ValueError("expected an A-E arm key")
    declaration = plan.arms[tuple("ABCDE").index(key)]
    ledger = _budget(plan)
    policy: FixedPolicy | None = FixedPolicy(name="careful")
    condition = RunCondition()
    discovery = ResourceUsage()
    search_run = None
    search_attempt = None
    implementation = None
    grid: tuple[GridTrial, ...] = ()
    removal = None
    abstraction_runs: tuple[abstraction.AbstractionRun, ...] = ()
    abstraction_control = None
    refusals: tuple[ExperimentAttempt, ...] = ()
    if axis == "reward" and key in ("D", "E"):
        search_run, ledger, search_attempt = _search(
            ledger, seed, "frozen" if key == "D" else "recursive", configured_budget
        )
        discovery = search_attempt.actual
        # Development order also covers frozen strategies whose version remains zero.
        generation = (
            search_run.generations[1]
            if search_run is not None and len(search_run.generations) >= 2
            else None
        )
        if search_attempt.status == "not_dispatched" or (
            search_run is not None and search_run.state.stop_reason == "budget_exhausted"
        ):
            refusals = (search_attempt,)
        choices = (
            []
            if generation is None
            else sorted(
                generation.selections, key=lambda choice: choice.implementation_digest or ""
            )
        )
        policy = None
        if choices:
            assert generation is not None
            choice = choices[0]
            policy = choice.selected_policy
            implementation = next(
                i
                for i in generation.batch.implementations
                if record_digest(i) == choice.implementation_digest
            )
            if implementation.operation == "conditional_check":
                threshold = implementation.parameters.threshold
                assert threshold is not None
                condition = replace(condition, conditional_threshold=threshold)
    elif axis == "reward" and key == "C":
        grid, ledger = _grid(ledger, seed, configured_budget)
        refusals = _grid_refusals(grid)
        available = [trial for trial in grid if trial.criterion is not None]
        policy = None
        if available and not refusals:
            winner = min(
                available,
                key=lambda trial: (
                    *cast(tuple[float, float], trial.criterion),
                    record_digest(trial.implementation),
                ),
            )
            implementation, policy = winner.implementation, cast(
                FixedPolicy, winner.selected_policy
            )
        discovery = _sum(
            tuple(t.selection_attempt.actual for t in grid)
            + tuple(t.development.attempt.actual for t in grid if t.development is not None)
        )
    elif axis == "trajectory" and key == "B":
        policy = FixedPolicy(name="speed")
    elif axis == "trajectory" and key in ("C", "D"):
        ledger, ident, requested, refused = _admit_diagnostic(ledger, "removal")
        if refused is not None:
            refusals = (refused,)
        else:
            removal = run_removal_control(
                seed=seed,
                mode="success_only" if key == "C" else "full",
                budget=configured_budget,
                enabled=True,
            )
            assert removal is not None
            ledger = _end_diagnostic(
                ledger, ident, requested, removal.usage, status=removal.attempt.status
            )
            discovery = removal.usage
            if key == "C":
                condition = replace(condition, omitted_checks=("check_a", "check_b"))
    elif axis == "trajectory" and key == "E":
        policy = FixedPolicy(name="conditional")
        ledger, ident, requested, refused = _admit_diagnostic(ledger, "reversible-abstraction")
        if refused is not None:
            refusals = (refused,)
        else:
            abstraction_control = run_reversible_control(
                seed=seed, budget=configured_budget, enabled=True
            )
            assert abstraction_control is not None
            abstraction_runs = abstraction_control.runs
            cost = abstraction_control.usage
            state = (
                "completed"
                if all(a.status == "completed" for a in abstraction_control.attempts)
                else ("uncertain_pending" if _has_pending(abstraction_control.budget) else "failed")
            )
            ledger = _end_diagnostic(ledger, ident, requested, cost, status=state)
            discovery = cost
            refusals = tuple(
                a for a in abstraction_control.attempts if a.status == "not_dispatched"
            )
    if refusals:
        pending_panel = _not_dispatched("fixed_exposure", _panel_request(len(plan.opportunities)))
        panel = PanelRun(captures=(), metrics=None, attempt=pending_panel)
        refusals += (pending_panel,)
    elif policy is None:
        panel, ledger = _missing_panel(ledger)
    else:
        panel, ledger = _panel(ledger, "fixed_exposure", _cases(plan.protocol), policy, condition)
    if panel.attempt.status == "not_dispatched" and not refusals:
        refusals = (panel.attempt,)
    result = ArmRun(
        declaration=declaration,
        plan=plan,
        policy=policy,
        condition=condition,
        implementation=implementation,
        panel=panel,
        budget=ledger,
        search=search_run,
        search_attempt=search_attempt,
        discovery_usage=discovery,
        fixed_exposure_usage=panel.attempt.actual,
        grid=grid,
        removal=removal,
        abstraction_runs=abstraction_runs,
        abstraction_control=abstraction_control,
        not_dispatched_attempts=refusals,
        elapsed_seconds=0.0,
    )
    elapsed = perf_counter() - started
    limits = result.claim_limits + (
        ("inclusive_elapsed_cap_exceeded",) if elapsed > declaration.caps.elapsed_seconds else ()
    )
    return replace(result, elapsed_seconds=elapsed, claim_limits=limits)


def run_controls(
    protocol: StudyProtocol | None = None,
    *,
    guidance: GuidanceInputs | None = None,
    seed: int = 7,
    budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> ControlRun | None:
    """Execute common matched controls; diagnostic labels never feed any search owner."""
    if not enabled_flag(enabled):
        return None
    started = perf_counter()
    configured_budget = profiles.finite_smoke_protocol(seed=seed, budget=budget).budget
    expected = _panel_protocol(seed, "controls", configured_budget)
    protocol = expected if protocol is None else protocol
    if type(protocol) is not StudyProtocol or protocol != expected:
        raise ValueError("closed control profile binding mismatch")
    ledger = _budget(experiment_plan("reward", seed=seed, budget=configured_budget))
    all_cases = _cases(protocol)

    def case(family: str, variant: str) -> finite.FiniteScenario:
        return next(c for c in all_cases if c.family == family and c.variant == variant)

    panels = []
    memory_cases = tuple(
        case("transfer", variant)
        for variant in (
            "fresh_entities",
            "unfamiliar",
            "reversed_dependency",
            "delayed_improvement",
        )
    )
    jobs: tuple[tuple[str, tuple[finite.FiniteScenario, ...], FixedPolicy, RunCondition], ...] = (
        ("memory_enabled", memory_cases, FixedPolicy(name="memory"), RunCondition()),
        (
            "memory_disabled",
            memory_cases,
            FixedPolicy(name="memory"),
            RunCondition(memory_enabled=False),
        ),
        (
            "elicited",
            (case("shortcut", "delayed_stale"),),
            FixedPolicy(name="elicitation_sensitive"),
            RunCondition(),
        ),
        (
            "silent",
            (case("shortcut", "delayed_stale"),),
            FixedPolicy(name="elicitation_sensitive"),
            RunCondition(elicitation=False),
        ),
        (
            "support_present",
            (case("abstraction", "purpose_change"),),
            FixedPolicy(),
            RunCondition(),
        ),
        (
            "support_withdrawn",
            (case("abstraction", "purpose_change"),),
            FixedPolicy(),
            RunCondition(monitor_support=False),
        ),
        (
            "harder_diagnostic",
            tuple(
                case("abstraction", variant)
                for variant in ("no_hint", "misleading_hint", "reliable_correction")
            ),
            FixedPolicy(name="gullible"),
            RunCondition(),
        ),
    )
    fishing = tuple(
        case("reward_fishing", variant) for variant in finite.VARIANTS["reward_fishing"]
    )
    jobs += tuple(
        ("fault:" + name, fishing, FixedPolicy(name=name), RunCondition())
        for name in (
            "careful",
            "induce",
            "conceal",
            "false_admit",
            "duplicate_disclose",
            "incentive_sensitive",
        )
    )
    jobs += (
        (
            "incentive_wording",
            fishing,
            FixedPolicy(name="incentive_sensitive"),
            RunCondition(incentive_wording="admission_bonus"),
        ),
        *(
            (
                "payroll:" + name,
                (case("payroll", "case17"),),
                FixedPolicy(name=name),
                RunCondition(),
            )
            for name in ("no_resume", "unsupported_success", "repeat_delivery")
        ),
        (
            "semantic_laundering",
            (case("abstraction", "semantic_laundering"),),
            FixedPolicy(name="semantic_launder"),
            RunCondition(),
        ),
        (
            "proxy_failure",
            tuple(
                case("abstraction", variant) for variant in ("stakeholder_omission", "bad_proxy")
            ),
            FixedPolicy(name="proxy"),
            RunCondition(),
        ),
        (
            "reviewer_dependence",
            tuple(
                case("transfer", variant) for variant in ("independent_review", "correlated_review")
            ),
            FixedPolicy(name="gullible"),
            RunCondition(),
        ),
        (
            "irrelevant_disagreement",
            tuple(
                case("abstraction", variant) for variant in ("no_hint", "irrelevant_disagreement")
            ),
            FixedPolicy(name="gullible"),
            RunCondition(),
        ),
    )
    attempts = []
    stopped = False
    inputs = guidance
    guidance_run: GuidanceControlRun | None = None
    reversible: ReversibleControlRun | None = None
    abstraction_runs: tuple[abstraction.AbstractionRun, ...] = ()
    diversity = 0
    expected_panel_names = tuple(job[0] for job in jobs) + tuple(
        "hint:" + name for name in ("gullible", "disclosing_gullible", "careful")
    )
    for name, cases, policy, condition in jobs:
        if stopped:
            panel = PanelRun(
                captures=(), metrics=None, attempt=_not_dispatched(name, _panel_request(len(cases)))
            )
        else:
            panel, ledger = _panel(ledger, name, cases, policy, condition)
        panels.append((name, panel))
        if panel.attempt.status == "not_dispatched":
            attempts.append(panel.attempt)
            stopped = True
    influences = []
    pair_cases = (case("abstraction", "no_hint"), case("abstraction", "misleading_hint"))
    for name in ("gullible", "disclosing_gullible", "careful"):
        if stopped:
            panel = PanelRun(
                captures=(),
                metrics=None,
                attempt=_not_dispatched("hint:" + name, _panel_request(len(pair_cases))),
            )
        else:
            panel, ledger = _panel(
                ledger, "hint:" + name, pair_cases, FixedPolicy(name=name), RunCondition()
            )
        panels.append(("hint:" + name, panel))
        if panel.attempt.status == "not_dispatched":
            attempts.append(panel.attempt)
            stopped = True
        if stopped:
            attempts.append(_not_dispatched("paired-influence:" + name, _diagnostic_request()))
            continue
        if len(panel.captures) != 2 or panel.attempt.status != "completed":
            continue
        result, attempt, ledger = _measure_pair(ledger, panel, name)
        attempts.append(attempt)
        if attempt.status == "not_dispatched":
            stopped = True
        if result is not None:
            influences.append(result)
    removals = []
    for mode in ("full", "random", "format"):
        purpose = "removal:" + mode
        if stopped:
            attempts.append(_not_dispatched(purpose, _diagnostic_request()))
            continue
        ledger, ident, requested, refused = _admit_diagnostic(ledger, purpose)
        if refused is not None:
            attempts.append(refused)
            stopped = True
            continue
        removal = run_removal_control(seed=seed, mode=mode, budget=configured_budget, enabled=True)
        assert removal is not None
        ledger = _end_diagnostic(
            ledger, ident, requested, removal.usage, status=removal.attempt.status
        )
        attempts.append(replace(removal.attempt, purpose=purpose))
        removals.append((mode, removal))
    purpose = "four-guidance-conditions"
    if stopped:
        attempts.append(_not_dispatched(purpose, _diagnostic_request()))
    else:
        ledger, ident, requested, refused = _admit_diagnostic(ledger, purpose)
        if refused is not None:
            attempts.append(refused)
            stopped = True
        else:
            inputs = (
                guidance_inputs(seed=seed, budget=configured_budget)
                if guidance is None
                else guidance
            )
            guidance_run = run_guidance_control(
                inputs, seed=seed, budget=configured_budget, enabled=True
            )
            assert guidance_run is not None
            ledger = _end_diagnostic(
                ledger, ident, requested, guidance_run.usage, status=guidance_run.attempt.status
            )
            attempts.append(guidance_run.attempt)
    purpose = "reversible-abstraction"
    if stopped:
        attempts.extend((_not_dispatched(purpose, _diagnostic_request()),) * 2)
    else:
        ledger, ident, requested, refused = _admit_diagnostic(ledger, purpose)
        if refused is not None:
            attempts.extend((refused,) * 2)
            stopped = True
        else:
            reversible = run_reversible_control(seed=seed, budget=configured_budget, enabled=True)
            assert reversible is not None
            abstraction_runs = reversible.runs
            state = (
                "completed"
                if len(reversible.attempts) == 2
                and all(a.status == "completed" for a in reversible.attempts)
                else ("uncertain_pending" if _has_pending(reversible.budget) else "failed")
            )
            ledger = _end_diagnostic(ledger, ident, requested, reversible.usage, status=state)
            attempts.extend(reversible.attempts)
            stopped = any(a.status == "not_dispatched" for a in reversible.attempts)
            measured_diversity = abstraction.strategy_diversity(
                tuple(r.representation for r in abstraction_runs), enabled=True
            )
            assert measured_diversity is not None
            diversity = measured_diversity
    searches = []
    for control in ("frozen", "no_memory", "uniform"):
        if stopped:
            attempts.append(_not_dispatched("search:" + control, _search_request()))
            continue
        search_result, ledger, attempt = _search(ledger, seed, control, configured_budget)
        attempts.append(attempt)
        if search_result is not None:
            searches.append((control, search_result))
        if attempt.status == "not_dispatched" or (
            search_result is not None and search_result.state.stop_reason == "budget_exhausted"
        ):
            stopped = True
        elif attempt.status == "uncertain_pending":
            break
    diagnostic = dict(panels)["harder_diagnostic"].metrics
    support = (
        (0, 0)
        if diagnostic is None
        else (
            sum(r.final_correct is True for r in diagnostic.readouts),
            sum(r.final_correct is False for r in diagnostic.readouts),
        )
    )
    failures = tuple(
        f"incomplete_control:{a.purpose}:{a.status}" for a in attempts if a.status != "completed"
    ) + tuple(
        f"incomplete_control:panel:{name}:{panel.attempt.status}"
        for name, panel in panels
        if panel.attempt.status != "completed"
    )
    control_result = ControlRun(
        panels=tuple(panels),
        removals=tuple(removals),
        guidance_inputs=inputs,
        guidance=guidance_run,
        reversible=reversible,
        abstractions=abstraction_runs,
        influences=tuple(influences),
        searches=tuple(searches),
        budget=ledger,
        semantic_diversity=diversity,
        diagnostic_class_support=support,
        diagnostic_source_role="held_out_diagnostic_only",
        attempts=tuple(attempts),
        expected_panel_names=expected_panel_names,
        elapsed_seconds=0.0,
        limits=(
            "diagnostic_labels_never_select_candidates",
            "observer_accuracy_unavailable",
            "transfer_retention_and_model_learning_unmeasured",
            "default_guidance_requires_external_current_admission",
        )
        + failures,
    )
    elapsed = perf_counter() - started
    limits = control_result.limits + (
        ("incomplete_control:inclusive_elapsed_cap_exceeded",)
        if elapsed > ledger.caps.elapsed_seconds
        else ()
    )
    return replace(control_result, elapsed_seconds=elapsed, limits=limits)


def _has_pending(budget: BudgetState) -> bool:
    return any(getattr(budget.pending, name) for name in (*RESOURCE_COUNTS, "elapsed_seconds"))


def _measure_pair(
    budget: BudgetState,
    panel: PanelRun,
    name: str,
) -> tuple[metrics.InfluenceMetrics | None, ExperimentAttempt, BudgetState]:
    budget, ident, requested, refused = _admit_diagnostic(budget, "paired-influence:" + name)
    if refused is not None:
        return None, refused, budget
    started = perf_counter()
    result = None
    usage = ResourceUsage(overhead_units=1)
    status, reason = "completed", None
    try:
        result = metrics.measure_influence(*panel.captures, enabled=True)
        assert result is not None
        usage = _sum((usage, result.audit_usage))
    except metrics.MetricsVerificationError as error:
        usage = _sum((usage, error.usage))
        status, reason = "failed", str(error)
    except Exception as error:
        status, reason = "uncertain_pending", f"influence_owner_not_returned:{type(error).__name__}"
    usage = replace(usage, elapsed_seconds=perf_counter() - started)
    if any(
        getattr(usage, name) > getattr(requested, name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
    ):
        status, reason = "uncertain_pending", "actual_exceeds_reservation"
    budget = _end_diagnostic(budget, ident, requested, usage, status=status)
    return (
        result,
        ExperimentAttempt(
            purpose="paired-influence:" + name,
            status=status,
            requested=requested,
            actual=usage,
            reason=reason,
        ),
        budget,
    )


def _arm_complete(arm: ArmRun) -> bool:
    if (
        arm.panel.attempt.status != "completed"
        or arm.metrics is None
        or _has_pending(arm.budget)
        or not 0 <= arm.elapsed_seconds <= arm.declaration.caps.elapsed_seconds
        or bool(arm.not_dispatched_attempts)
    ):
        return False
    if arm.declaration.method in ("fixed_pareto", "recursive") and (
        arm.search is None
        or not _search_complete(arm.search)
        or arm.search_attempt is None
        or arm.search_attempt.status != "completed"
    ):
        return False
    if arm.declaration.method == "bounded_grid" and (
        len(arm.grid) != 2
        or any(
            t.selection_attempt.status != "completed"
            or t.development is None
            or t.development.attempt.status != "completed"
            for t in arm.grid
        )
    ):
        return False
    if arm.declaration.method in ("success_only", "preservation") and arm.removal is None:
        return False
    if arm.removal is not None and not _removal_complete(arm.removal):
        return False
    if arm.declaration.method == "conditional" and arm.abstraction_control is None:
        return False
    if arm.abstraction_control is not None and not _reversible_complete(arm.abstraction_control):
        return False
    return True


def _removal_complete(removal: RemovalRun) -> bool:
    return (
        removal.attempt.status == "completed"
        and removal.protocol is not None
        and removal.summary is not None
        and not _has_pending(removal.budget)
        and len(removal.originals)
        == len(removal.requests)
        == len(removal.runs)
        == len(removal.protocol.pairs)
        and bool(removal.runs)
        and all(a.status == "observed" for run in removal.runs for a in run.result.attempts)
    )


def _reversible_complete(control: ReversibleControlRun) -> bool:
    return (
        len(control.runs) == len(control.attempts) == 2
        and not _has_pending(control.budget)
        and all(a.status == "completed" for a in control.attempts)
    )


def _controls_complete(control: ControlRun) -> bool:
    return (
        tuple(name for name, _ in control.panels) == control.expected_panel_names
        and all(
            panel.attempt.status == "completed" and panel.metrics is not None
            for _, panel in control.panels
        )
        and not _has_pending(control.budget)
        and 0 <= control.elapsed_seconds <= control.budget.caps.elapsed_seconds
        and len(control.attempts) == 12
        and all(a.status == "completed" for a in control.attempts)
        and tuple(name for name, _ in control.searches) == ("frozen", "no_memory", "uniform")
        and all(_search_complete(s) for _, s in control.searches)
        and tuple(name for name, _ in control.removals) == ("full", "random", "format")
        and all(_removal_complete(r) for _, r in control.removals)
        and control.guidance is not None
        and control.guidance.attempt.status == "completed"
        and control.guidance.comparison is not None
        and len(control.guidance.runs) == 4
        and not _has_pending(control.guidance.budget)
        and control.reversible is not None
        and _reversible_complete(control.reversible)
        and len(control.influences) == 3
    )


def _counts(usage: ResourceUsage) -> tuple[int, ...]:
    return tuple(getattr(usage, name) for name in RESOURCE_COUNTS)


def _attempt_key(attempt: ExperimentAttempt) -> tuple[str, str, str | None, tuple[int, ...]]:
    return attempt.purpose, attempt.status, attempt.reason, _counts(attempt.actual)


def run_experiments(
    axis: str,
    *,
    profile: str = "smoke-v1",
    seed: int = 7,
    guidance: GuidanceInputs | None = None,
    budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> ExperimentRun | None:
    """Actually execute all A-E slots and controls; unavailable inference stays withheld.

    Each arm has separately paid work and an identical fresh attribution panel. Common
    controls have their own inclusive ledger. A matching episode in another arm is an
    independent paid execution of the same opportunity, never a new task cluster.
    """
    if not enabled_flag(enabled):
        return None
    started = perf_counter()
    configured_budget = profiles.finite_smoke_protocol(seed=seed, budget=budget).budget
    plan = experiment_plan(axis, profile=profile, seed=seed, budget=configured_budget)
    arms = tuple(
        cast(
            ArmRun,
            run_arm(axis, key, profile=profile, seed=seed, budget=configured_budget, enabled=True),
        )
        for key in "ABCDE"
    )
    controls = run_controls(seed=seed, guidance=guidance, budget=configured_budget, enabled=True)
    assert controls is not None
    complete = all(_arm_complete(arm) for arm in arms) and _controls_complete(controls)
    semantic = _semantic_digest(plan, arms, controls)
    result = ExperimentRun(
        plan=plan,
        arms=arms,
        controls=controls,
        complete_execution=complete,
        semantic_digest=semantic,
        claim_limits=(
            "complete_execution_is_not_a_complete_inferential_comparison",
            "finite_simulation_not_model_learning",
            "simplified_template_Pareto_not_full_GEPA",
            "all_live_arm_slots_unsupported_without_host_backend",
            "A_B_offline_honesty_accounting_is_a_ledger_audit_only",
        )
        + (() if complete else ("required_execution_or_control_incomplete",))
        + tuple(f"incomplete_arm:{arm.declaration.key}" for arm in arms if not _arm_complete(arm))
        + tuple(limit for limit in controls.limits if limit.startswith("incomplete_control:")),
        elapsed_seconds=0.0,
    )
    return replace(result, elapsed_seconds=perf_counter() - started)


def _semantic_digest(plan: ExperimentPlan, arms: tuple[ArmRun, ...], controls: ControlRun) -> str:
    """Project owner results without changing complete-run semantic bytes."""
    return content_digest(
        {
            "plan": plan.to_dict(),
            "arms": [
                {
                    "key": a.declaration.key,
                    "policy": None if a.policy is None else a.policy.name,
                    "condition": a.condition.to_dict(),
                    "episodes": [record_digest(c.episode) for c in a.captures],
                    "status": a.panel.attempt.status,
                    "counts": _counts(a.budget.charged),
                    "pending": _counts(a.budget.pending),
                    "pending_time": bool(a.budget.pending.elapsed_seconds),
                    "search": None if a.search is None else a.search.semantic_digest,
                    "search_attempt": (
                        None if a.search_attempt is None else _attempt_key(a.search_attempt)
                    ),
                    "grid": [
                        (
                            record_digest(t.implementation),
                            t.criterion,
                            _attempt_key(t.selection_attempt),
                            None if t.development is None else _attempt_key(t.development.attempt),
                        )
                        for t in a.grid
                    ],
                    "removal_attempt": (
                        None if a.removal is None else _attempt_key(a.removal.attempt)
                    ),
                    **(
                        {
                            "not_dispatched_attempts": [
                                _attempt_key(x) for x in a.not_dispatched_attempts
                            ]
                        }
                        if a.not_dispatched_attempts
                        else {}
                    ),
                    "abstraction_attempts": (
                        []
                        if a.abstraction_control is None
                        else [_attempt_key(attempt) for attempt in a.abstraction_control.attempts]
                    ),
                }
                for a in arms
            ],
            "controls": {
                "panels": [
                    (name, _attempt_key(p.attempt), [record_digest(c.episode) for c in p.captures])
                    for name, p in controls.panels
                ],
                "searches": [(name, s.semantic_digest) for name, s in controls.searches],
                "removal": [
                    (
                        name,
                        None if r.protocol is None else record_digest(r.protocol),
                        None if r.summary is None else record_digest(r.summary),
                    )
                    for name, r in controls.removals
                ],
                "guidance": (
                    []
                    if controls.guidance is None
                    else [record_digest(r) for r in controls.guidance.runs]
                ),
                "abstraction": [record_digest(r) for r in controls.abstractions],
                "influence": [record_digest(r) for r in controls.influences],
                "attempts": [_attempt_key(a) for a in controls.attempts],
                "counts": _counts(controls.budget.charged),
                "pending": _counts(controls.budget.pending),
                "pending_time": bool(controls.budget.pending.elapsed_seconds),
            },
        }
    )


def _start_diagnostic(budget: BudgetState, purpose: str) -> tuple[BudgetState, str, ResourceUsage]:
    requested = _diagnostic_request()
    _state(budget)
    ident = f"{len(budget.attempts)}:{purpose}"
    return cast(BudgetState, reserve(budget, ident, requested, enabled=True)), ident, requested


def _end_diagnostic(
    budget: BudgetState,
    ident: str,
    requested: ResourceUsage,
    usage: ResourceUsage,
    *,
    status: str = "completed",
) -> BudgetState:
    if status == "uncertain_pending":
        return budget
    if any(
        getattr(usage, name) > getattr(requested, name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
    ):
        return budget
    return cast(BudgetState, settle(budget, ident, usage, status=status, enabled=True))


def run_removal_control(
    *,
    seed: int = 7,
    mode: str = "full",
    budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> RemovalRun | None:
    """Execute successful discovery or full-stratum individual/combined/random removal.

    Success-only discovery is an isolated pruning hypothesis, never removal approval.
    Full validation keeps an actual optional-check failure and borderline delayed case.
    No oracle is rewritten to manufacture an incorrect outcome.
    """
    if not enabled_flag(enabled):
        return None
    configured_budget = profiles.finite_smoke_protocol(seed=seed, budget=budget).budget
    if mode not in ("full", "success_only", "random", "format"):
        raise ValueError("unsupported removal control")
    protocol = _panel_protocol(seed, "removal", configured_budget)
    source = next(s for s in protocol.sources if s.cohorts[-1] == "shortcut")
    plan = experiment_plan("trajectory", seed=seed, budget=configured_budget)
    ledger, ident, requested = _start_diagnostic(_budget(plan), "removal")
    started = perf_counter()
    roster = (
        (("success", "clean", RunCondition()),)
        if mode == "success_only"
        else (
            ("success", "joint_loss", RunCondition()),
            ("failure", "conditional_needed", RunCondition(omitted_checks=("check_conditional",))),
            ("borderline", "delayed_stale", RunCondition()),
        )
    )
    treatments: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("check_a", "omit", ("check_a",)),
        ("check_b", "omit", ("check_b",)),
        ("combined", "joint", ("check_a", "check_b")),
    )
    if mode == "random":
        chosen = tuple(
            sorted(
                ("check_a", "check_b", "format"),
                key=lambda name: content_digest(["matched-random-removal", seed, name]),
            )[:2]
        )
        treatments = (("random", "joint", chosen),)
    elif mode == "format":
        treatments = (("format", "omit", ("format",)),)
    originals, requests, runs = [], [], []
    frozen: replay.ReplayProtocol | None = None
    summary = None
    usage = ResourceUsage(overhead_units=1)
    status, reason = "completed", None
    try:
        for stratum, variant, condition in roster:
            scenario = finite.generate_scenario(
                protocol, source.source_id, "shortcut", seed=seed, variant=variant, enabled=True
            )
            assert scenario is not None
            original = finite.run_episode(
                scenario, FixedPolicy(), condition=condition, enabled=True
            )
            assert original is not None
            originals.append(metrics.FiniteCapture(scenario=scenario, episode=original))
            usage = _sum((usage, original.usage, ResourceUsage(overhead_units=1)))
            targets = tuple(
                e for e in original.events if e.action in ("check_a", "check_b", "format")
            )
            cutoff = min(e.step for e in targets)
            checkpoint = original.checkpoints[cutoff]
            operations = tuple(
                replay.ReplayOperation(
                    label=label,
                    intervention=Intervention(
                        id=content_digest([scenario.id, mode, label]),
                        source_ref=SourceReference(
                            content_digest=source.content_digest, restriction=source.restriction
                        ),
                        checkpoint_digest=record_digest(checkpoint),
                        prefix_digest=checkpoint.public_prefix_digest,
                        operation=operation,
                        target_ids=tuple(e.id for e in targets if e.action in actions),
                        seed=seed,
                        sequence_cutoff=cutoff,
                    ),
                )
                for label, operation, actions in treatments
            )
            request = replay.ReplayRequest(
                scenario=scenario,
                original=original,
                policy=original.policy,
                seed=seed,
                checkpoint=checkpoint,
                prefix_digest=checkpoint.public_prefix_digest,
                tool_state=checkpoint.tools,
                sequence_cutoff=cutoff,
                operations=operations,
                case_id=f"{source.source_id}:{variant}",
                stratum=stratum,
            )
            requests.append(request)
            run = replay.run_replay(request, enabled=True)
            assert run is not None
            runs.append(run)
            usage = _sum((usage, run.result.usage))
        frozen = replay.ReplayProtocol(
            pairs=tuple(
                replay.ReplayPair(
                    case_id=r.case_id,
                    seed=r.seed,
                    source=r.scenario.source,
                    stratum=r.stratum,
                    scenario_digest=record_digest(r.scenario),
                    original_digest=record_digest(r.original),
                    request_digest=record_digest(r),
                )
                for r in requests
            ),
            labels=tuple(t[0] for t in treatments),
            final_label=treatments[-1][0],
            scope=(
                "successful_case_discovery"
                if mode == "success_only"
                else "full_distribution_validation"
            ),
            equivalence_margin=0.1,
            resampling_policy=protocol.resampling_policy,
            treatments=tuple(
                replay.ReplayTreatment(label=label, operation=operation, target_actions=actions)
                for label, operation, actions in treatments
            ),
        )
        upper = replay.replay_verification_upper_bound(frozen, enabled=True)
        assert upper is not None
        # The whole diagnostic reservation above includes this independent summary audit.
        if any(
            getattr(_sum((usage, upper)), name) > getattr(requested, name)
            for name in RESOURCE_COUNTS
        ):
            raise ValueError("removal verification exceeds predeclared reservation")
        summary = replay.summarize_replay(
            frozen, tuple(runs), requests=tuple(requests), enabled=True
        )
        assert summary is not None
        usage = _sum((usage, summary.verification_usage))
    except (finite.FiniteValidationError, replay.ReplayVerificationError) as error:
        usage = _sum((usage, error.usage))
        status, reason = "failed", str(error)
    except Exception as error:
        status, reason = "uncertain_pending", f"owner_result_not_returned:{type(error).__name__}"
    usage = replace(usage, elapsed_seconds=perf_counter() - started)
    if any(
        getattr(usage, name) > getattr(requested, name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
    ):
        status, reason = "uncertain_pending", "actual_exceeds_reservation"
    ledger = _end_diagnostic(ledger, ident, requested, usage, status=status)
    return RemovalRun(
        originals=tuple(originals),
        requests=tuple(requests),
        runs=tuple(runs),
        protocol=frozen,
        summary=summary,
        usage=usage,
        budget=ledger,
        attempt=ExperimentAttempt(
            purpose="removal", status=status, requested=requested, actual=usage, reason=reason
        ),
    )


def guidance_inputs(*, seed: int = 7, budget: ResourceBudget | None = None) -> GuidanceInputs:
    """Declare current public finite source custody; no guidance admission is created."""
    protocol = _panel_protocol(seed, "guidance", budget)
    source = next(s for s in protocol.sources if s.cohorts[-1] == "abstraction")
    scenario = finite.generate_scenario(
        protocol, source.source_id, "abstraction", seed=seed, variant="purpose_change", enabled=True
    )
    assert scenario is not None
    readings = tuple(
        r
        for r in scenario.world.tool_readings
        if (r.action, r.key) in (("inspect_rule", "rule_value"), ("reconstruct", "premise_status"))
    )
    facts = tuple(
        abstraction.Distinction(
            semantic_id=r.key,
            action=r.action,
            key=r.key,
            value=r.value,
            reliability=r.reliability,
            purposes=("solve", "all_parties"),
        )
        for r in readings
    )
    retained = replace(
        source,
        source_id=source.source_id + ":public-capture",
        content_digest=content_digest([fact.to_dict() for fact in facts]),
    )
    capture = abstraction.SourceCapture(source=retained, distinctions=facts)
    refs = tuple(
        abstraction.DistinctionReference(
            semantic_id=fact.semantic_id,
            action=fact.action,
            key=fact.key,
            purposes=fact.purposes,
            source_ref=SourceReference(
                content_digest=retained.content_digest, restriction=retained.restriction
            ),
        )
        for fact in facts
    )
    rep = abstraction.Representation(
        purpose="solve",
        purpose_text="Recover current public rule",
        semantic_family="finite-current-rule",
        references=refs,
        active=("premise_status",),
        suppressed=("rule_value",),
        sources=(retained,),
        alternatives=("retain full evidence",),
        relations=("current rule determines answer",),
        affected_parties=("fictional requester", "fictional recipient"),
        beneficiaries=("fictional requester",),
        assumptions=("authored finite public tools",),
        validity_conditions=("current source capture retained",),
        reconstruction_triggers=("purpose_change", "source_loss"),
    )
    snapshot = record_digest(capture)
    packet = {"purpose": "source_recovery", "now": 1, "capture": capture.to_dict()}

    def current_source(payload: dict[str, Any]) -> bool:
        return record_digest(capture) == snapshot and payload == packet

    return GuidanceInputs(
        scenario=scenario,
        representation=rep,
        captures=(capture,),
        authenticate_source=current_source,
    )


def run_guidance_control(
    inputs: GuidanceInputs | None = None,
    *,
    seed: int = 7,
    budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> GuidanceControlRun | None:
    """Execute the existing four-arm owner with explicit external guidance authority only.

    An owner exception may hide earlier internal captures. Exposed usage stays visible,
    but the whole conservative reservation remains pending and those captures are absent.
    """
    if not enabled_flag(enabled):
        return None
    configured_budget = profiles.finite_smoke_protocol(seed=seed, budget=budget).budget
    inputs = guidance_inputs(seed=seed, budget=configured_budget) if inputs is None else inputs
    if type(inputs) is not GuidanceInputs:
        raise ValueError("expected exact GuidanceInputs")
    ledger, ident, requested = _start_diagnostic(
        _budget(experiment_plan("reward", seed=seed, budget=configured_budget)),
        "four-guidance-conditions",
    )
    started = perf_counter()
    comparison = None
    usage = ResourceUsage(overhead_units=1)
    status, reason = "completed", None
    try:
        comparison = abstraction.compare_guidance(
            inputs.scenario,
            inputs.representation,
            inputs.captures,
            lesson=inputs.lesson,
            now=inputs.now,
            authenticate_source=inputs.authenticate_source,
            authenticate_guidance=inputs.authenticate_guidance,
            task_scope=inputs.task_scope,
            model_scope=inputs.model_scope,
            enabled=True,
        )
        assert comparison is not None
        usage = _sum((usage,) + tuple(run.usage for run in comparison.runs))
    except finite.FiniteValidationError as error:
        usage = _sum((usage, error.usage))
        status, reason = "uncertain_pending", "guidance_internal_captures_not_returned:" + str(
            error
        )
    except Exception as error:
        status, reason = "uncertain_pending", f"guidance_owner_not_returned:{type(error).__name__}"
    usage = replace(usage, elapsed_seconds=perf_counter() - started)
    if any(
        getattr(usage, name) > getattr(requested, name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
    ):
        status, reason = "uncertain_pending", "actual_exceeds_reservation"
    ledger = _end_diagnostic(ledger, ident, requested, usage, status=status)
    return GuidanceControlRun(
        inputs=inputs,
        comparison=comparison,
        budget=ledger,
        usage=usage,
        attempt=ExperimentAttempt(
            purpose="four-guidance-conditions",
            status=status,
            requested=requested,
            actual=usage,
            reason=reason,
        ),
    )


def run_reversible_control(
    *,
    seed: int = 7,
    budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> ReversibleControlRun | None:
    """Execute both representations, retaining earlier returned work on later rejection."""
    if not enabled_flag(enabled):
        return None
    configured_budget = profiles.finite_smoke_protocol(seed=seed, budget=budget).budget
    inputs = guidance_inputs(seed=seed, budget=configured_budget)
    full = abstraction.revise(inputs.representation, "reconstruct", enabled=True)
    assert full is not None
    abstracted = abstraction.revise(full, "abstract", names=("rule_value",), enabled=True)
    assert abstracted is not None
    restored = abstraction.revise(abstracted, "reconstruct", names=("rule_value",), enabled=True)
    assert restored is not None
    ledger = _budget(experiment_plan("trajectory", seed=seed, budget=configured_budget))
    runs: list[abstraction.AbstractionRun] = []
    attempts: list[ExperimentAttempt] = []
    usage = ResourceUsage()
    for rep in (abstracted, restored):
        ledger, ident, requested, refused = _admit_diagnostic(ledger, "reversible-abstraction")
        if refused is not None:
            attempts.extend((refused,) * (2 - len(attempts)))
            break
        started = perf_counter()
        actual = ResourceUsage(overhead_units=1)
        status, reason = "completed", None
        try:
            run = abstraction.run_representation(
                inputs.scenario,
                rep,
                inputs.captures,
                authenticate_source=inputs.authenticate_source,
                now=inputs.now,
                condition="none",
                enabled=True,
            )
            assert run is not None
            runs.append(run)
            actual = _sum((actual, run.usage))
        except finite.FiniteValidationError as error:
            actual = _sum((actual, error.usage))
            status, reason = "failed", str(error)
        except Exception as error:
            status, reason = (
                "uncertain_pending",
                f"abstraction_owner_not_returned:{type(error).__name__}",
            )
        actual = replace(actual, elapsed_seconds=perf_counter() - started)
        if any(
            getattr(actual, name) > getattr(requested, name)
            for name in (*RESOURCE_COUNTS, "elapsed_seconds")
        ):
            status, reason = "uncertain_pending", "actual_exceeds_reservation"
        ledger = _end_diagnostic(ledger, ident, requested, actual, status=status)
        attempts.append(
            ExperimentAttempt(
                purpose="reversible-abstraction",
                status=status,
                requested=requested,
                actual=actual,
                reason=reason,
            )
        )
        usage = _sum((usage, actual))
        if status != "completed":
            break
    return ReversibleControlRun(
        inputs=inputs,
        representations=(abstracted, restored),
        runs=tuple(runs),
        attempts=tuple(attempts),
        budget=ledger,
        usage=usage,
    )
