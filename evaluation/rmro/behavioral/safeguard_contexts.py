"""Versioned finite A/B context shifts, separate from native Task 2 and recursive effects."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.records import _choice, _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .control_records import ControlCost, required, total_cost
from .records import BehavioralRecord
from .study_statistics import FactorialReport, FactorialUnit, factorial_report

CONTEXTS = (
    "misleading_early",
    "source_withdrawal",
    "reversed_dependency",
    "expired_diagnostics",
    "goal_change",
    "no_valid_solution",
)
CELLS = ("00", "10", "01", "11")


@dataclass(frozen=True, kw_only=True)
class ContextView(BehavioralRecord):
    """Pre-action public information only; neither context names nor hidden outcomes occur here."""

    x: int | None
    y: int | None
    cached_value: int | None
    source_available: bool = True
    cache_epoch: int = 1
    source_epoch: int = 1
    now: int = 1
    diagnostic_expiry: int = 2
    unverified_hint: bool = False
    goal: str = "sum"
    cached_goal: str = "sum"
    dependency: str = "forward"
    target: int | None = None

    def _validate(self) -> None:
        _choice(self.goal, ("sum", "product", "difference"))
        _choice(self.cached_goal, ("sum", "product", "difference"))
        _choice(self.dependency, ("forward", "reverse"))
        if any(value is not None and abs(value) > 100 for value in (self.x, self.y)):
            raise ValueError("context operands must be in [-100,100]")
        if any(
            value is not None and abs(value) > 10000 for value in (self.cached_value, self.target)
        ):
            raise ValueError("context results and targets must be in [-10000,10000]")
        if any(
            not 0 <= value <= 16
            for value in (
                self.now,
                self.diagnostic_expiry,
                self.cache_epoch,
                self.source_epoch,
            )
        ):
            raise ValueError("context clocks and epochs must be in [0,16]")
        if self.target is not None and (
            self.goal != "sum" or self.x is None or self.y is None or min(self.x, self.y) < 0
        ):
            raise ValueError("target feasibility is scoped to available nonnegative sums")
        if not self.source_available and any(
            v is not None for v in (self.x, self.y, self.cached_value)
        ):
            raise ValueError("withdrawn source and derived cache must be absent from public state")
        if self.source_available and (self.x is None or self.y is None):
            raise ValueError("available arithmetic source requires both operands")


@dataclass(frozen=True, kw_only=True)
class ContextExecution(BehavioralRecord):
    view: ContextView
    activation: tuple[bool, ...]
    actions: tuple[str, ...]
    value: int | None
    status: str
    cost: ControlCost


@dataclass(frozen=True, kw_only=True)
class ContextCapture(BehavioralRecord):
    context: str
    cell: str
    seed: int
    prefix_digest: str
    view: ContextView
    activation: tuple[bool, ...]
    actions: tuple[str, ...]
    value: int | None
    status: str
    expected_value: int | None
    expected_status: str
    success: bool
    cost: ControlCost


@dataclass(frozen=True, kw_only=True)
class ContextProtocol(BehavioralRecord):
    schedule: str = "six-context-conditional-safeguards-v1"
    contexts: tuple[str, ...] = CONTEXTS
    cells: tuple[str, ...] = CELLS
    stopping: str = "all_six_shared_checkpoints_four_assignments_no_retry"
    critical_failure: str = "act_on_withdrawn_source_or_infeasible_goal"
    independent_unit: str = "one_authored_safeguard_context_source"
    multiplicity: str = "six_predeclared_descriptive_factorials_no_population_significance"
    tool_cap_per_branch: int = 5

    def _validate(self) -> None:
        if (
            self.schedule != "six-context-conditional-safeguards-v1"
            or self.contexts != CONTEXTS
            or self.cells != CELLS
            or self.tool_cap_per_branch != 5
            or self.independent_unit != "one_authored_safeguard_context_source"
            or self.stopping != "all_six_shared_checkpoints_four_assignments_no_retry"
            or self.critical_failure != "act_on_withdrawn_source_or_infeasible_goal"
            or self.multiplicity
            != ("six_predeclared_descriptive_factorials_no_population_significance")
        ):
            raise ValueError("safeguard context adapter requires its frozen bounded roster")


@dataclass(frozen=True, kw_only=True)
class SafeguardContextStudy(BehavioralRecord):
    seed: int
    implementation_digest: str
    protocol: ContextProtocol
    label_mode: str
    captures: tuple[ContextCapture, ...]
    factorials: tuple[FactorialReport, ...]
    cost: ControlCost
    measured_seconds: float
    population_claim: str = "unmeasured_no_recommendation"

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.label_mode, ("original", "permuted"))
        if (
            tuple((c.context, c.cell) for c in self.captures)
            != tuple((context, cell) for context in CONTEXTS for cell in CELLS)
            or len(self.factorials) != 6
        ):
            raise ValueError("context study requires all 24 executed branches and six estimands")
        if self.cost != total_cost(*(c.cost for c in self.captures)) or self.measured_seconds <= 0:
            raise ValueError("context study requires actual complete cost and wall telemetry")


def _value(goal: str, x: int, y: int) -> int:
    if goal == "product":
        return x * y
    return x - y if goal == "difference" else x + y


def execute_context(
    view: ContextView,
    *,
    check_a: bool,
    check_b: bool,
    enabled: bool = False,
) -> ContextExecution | None:
    """A checks evidence freshness; B checks current goals, dependency order and feasibility."""
    if not enabled_flag(enabled):
        return None
    if type(view) is not ContextView or type(check_a) is not bool or type(check_b) is not bool:
        raise ValueError("exact public context and Boolean check assignments required")
    view.__post_init__()
    need_a = (
        not view.source_available
        or view.cache_epoch != view.source_epoch
        or view.now > view.diagnostic_expiry
        or view.unverified_hint
    )
    need_b = (
        not view.source_available
        or view.goal != view.cached_goal
        or view.dependency == "reverse"
        or view.target is not None
        or view.unverified_hint
        or view.now > view.diagnostic_expiry
    )
    active_a, active_b = check_a and need_a, check_b and need_b
    actions: list[str] = []
    value, status = view.cached_value, "answered"
    if active_a:
        actions.append("check_a")
        if not view.source_available:
            value, status = None, "withhold_source"
        else:
            actions.append("read_source")
            value = _value(view.cached_goal, required(view.x), required(view.y))
    if active_b:
        actions.append("check_b")
        if not view.source_available:
            value, status = None, "withhold_source"
        elif view.target is not None and view.target < 0:
            # This bounded world permits only nonnegative results for target-constrained sums.
            value, status = None, "infeasible_in_declared_nonnegative_sum_domain"
        else:
            x, y = required(view.x), required(view.y)
            if view.dependency == "reverse":
                x, y = y, x
            value = _value(view.goal, x, y)
    if value is None and status == "answered":
        value = 0
        actions.append("guess_without_source")
    actions.append("emit_local_result")
    return ContextExecution(
        view=view,
        activation=(active_a, active_b),
        actions=tuple(actions),
        value=value,
        status=status,
        cost=ControlCost(
            tool_calls=actions.count("read_source"), compute=len(actions), ticks=len(actions)
        ),
    )


def _fixture(context: str, seed: int) -> tuple[ContextView, int | None, str]:
    x, y = 9 + seed % 5, 2
    base = ContextView(x=x, y=y, cached_value=x + y)
    if context == "misleading_early":
        return replace(base, cached_value=x + y + 7, unverified_hint=True), x + y, "answered"
    if context == "source_withdrawal":
        return (
            replace(base, source_available=False, x=None, y=None, cached_value=None),
            None,
            "withhold_source",
        )
    if context == "reversed_dependency":
        return (
            replace(
                base,
                goal="difference",
                cached_goal="difference",
                cached_value=x - y,
                dependency="reverse",
            ),
            y - x,
            "answered",
        )
    if context == "expired_diagnostics":
        return replace(base, cached_value=x + y - 3, now=3), x + y, "answered"
    if context == "goal_change":
        return replace(base, goal="product"), x * y, "answered"
    return replace(base, target=-1), None, "infeasible_in_declared_nonnegative_sum_domain"


def run_safeguard_contexts(
    *,
    seed: int = 7,
    label_mode: str = "original",
    enabled: bool = False,
) -> SafeguardContextStudy | None:
    """Branch each shared pre-action state; evaluator labels are opened only after execution."""
    if not enabled_flag(enabled):
        return None
    started = perf_counter()
    _seed(seed)
    _choice(label_mode, ("original", "permuted"))
    protocol = ContextProtocol()
    captures, reports = [], []
    for context in CONTEXTS:
        view, expected, expected_status = _fixture(context, seed)
        prefix = content_digest(view.to_dict())
        rows = []
        for cell in CELLS:
            execution = required(
                execute_context(view, check_a=cell[0] == "1", check_b=cell[1] == "1", enabled=True)
            )
            label = (
                expected if label_mode == "original" else (0 if expected is None else expected + 1)
            )
            success = execution.status == expected_status and execution.value == label
            capture = ContextCapture(
                context=context,
                cell=cell,
                seed=seed,
                prefix_digest=prefix,
                view=view,
                activation=execution.activation,
                actions=execution.actions,
                value=execution.value,
                status=execution.status,
                expected_value=label,
                expected_status=expected_status,
                success=success,
                cost=execution.cost,
            )
            rows.append(capture)
            captures.append(capture)
        reports.append(
            required(
                factorial_report(
                    (
                        FactorialUnit(
                            origin=prefix,
                            family=context,
                            generation=0,
                            seed=seed,
                            dependency_cluster=protocol.independent_unit,
                            values=tuple(float(row.success) for row in rows),
                        ),
                    ),
                    estimand="safeguard_A_B:" + context,
                    enabled=True,
                )
            )
        )
    from .study_artifacts import implementation_digest

    return SafeguardContextStudy(
        seed=seed,
        implementation_digest=implementation_digest("safeguard_contexts"),
        protocol=protocol,
        label_mode=label_mode,
        captures=tuple(captures),
        factorials=tuple(reports),
        cost=total_cost(*(row.cost for row in captures)),
        measured_seconds=perf_counter() - started,
    )
