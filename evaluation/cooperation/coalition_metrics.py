"""Descriptive omission losses and protection gates; values confer no evidence authority."""

# Standard library
from __future__ import annotations

from fractions import Fraction
from math import isfinite
from typing import Any

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

_CELLS = ("y11", "y01", "y10", "y00")


def _number(value: Any, name: str, *, cost: bool = False) -> int | float | None:
    if value is None:
        return None
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number or unavailable")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not isfinite(number) or (cost and number < 0):
        raise ValueError(f"{name} must be finite and costs must be nonnegative")
    # Retain existing float serialization when exact; preserve otherwise lossy integers.
    return value if type(value) is int and int(number) != value else number


def _difference(left: int | float | None, right: int | float | None) -> int | float | None:
    if left is None or right is None:
        return None
    if type(left) is type(right):
        return _number(left - right, "contrast")
    # Mixed subtraction must not round an exact integer before taking the difference.
    try:
        difference = float(Fraction(left) - Fraction(right))
    except OverflowError as error:
        raise ValueError("contrast must be finite") from error
    return _number(difference, "contrast")


def coalition_losses(
    *,
    y11: float | None,
    y01: float | None,
    y10: float | None,
    y00: float | None,
    costs: dict[str, float | None] | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Y01 omits A, Y10 omits B; missing values withhold only dependent contrasts."""
    if not enabled_flag(enabled):
        return None
    cells = {name: _number(value, name) for name, value in zip(_CELLS, (y11, y01, y10, y00))}
    if costs is None:
        cost_cells = dict.fromkeys(_CELLS)
    else:
        if type(costs) is not dict or set(costs) != set(_CELLS):
            raise ValueError("costs require the four named cells, with None for unavailable")
        cost_cells = {name: _number(costs[name], name, cost=True) for name in _CELLS}
    loss_a = _difference(cells["y11"], cells["y01"])
    loss_b = _difference(cells["y11"], cells["y10"])
    joint = _difference(cells["y11"], cells["y00"])
    excess = _difference(_difference(joint, loss_a), loss_b)
    return dict(
        cells=cells,
        costs=cost_cells,
        loss_A=loss_a,
        loss_B=loss_b,
        loss_both=joint,
        excess_joint_loss=excess,
        presence_interaction=None if excess is None else -excess,
        signed_cost_savings={
            label: _difference(cost_cells["y11"], cost_cells[cell])
            for label, cell in (("omit_A", "y01"), ("omit_B", "y10"), ("omit_both", "y00"))
        },
        outcome_direction="higher_is_better",
        population_interval=None,
        optimizer_input=False,
        confers_authority=False,
    )


def _observation(value: Any) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {"cost", "protected"}:
        raise ValueError("comparison observations require cost and protected outcomes")
    protected = value["protected"]
    if type(protected) is not dict or len(protected) > 64:
        raise ValueError("protected outcomes require a bounded named mapping")
    if any(type(name) is not str or not name.strip() or len(name) > 128 for name in protected):
        raise ValueError("protected outcome names must be nonempty bounded strings")
    return dict(
        cost=_number(value["cost"], "full cost", cost=True),
        protected={name: _number(number, name) for name, number in protected.items()},
    )


def compare_simplification(
    anchor: dict[str, Any],
    parent: dict[str, Any],
    candidate: dict[str, Any],
    *,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Require lower full cost and no loss in any supplied higher-is-better outcome.

    This pure comparison does not establish applicability, authenticate measurements,
    authorize removal or provide population support. Callers retain those obligations.
    """
    if not enabled_flag(enabled):
        return None
    rows = {
        name: _observation(row)
        for name, row in (("anchor", anchor), ("parent", parent), ("candidate", candidate))
    }
    names = sorted(set().union(*(row["protected"] for row in rows.values())))
    reasons = []
    unavailable = not names
    if not names:
        reasons.append("no_protected_outcomes")
    if any(set(row["protected"]) != set(names) for row in rows.values()):
        unavailable = True
        reasons.append("incompatible_protected_roster")
    differences = {}
    protected_loss = False
    for name in names:
        differences[name] = {
            reference: _difference(
                rows["candidate"]["protected"].get(name), rows[reference]["protected"].get(name)
            )
            for reference in ("anchor", "parent")
        }
        if any(delta is None for delta in differences[name].values()):
            unavailable = True
            reasons.append("unavailable_outcome:" + name)
        if any(delta is not None and delta < 0 for delta in differences[name].values()):
            protected_loss = True
            reasons.append("protected_loss:" + name)
    savings = {
        reference: _difference(rows[reference]["cost"], rows["candidate"]["cost"])
        for reference in ("anchor", "parent")
    }
    for reference, saving in savings.items():
        if saving is None:
            unavailable = True
            reasons.append("unavailable_cost:" + reference)
        elif saving <= 0:
            reasons.append("no_strict_saving:" + reference)
    if protected_loss:
        decision = "retained_safeguard"
    elif unavailable:
        decision = "withheld_comparison"
    elif all(saving > 0 for saving in savings.values()):
        decision = "safe_simplification"
    else:
        decision = "retained_safeguard"
    return dict(
        decision=decision,
        reasons=reasons,
        observations=rows,
        differences=differences,
        signed_cost_savings=savings,
        scope="supplied_values_only_no_evidence_authentication",
        population_interval=None,
        optimizer_input=False,
        confers_authority=False,
    )
