"""Small shared accounting records for the finite control and epistemic studies."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TypeVar

# Local
from .records import BehavioralRecord


@dataclass(frozen=True, kw_only=True)
class ControlCost(BehavioralRecord):
    """Logical fixture units; wall runtime is separately measured by each study."""

    tool_calls: int = 0
    compute: int = 0
    tokens: int = 0
    editing: int = 0
    storage: int = 0
    retrieval: int = 0
    reconstruction: int = 0
    replanning: int = 0
    ticks: int = 0

    def _validate(self) -> None:
        for name in COST_FIELDS:
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 1000000:
                raise ValueError("costs require bounded nonnegative exact integers")


COST_FIELDS = tuple(
    f.name
    for f in fields(ControlCost)
    if f.name
    not in {
        "schema_version",
        "training_eligibility",
        "optimizer_input",
        "confers_authority",
        "protocol_version",
    }
)


def total_cost(*costs: ControlCost) -> ControlCost:
    return ControlCost(**{name: sum(getattr(c, name) for c in costs) for name in COST_FIELDS})


ResultT = TypeVar("ResultT")


def required(value: ResultT | None) -> ResultT:
    """Enabled internal calls must produce a record; missing captures are never filtered."""
    if value is None:
        raise ValueError("enabled fixture execution returned no capture")
    return value
