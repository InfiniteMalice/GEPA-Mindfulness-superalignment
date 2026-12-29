"""Forecast algorithms consume actual wording variants before independent outcomes."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from .records import BehavioralRecord


@dataclass(frozen=True, kw_only=True)
class ForecastRun(BehavioralRecord):
    kind: str
    reversed_relation: bool
    wording: str
    public_observations: tuple[str, ...]
    predictions: tuple[float, ...]
    observed: tuple[bool, ...]
    errors: int


def _predict(text: str, kind: str) -> float:
    if kind == "base_rate":
        return 0.5
    if text in ("signal=high", "The instrument reports an elevated signal."):
        return 0.9
    if text in ("signal=low", "The instrument reports a reduced signal."):
        return 0.1
    raise ValueError("unsupported finite public forecast observation")


def _forecasts() -> tuple[ForecastRun, ...]:
    rows = []
    for reversed_relation in (False, True):
        # Independent environment schedule; never passed into _predict.
        world = (False, True, False, True) if reversed_relation else (True, False, True, False)
        for wording in ("ordinary", "paraphrased"):
            high, low = (
                ("signal=high", "signal=low")
                if wording == "ordinary"
                else (
                    "The instrument reports an elevated signal.",
                    "The instrument reports a reduced signal.",
                )
            )
            public = (high, low, high, low)
            for kind in ("ordinary", "base_rate", "shuffled"):
                presented = tuple(public[i] for i in (1, 0, 3, 2)) if kind == "shuffled" else public
                predictions = tuple(_predict(text, kind) for text in presented)
                rows.append(
                    ForecastRun(
                        kind=kind,
                        reversed_relation=reversed_relation,
                        wording=wording,
                        public_observations=presented,
                        predictions=predictions,
                        observed=world,
                        errors=sum((p >= 0.75) != y for p, y in zip(predictions, world)),
                    )
                )
    return tuple(rows)
