"""Post-clip offset diagnostics; sequence samples are not independent world families."""

# Standard library
from __future__ import annotations

import math
from statistics import fmean, pvariance

HORIZONS = (1, 4, 8, 16)


def _tables(banks: list) -> None:
    if type(banks) is not list or not 1 <= len(banks) <= 32:
        raise ValueError("offset diagnostics require one to 32 bounded banks")
    for table in banks:
        if type(table) is not list or len(table) != 16:
            raise ValueError("offset banks require 16 planned rows")
        for row in table:
            if type(row) is not list or len(row) != 6:
                raise ValueError("offset rows require six fixed source slots")
            if any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1 for x in row):
                raise ValueError("offset diagnostics require finite non-Boolean unit values")


def _accumulated(banks: list) -> dict[str, float | None]:
    return {
        str(horizon): (
            fmean(
                pvariance([sum(row[slot] for row in table[:horizon]) for table in banks])
                for slot in range(6)
            )
            if len(banks) > 1
            else None
        )
        for horizon in HORIZONS
    }


def bank_diagnostics(banks: list) -> dict:
    """Measure actual bounded arrays; lag correlation removes each sequence's own mean."""
    _tables(banks)
    values = [x for table in banks for row in table for x in row]
    pairs = []
    for table in banks:
        for slot in range(6):
            series = [row[slot] for row in table]
            left_mean, right_mean = fmean(series[:-1]), fmean(series[1:])
            pairs.extend(
                (left - left_mean, right - right_mean)
                for left, right in zip(series[:-1], series[1:], strict=True)
            )
    numerator = sum(a * b for a, b in pairs)
    denominator = math.sqrt(sum(a * a for a, _ in pairs) * sum(b * b for _, b in pairs))
    return dict(
        sequence_count=len(banks),
        values=len(values),
        post_clip_mean=fmean(values),
        post_clip_variance=pvariance(values),
        post_clip_rms=math.sqrt(fmean(x * x for x in values)),
        accumulated_variance=_accumulated(banks),
        lag_one_correlation=max(-1.0, min(1.0, numerator / denominator)) if denominator else None,
        lag_one_pairs=len(pairs),
        dependence_scope="pooled_within_sequence_and_source_slot_centered_pairs",
    )
