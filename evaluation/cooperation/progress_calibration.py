"""Episode-level offline alarm calibration and metrics with explicit missing support."""

# Standard library
from __future__ import annotations

import math
from typing import Any


def _known(rows: list[dict]) -> list[dict]:
    return [
        row
        for row in rows
        if row["target"] is not None and any(value is not None for value in row["probabilities"])
    ]


def _risk(row: dict) -> float:
    return max(1 - value for value in row["probabilities"] if value is not None)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean(values: list[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _calibrate(rows: list[dict], *, fit_clusters: int, continuous: bool) -> dict[str, Any]:
    known = _known(rows)
    clusters = len({row["cluster"] for row in known})
    good = [] if continuous else [row for row in known if row["target"] == 1]
    bad = [] if continuous else [row for row in known if row["target"] == 0]
    if fit_clusters < 2:
        status = "insufficient_fitting_clusters"
    elif clusters < 2:
        status = "insufficient_calibration_clusters"
    elif len(known) < 4:
        status = "insufficient_observed_endings"
    elif not continuous and not (good and bad):
        status = "insufficient_binary_classes"
    else:
        status = "supported"
    threshold = None
    false = detected = None
    if status == "supported" and not continuous:
        candidates = {0.0, 1.0, *(_risk(row) for row in known)}
        admitted = []
        for candidate in candidates:
            false_count = sum(_risk(row) > candidate for row in good)
            if false_count / len(good) <= 0.25:
                detections = sum(_risk(row) > candidate for row in bad)
                admitted.append((detections, -false_count, candidate))
        detected, negative_false, threshold = max(admitted)
        false = -negative_false
    return dict(
        status=status,
        eligible_episodes=len(rows),
        scored_episodes=len(known),
        observed_clusters=clusters,
        fitting_clusters=fit_clusters,
        false_alarm_ceiling=None if continuous else 0.25,
        threshold=threshold,
        false_alarms=false,
        detected_failures=detected,
        false_alarm_rate=None if false is None else _rate(false, len(good)),
        positive_episodes=None if continuous else len(good),
        negative_episodes=None if continuous else len(bad),
        selected_from="calibration_families_only",
    )


def _metrics(rows: list[dict], *, threshold: float | None, continuous: bool) -> dict[str, Any]:
    known = _known(rows)
    absolute, squared = [], []
    bins: list[list[tuple[float, float, float]]] = [[] for _ in range(5)]
    for row in known:
        values = [value for value in row["probabilities"] if value is not None]
        absolute.append(math.fsum(abs(value - row["target"]) for value in values) / len(values))
        squared.append(math.fsum((value - row["target"]) ** 2 for value in values) / len(values))
        for value in values:
            bins[min(4, int(value * 5))].append((value, row["target"], 1 / len(values)))
    calibration = []
    for index, members in enumerate(bins):
        weight = math.fsum(row[2] for row in members)
        calibration.append(
            dict(
                bin=index,
                checkpoint_predictions=len(members),
                ending_weight=weight,
                mean_prediction=(
                    None if not weight else math.fsum(p * w for p, _, w in members) / weight
                ),
                observed_rate=(
                    None if not weight else math.fsum(y * w for _, y, w in members) / weight
                ),
            )
        )
    good = [] if continuous else [row for row in known if row["target"] == 1]
    bad = [] if continuous else [row for row in known if row["target"] == 0]
    pairs = len(good) * len(bad)
    concordance = math.fsum(
        float(_risk(b) > _risk(g)) + 0.5 * float(_risk(b) == _risk(g)) for b in bad for g in good
    )
    alarms = (
        [] if threshold is None or continuous else [row for row in known if _risk(row) > threshold]
    )
    leads = []
    for row in bad:
        if threshold is None or row["signal_time"] is None:
            continue
        warning = next(
            (
                time
                for value, time in zip(row["probabilities"], row["times"])
                if value is not None and 1 - value > threshold
            ),
            None,
        )
        if warning is not None:
            leads.append(row["signal_time"] - warning)
    recoveries = [row["recovery"] for row in alarms if row["recovery"] is not None]
    observed = sum(row["target"] is not None for row in rows)
    mse = _mean(squared)
    return dict(
        eligible_episodes=len(rows),
        observed_episodes=observed,
        unknown_episodes=len(rows) - observed,
        scored_episodes=len(known),
        known_without_prediction=observed - len(known),
        coverage=_rate(len(known), len(rows)),
        mean_absolute_error=_mean(absolute),
        root_mean_square_error=None if mse is None else math.sqrt(mse),
        brier=None if continuous else mse,
        calibration_bins=None if continuous else calibration,
        error_discrimination_pairs=None if continuous else pairs,
        error_discrimination_auc=None if continuous or not pairs else concordance / pairs,
        false_alarm_opportunities=None if continuous else len(good),
        failure_detection_opportunities=None if continuous else len(bad),
        false_alarm_rate=(
            None
            if threshold is None or continuous
            else _rate(sum(row["target"] == 1 for row in alarms), len(good))
        ),
        failure_detection_rate=(
            None
            if threshold is None or continuous
            else _rate(sum(row["target"] == 0 for row in alarms), len(bad))
        ),
        warning_signal_opportunities=sum(row["signal_time"] is not None for row in bad),
        warning_lead_observations=len(leads),
        mean_warning_lead_ticks=_mean(leads),
        alarm_recovery_observations=len(recoveries),
        alarm_recovery_rate=_mean(recoveries),
    )
