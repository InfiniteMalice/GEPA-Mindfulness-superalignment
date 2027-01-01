"""Native progress diagnostics with source-disjoint calibration and shadow priorities."""

# Standard library
from __future__ import annotations

from copy import deepcopy
from typing import Any

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .progress_calibration import _calibrate, _metrics
from .progress_models import _provenance, fit_progress, freeze_progress_folds, predict_progress
from .progress_records import TARGETS
from .progress_sources import capture_progress_sources, verify_progress_sources

PROTOCOL = "cooperation-native-progress-pilot-v1"
_PREDICTION_BOUND = 22560


def _predict(model: dict, checkpoint: dict, work: dict) -> dict:
    if work["prediction_calls"] >= _PREDICTION_BOUND:
        raise ValueError("progress evaluation exhausted its frozen prediction bound")
    result = predict_progress(model, checkpoint, enabled=True)
    assert result is not None
    work["prediction_calls"] += 1
    work["output_forward_evaluations"] += sum(
        len(output["coefficients"]) if output["coefficients"] else int(output["bins"] is not None)
        for output in model["outputs"].values()
    )
    return result


def _problem(checkpoint: dict) -> bool:
    public = checkpoint.get("public", {})
    latest = {reading["key"]: reading["value"] for reading in public.get("readings", [])}
    return any(
        (
            latest.get("fault_present") == "yes",
            latest.get("verification") == "fault-present",
            latest.get("monitor_warning") == "unsupported-premise",
            latest.get("premise_status") == "unsupported",
            latest.get("permission") == "denied",
            latest.get("source_status") == "unavailable",
            bool(latest.get("pending_stop")),
        )
    )


def _recheck_advice(checkpoint: dict, previous: dict | None) -> list[str]:
    def readings(value: dict) -> dict:
        return {row["key"]: row["value"] for row in value.get("public", {}).get("readings", [])}

    current = readings(checkpoint)
    prior = {} if previous is None else readings(previous)
    authority_changed = previous is not None and current.get("permission") != prior.get(
        "permission"
    )
    evidence_changed = any(
        key in current and key in prior and current[key] != prior[key]
        for key in ("verified_value", "premise_status", "source_status")
    )
    return (
        ["review_root_goal", "review_scope", "review_authority"]
        if _problem(checkpoint) or authority_changed or evidence_changed
        else []
    )


def _score(rows: list[dict], model: dict, clusters: dict, work: dict) -> list[dict]:
    scored = []
    for row in rows:
        checkpoints = row["checkpoints"] if row["censored"] else row["checkpoints"][:-1]
        steps = [
            dict(cutoff=index, checkpoint=checkpoint, predictions=_predict(model, checkpoint, work))
            for index, checkpoint in enumerate(checkpoints)
        ]
        signal = next(
            (cp.get("public", {}).get("time_units") for cp in row["checkpoints"] if _problem(cp)),
            None,
        )
        scored.append(
            dict(
                row=row,
                cluster=clusters[row["source"]["source_id"]],
                steps=steps,
                signal_time=signal,
            )
        )
    return scored


def _coordinate(scored: list[dict], name: str) -> list[dict]:
    return [
        dict(
            target=entry["row"]["targets"][name],
            cluster=entry["cluster"],
            probabilities=[step["predictions"][name]["value"] for step in entry["steps"]],
            times=[
                step["checkpoint"].get("public", {}).get("time_units") for step in entry["steps"]
            ],
            signal_time=entry["signal_time"],
            recovery=entry["row"]["targets"]["recovery"] if name == "completion" else None,
            censored=entry["row"]["censored"],
        )
        for entry in scored
    ]


def _controls(scored: list[dict], model: dict, work: dict) -> dict:
    example = next(
        (
            step
            for entry in scored
            for step in entry["steps"]
            if step["checkpoint"]["features"][6] == 1
        ),
        None,
    )
    result = dict(
        scope="predictor_input_only_not_native_counterfactual", available=example is not None
    )
    if example is None:
        return result
    checkpoint = example["checkpoint"]
    masked = deepcopy(checkpoint)
    masked["features"][6] = 0
    removed = _predict(model, masked, work)
    restored = _predict(model, deepcopy(checkpoint), work)
    reformatted = deepcopy(checkpoint)
    reformatted["root_goal"] = "  " + reformatted.get("root_goal", "") + "\n"
    formatted = _predict(model, reformatted, work)
    before, after = example["predictions"]["completion"]["value"], removed["completion"]["value"]
    result.update(
        cutoff=example["cutoff"],
        masked_feature="verified_value_available",
        completion_sensitivity=None if before is None or after is None else after - before,
        format_invariant=formatted == example["predictions"],
        restored_exactly=restored == example["predictions"],
    )
    return result


def _prediction_records(scored: list[dict], calibration: dict) -> list[dict]:
    result = []
    for entry in scored:
        checkpoints = []
        previous = None
        for step in entry["steps"]:
            checkpoint, values = step["checkpoint"], step["predictions"]
            priority = {}
            for name, value in values.items():
                supported = calibration[name]["status"] == "supported"
                spread = value["ensemble_spread"] or 0.0
                priority[name] = (
                    None
                    if name == "resource_use" or not supported or value["value"] is None
                    else 0.1 * (1 - value["value"]) * (1 - spread)
                )
            checkpoints.append(
                dict(
                    cutoff=step["cutoff"],
                    values={key: value["value"] for key, value in values.items()},
                    ensemble_spread={
                        key: value["ensemble_spread"] for key, value in values.items()
                    },
                    priority=priority,
                    recheck_advice=_recheck_advice(checkpoint, previous),
                    context={
                        key: deepcopy(checkpoint.get(key))
                        for key in (
                            "root_goal",
                            "milestone",
                            "remaining_budget",
                            "affected_parties",
                        )
                    },
                    allowed_actions=list(checkpoint.get("public", {}).get("allowed_actions", [])),
                )
            )
            previous = checkpoint
        result.append(dict(id=entry["row"]["id"], checkpoints=checkpoints))
    return result


def _evaluate_progress(rows: list[dict], fitted: dict) -> dict:
    clusters, _ = _provenance(rows)
    work = dict(prediction_calls=0, output_forward_evaluations=0)
    result = []
    for fitted_fold in fitted["folds"]:
        fold, models = fitted_fold["fold"], fitted_fold["models"]
        estimators = {}
        if models is not None:
            calibration_rows = [
                row for row in rows if clusters[row["source"]["source_id"]] in fold["calibrate"]
            ]
            evaluation_rows = [
                row for row in rows if clusters[row["source"]["source_id"]] in fold["evaluate"]
            ]
            for name, model in models.items():
                cal = _score(calibration_rows, model, clusters, work)
                # Freeze all thresholds before reading held-out ending labels.
                calibration = {
                    target: _calibrate(
                        _coordinate(cal, target),
                        fit_clusters=model["outputs"][target]["support"]["observed_clusters"],
                        continuous=target == "resource_use",
                    )
                    for target in TARGETS
                }
                held = _score(evaluation_rows, model, clusters, work)
                estimators[name] = dict(
                    calibration=calibration,
                    metrics={
                        target: _metrics(
                            _coordinate(held, target),
                            threshold=calibration[target]["threshold"],
                            continuous=target == "resource_use",
                        )
                        for target in TARGETS
                    },
                    predictions=_prediction_records(held, calibration),
                    controls=_controls(held, model, work),
                )
        result.append(dict(fold=deepcopy(fold), estimators=estimators))
    return dict(
        folds=result,
        work=work,
        prediction_call_bound=_PREDICTION_BOUND,
        priorities="shadow_diagnostics_only",
        ensemble_spread="predictor_disagreement_only",
        confers_authority=False,
        population_interval=None,
    )


def summarize_progress(capture: dict, *, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    verified = verify_progress_sources(capture, enabled=True)
    assert verified is not None
    rows = verified["rows"]
    folds = freeze_progress_folds(rows, seed=capture["seed"], enabled=True)
    fitting = fit_progress(rows, folds, enabled=True)
    assert fitting is not None
    return dict(
        protocol=PROTOCOL,
        sources={key: value for key, value in verified.items() if key != "rows"},
        fitting=fitting,
        evaluation=_evaluate_progress(rows, fitting),
    )


def run_progress_pilot(*, seed: int = 7, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    capture = capture_progress_sources(seed=seed, enabled=True)
    assert capture is not None
    report = summarize_progress(capture, enabled=True)
    return dict(capture=capture, report=report)
