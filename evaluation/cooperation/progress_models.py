"""Small deterministic progress estimators; fitting records supply no evidence authority."""

# Standard library
from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.records import Source, _seed, _validate_sources
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .progress_records import FEATURE_NAMES, TARGETS

VERSION = "cooperation-progress-models-v1"
ESTIMATORS = ("continuation", "terminal", "adjacent", "ensemble")
ITERATIONS = 64
_SUPPORT = {
    "eligible_episodes",
    "observed_episodes",
    "censored_episodes",
    "observed_clusters",
    "positive_episodes",
    "negative_episodes",
}


def _provenance(rows: list[dict]) -> tuple[dict[str, str], str]:
    if type(rows) is not list or not 1 <= len(rows) <= 45:
        raise ValueError("progress fitting requires 1..45 bounded evaluator rows")
    sources: dict[str, Source] = {}
    identifiers = set()
    for row in rows:
        if type(row) is not dict or type(row.get("id")) is not str:
            raise ValueError("progress row requires a source and episode identity")
        if not 1 <= len(row["id"]) <= 128 or row["id"] in identifiers:
            raise ValueError("progress episode identities must be unique and bounded")
        identifiers.add(row["id"])
        source = Source.from_dict(row.get("source"))
        if source.split != "development" or source.restriction != "DEVELOPMENT":
            raise ValueError("progress fitting consumes only development sources")
        if row.get("family") != source.cohorts[-1]:
            raise ValueError("progress family differs from its source declaration")
        if sources.setdefault(source.source_id, source) != source:
            raise ValueError("progress source identity has conflicting declarations")
    if len(sources) > 5:
        raise ValueError("progress fitting exceeds five declared source families")
    ordered = tuple(sources[key] for key in sorted(sources))
    return _validate_sources(ordered, VERSION), content_digest([s.to_dict() for s in ordered])


def _source_cluster(row: dict, rows: list[dict]) -> str:
    return _provenance(rows)[0][row["source"]["source_id"]]


def freeze_progress_folds(
    rows: list[dict], *, seed: int = 7, enabled: bool = False
) -> list[dict] | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    clusters, digest = _provenance(rows)
    ordered = sorted(set(clusters.values()), key=lambda key: content_digest([seed, key]))
    result = []
    for held in ordered:
        others = [key for key in ordered if key != held]
        ready = len(others) == 4
        result.append(
            dict(
                id=content_digest([VERSION, seed, digest, held]),
                seed=seed,
                source_digest=digest,
                status="ready" if ready else "insufficient_disjoint_clusters",
                fit=others[:2] if ready else [],
                calibrate=others[2:] if ready else [],
                evaluate=[held],
            )
        )
    return result


def _number(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def _features(checkpoint: dict) -> list[float]:
    if type(checkpoint) is not dict or checkpoint.get("feature_schema") != (
        "native-public-progress-features-v1"
    ):
        raise ValueError("progress prediction requires the frozen public feature schema")
    values = checkpoint.get("features")
    if (
        type(values) is not list
        or len(values) != len(FEATURE_NAMES)
        or not all(_number(value) for value in values)
    ):
        raise ValueError("progress features must be bounded finite public numbers")
    return [1.0, *(2 * value - 1 for value in values)]


def _prepare(rows: list[dict], clusters: dict, work: dict) -> list[dict]:
    prepared = []
    for row in rows:
        targets = row.get("targets")
        checkpoints, censored = row.get("checkpoints"), row.get("censored")
        if type(censored) is not bool or type(targets) is not dict or set(targets) != set(TARGETS):
            raise ValueError("progress training requires exact targets and censoring status")
        for name, value in targets.items():
            if value is not None and (
                censored or not _number(value) or (name != "resource_use" and value not in (0, 1))
            ):
                raise ValueError("unknown or censored endings cannot supply training targets")
        if type(checkpoints) is not list or not 1 <= len(checkpoints) <= 25:
            raise ValueError("progress episode exceeds its checkpoint bound")
        features = [_features(checkpoint) for checkpoint in checkpoints]
        work["fit_feature_projections"] += len(features)
        prepared.append(
            dict(
                id=row["id"],
                cluster=clusters[row["source"]["source_id"]],
                targets=dict(targets),
                features=features,
                censored=censored,
            )
        )
    return prepared


def _sigmoid(coefficients: list[float], features: list[float]) -> float:
    value = math.fsum(a * b for a, b in zip(coefficients, features))
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, value))))


def _optimize(samples: list[tuple], regularization: float, work: dict) -> list[float]:
    coefficients = [0.0] * (len(FEATURE_NAMES) + 1)
    for _ in range(ITERATIONS):
        errors = [(_sigmoid(coefficients, x) - y) * weight for x, y, weight in samples]
        gradient = [
            math.fsum(error * sample[0][i] for error, sample in zip(errors, samples))
            for i in range(len(coefficients))
        ]
        coefficients = [
            value - 0.1 * (gradient[i] + (regularization * value if i else 0))
            for i, value in enumerate(coefficients)
        ]
    work["fitted_models"] += 1
    work["gradient_updates"] += ITERATIONS
    work["gradient_feature_evaluations"] += ITERATIONS * len(samples)
    work["training_examples"] += len(samples)
    return coefficients


def _bin(features: list[float]) -> int:
    return min(3, int((features[1] + 1) * 2))


def _fit_output(name: str, prepared: list[dict], work: dict) -> tuple[dict, list[dict]]:
    observed = [row for row in prepared if row["targets"][name] is not None]
    counts = Counter(row["cluster"] for row in observed)
    support = dict(
        eligible_episodes=len(prepared),
        observed_episodes=len(observed),
        censored_episodes=sum(row["censored"] for row in prepared),
        observed_clusters=len(counts),
        positive_episodes=(
            None if name == "resource_use" else sum(row["targets"][name] == 1 for row in observed)
        ),
        negative_episodes=(
            None if name == "resource_use" else sum(row["targets"][name] == 0 for row in observed)
        ),
    )
    outputs = {key: dict(support=dict(support), coefficients=None, bins=None) for key in ESTIMATORS}
    if not observed:
        return outputs, []
    samples = []
    for row in observed:
        weight = 1 / (len(counts) * counts[row["cluster"]] * len(row["features"]))
        samples.extend((x, row["targets"][name], weight) for x in row["features"])
    bins = []
    for index in range(4):
        members = [row for row in observed if any(_bin(x) == index for x in row["features"])]
        families = Counter(row["cluster"] for row in members)
        bins.append(
            None
            if not members
            else math.fsum(
                row["targets"][name] / (len(families) * families[row["cluster"]]) for row in members
            )
        )
    outputs["continuation"]["bins"] = bins
    terminal = _optimize(samples, 1.0, work)
    outputs["terminal"]["coefficients"] = [terminal]
    adjacent, retained = [], []
    for row in observed:
        target, features = row["targets"][name], row["features"]
        # Compute these once from the already frozen terminal fit; never update them in SGD.
        values = [0.5 * target + 0.5 * _sigmoid(terminal, x) for x in features[1:]] + [target]
        work["adjacent_target_predictions"] += len(features) - 1
        weight = 1 / (len(counts) * counts[row["cluster"]] * len(features))
        adjacent.extend((x, value, weight) for x, value in zip(features, values))
        retained.append(dict(id=row["id"], values=values))
    outputs["adjacent"]["coefficients"] = [_optimize(adjacent, 1.0, work)]
    outputs["ensemble"]["coefficients"] = [_optimize(samples, value, work) for value in (0.5, 1, 2)]
    return outputs, retained


def fit_progress(rows: list[dict], folds: list[dict], *, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    clusters, _ = _provenance(rows)
    if type(folds) is not list or not 1 <= len(folds) <= 5:
        raise ValueError("progress fitting requires 1..5 frozen family folds")
    identities = set()
    for fold in folds:
        if type(fold) is not dict or type(fold.get("seed")) is not int:
            raise ValueError("invalid frozen progress fold")
        expected = freeze_progress_folds(rows, seed=fold["seed"], enabled=True)
        if fold not in expected or fold["id"] in identities:
            raise ValueError("progress family fold changed, overlapped or duplicated")
        identities.add(fold["id"])
    work = dict.fromkeys(
        (
            "fitted_models",
            "gradient_updates",
            "gradient_feature_evaluations",
            "training_examples",
            "fit_feature_projections",
            "adjacent_target_predictions",
        ),
        0,
    )
    results = []
    for fold in folds:
        if fold["status"] != "ready":
            results.append(dict(fold=deepcopy(fold), models=None, adjacent_targets={}))
            continue
        training = [row for row in rows if clusters[row["source"]["source_id"]] in fold["fit"]]
        prepared = _prepare(training, clusters, work)
        models = {
            key: dict(version=VERSION, estimator=key, feature_names=list(FEATURE_NAMES), outputs={})
            for key in ESTIMATORS
        }
        adjacent = {}
        for name in TARGETS:
            output, adjacent[name] = _fit_output(name, prepared, work)
            for key in ESTIMATORS:
                models[key]["outputs"][name] = output[key]
        results.append(dict(fold=deepcopy(fold), models=models, adjacent_targets=adjacent))
    return dict(
        version=VERSION,
        folds=results,
        work=work,
        policy_training_updates=0,
        confers_authority=False,
    )


def _validate_model(model: dict) -> None:
    fields = {"version", "estimator", "feature_names", "outputs"}
    if (
        type(model) is not dict
        or set(model) != fields
        or model["version"] != VERSION
        or model["estimator"] not in ESTIMATORS
        or model["feature_names"] != list(FEATURE_NAMES)
        or type(model["outputs"]) is not dict
        or set(model["outputs"]) != set(TARGETS)
    ):
        raise ValueError("invalid closed progress model")
    for name, output in model["outputs"].items():
        if type(output) is not dict or set(output) != {"support", "coefficients", "bins"}:
            raise ValueError("invalid progress output")
        support = output["support"]
        if type(support) is not dict or set(support) != _SUPPORT:
            raise ValueError("invalid progress support")
        for key, value in support.items():
            if name == "resource_use" and key in ("positive_episodes", "negative_episodes"):
                if value is not None:
                    raise ValueError("resource mean has no binary class counts")
            elif type(value) is not int or not 0 <= value <= 45:
                raise ValueError("progress support exceeds its frozen episode bound")
        coefficients, bins = output["coefficients"], output["bins"]
        if not support["observed_episodes"]:
            if coefficients is not None or bins is not None:
                raise ValueError("unavailable progress output cannot carry fitted predictions")
        elif model["estimator"] == "continuation":
            if (
                coefficients is not None
                or type(bins) is not list
                or len(bins) != 4
                or any(value is not None and not _number(value) for value in bins)
            ):
                raise ValueError("invalid bounded continuation bins")
        else:
            count = 3 if model["estimator"] == "ensemble" else 1
            if bins is not None or type(coefficients) is not list or len(coefficients) != count:
                raise ValueError("invalid fixed progress coefficient roster")
            for member in coefficients:
                if (
                    type(member) is not list
                    or len(member) != len(FEATURE_NAMES) + 1
                    or any(
                        type(value) not in (int, float)
                        or abs(value) > 8
                        or not math.isfinite(value)
                        for value in member
                    )
                ):
                    raise ValueError("progress coefficients exceed bounded finite fitting")


def predict_progress(model: dict, checkpoint: dict, *, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    _validate_model(model)
    features = _features(checkpoint)
    predictions = {}
    for name, output in model["outputs"].items():
        members = output["coefficients"]
        values = [] if members is None else [_sigmoid(member, features) for member in members]
        value = None
        if values:
            value = math.fsum(values) / len(values)
        elif output["bins"] is not None:
            value = output["bins"][_bin(features)]
        predictions[name] = dict(
            value=value,
            support=dict(output["support"]),
            ensemble_spread=max(values) - min(values) if len(values) == 3 else None,
        )
    return predictions
