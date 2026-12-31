"""Immutable native progress bundles with private fits and aggregate public reports."""

# Standard library
from __future__ import annotations

import hashlib
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

# Local
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .progress_evaluation import PROTOCOL, summarize_progress
from .progress_models import ESTIMATORS

VERSION = "cooperation-progress-bundle-v1"
_MAX_BYTES = 64 * 1024 * 1024
_EPISODES = tuple(f"episode-{index:03d}.json" for index in range(45))
_PRIVATE = tuple(
    sorted(
        (
            "header.json",
            *_EPISODES,
            *(f"fitting-{index:03d}.json" for index in range(5)),
            *(f"evaluation-{index:03d}.json" for index in range(5)),
            *(f"model-{index:03d}-{name}.json" for index in range(5) for name in ESTIMATORS),
        )
    )
)
_MEMBERS = {"report.json", *("private/" + name for name in _PRIVATE)}


def _public_report(report: dict) -> dict:
    folds = []
    for row in report["evaluation"]["folds"]:
        fold = row["fold"]
        folds.append(
            dict(
                fold_id=fold["id"],
                status=fold["status"],
                fitting_clusters=len(fold["fit"]),
                calibration_clusters=len(fold["calibrate"]),
                evaluation_clusters=len(fold["evaluate"]),
                estimators={
                    name: {key: value for key, value in estimator.items() if key != "predictions"}
                    for name, estimator in row["estimators"].items()
                },
            )
        )
    return deepcopy(
        dict(
            protocol=PROTOCOL,
            sources=report["sources"],
            fitting_work=report["fitting"]["work"],
            evaluation_work=report["evaluation"]["work"],
            folds=folds,
            prediction_call_bound=report["evaluation"]["prediction_call_bound"],
            policy_training_updates=report["fitting"]["policy_training_updates"],
            priorities="shadow_diagnostics_only",
            population_interval=None,
            confers_authority=False,
        )
    )


def _files(capture: dict, report: dict) -> dict[str, bytes]:
    files = {
        "private/header.json": canonical(
            {key: value for key, value in capture.items() if key != "episodes"}
        ),
        "report.json": canonical(_public_report(report)),
    }
    for name, episode in zip(_EPISODES, capture["episodes"], strict=True):
        files["private/" + name] = canonical(episode)
    for index, row in enumerate(report["fitting"]["folds"]):
        files[f"private/fitting-{index:03d}.json"] = canonical(
            {key: value for key, value in row.items() if key != "models"}
        )
        for name in ESTIMATORS:
            files[f"private/model-{index:03d}-{name}.json"] = canonical(row["models"][name])
        evaluation = report["evaluation"]["folds"][index]
        files[f"private/evaluation-{index:03d}.json"] = canonical(evaluation)
    if set(files) != _MEMBERS or sum(map(len, files.values())) > _MAX_BYTES:
        raise ValueError("progress bundle exceeds its bounded complete member roster")
    return files


def write_progress_bundle(
    result: dict, path: Path, *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    if os.path.lexists(path):
        raise FileExistsError(path)
    path = io._absolute(Path(path))
    parent = io._directory(path.parent)
    os.close(parent)
    if type(result) is not dict or set(result) != {"capture", "report"}:
        raise ValueError("progress bundle requires native capture and a recomputed report")
    report = summarize_progress(result["capture"], enabled=True)
    if report != result["report"]:
        raise ValueError("progress report does not reproduce from its native evidence")
    files = _files(result["capture"], report)
    manifest = dict(
        version=VERSION,
        protocol=PROTOCOL,
        members={name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    )
    if sum(map(len, files.values())) + len(canonical(manifest)) > _MAX_BYTES:
        raise ValueError("progress bundle exceeds its whole byte bound")
    root = io.create(path)
    try:
        private = io.mkdir(root, "private")
        try:
            for name, data in files.items():
                descriptor = private if name.startswith("private/") else root
                io.write(descriptor, name.split("/")[-1], data)
            io.write(root, "manifest.json", canonical(manifest))
        finally:
            os.close(private)
    finally:
        os.close(root)
    return manifest


def read_progress_bundle(path: Path, *, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    reader = io.Reader(Path(path))
    try:
        manifest = reader.json(("manifest.json",))
        if (
            type(manifest) is not dict
            or set(manifest) != {"version", "protocol", "members"}
            or manifest["version"] != VERSION
            or manifest["protocol"] != PROTOCOL
            or type(manifest["members"]) is not dict
            or set(manifest["members"]) != _MEMBERS
        ):
            raise ValueError("progress bundle requires its exact frozen manifest")
        if reader.names() != ("manifest.json", "private", "report.json") or (
            reader.names(("private",)) != _PRIVATE
        ):
            raise ValueError("progress bundle has extra or missing members")
        retained, values = {}, {}
        for name, digest in manifest["members"].items():
            data = reader.read(tuple(name.split("/")))
            if reader.bytes > _MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("progress bundle byte bound or digest mismatch")
            retained[name], values[name] = data, io.load(data)
        header = values["private/header.json"]
        header_fields = {"protocol", "seed", "sources", "roster", "budget"}
        if type(header) is not dict or set(header) != header_fields:
            raise ValueError("progress header differs from its native capture schema")
        capture = {**header, "episodes": [values["private/" + name] for name in _EPISODES]}
        report = summarize_progress(capture, enabled=True)
        if retained != _files(capture, report):
            raise ValueError("progress sources, models, folds or report do not reproduce")
        reader.recheck()
        return report
    finally:
        reader.close()
