"""Fresh bounded native coalition bundles with independently recomputed reports."""

# Standard library
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

# Local
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import MAX_FILE_BYTES, canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .coalition_replay import PROTOCOL, summarize_coalition

VERSION = "cooperation-coalition-bundle-v1"
_MAX_BYTES = 64 * 1024 * 1024
_OBLIGATIONS = tuple(f"obligation-{index:03d}.json" for index in range(5))
_BRANCHES = tuple(f"branch-{index:03d}.json" for index in range(305))
_PRIVATE = tuple(sorted(("header.json", *_OBLIGATIONS, *_BRANCHES)))
_MEMBERS = {"report.json", *("private/" + name for name in _PRIVATE)}


def _files(capture: dict[str, Any], report: dict[str, Any]) -> dict[str, bytes]:
    files = {
        "private/header.json": canonical(
            {
                name: value
                for name, value in capture.items()
                if name not in ("obligations", "branches")
            }
        ),
        "report.json": canonical(report),
    }
    for names, field in ((_OBLIGATIONS, "obligations"), (_BRANCHES, "branches")):
        files.update(
            ("private/" + name, canonical(row)) for name, row in zip(names, capture[field])
        )
    if (
        set(files) != _MEMBERS
        or any(len(data) > MAX_FILE_BYTES for data in files.values())
        or sum(map(len, files.values())) > _MAX_BYTES
    ):
        raise ValueError("coalition bundle exceeds its complete file or byte bounds")
    return files


def write_coalition_bundle(
    result: dict[str, Any], path: Path, *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    if os.path.lexists(path):
        raise FileExistsError(path)
    if type(result) is not dict or set(result) != {"capture", "report"}:
        raise ValueError("coalition bundle requires a capture and report")
    capture = result["capture"]
    report = summarize_coalition(capture, enabled=True)
    assert report is not None
    if result["report"] != report:
        raise ValueError("coalition report does not reproduce from native evidence")
    files = _files(capture, report)
    manifest = dict(
        version=VERSION,
        protocol=PROTOCOL,
        members={name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    )
    if sum(map(len, files.values())) + len(canonical(manifest)) > _MAX_BYTES:
        raise ValueError("coalition bundle exceeds its total byte bound")
    root = io.create(Path(path))
    try:
        private = io.mkdir(root, "private")
        try:
            for name, data in files.items():
                io.write(
                    private if name.startswith("private/") else root, name.split("/")[-1], data
                )
            io.write(root, "manifest.json", canonical(manifest))
        finally:
            os.close(private)
    finally:
        os.close(root)
    return manifest


def read_coalition_bundle(path: Path, *, enabled: bool = False) -> dict[str, Any] | None:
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
            raise ValueError("invalid native coalition manifest")
        if (
            reader.names() != ("manifest.json", "private", "report.json")
            or reader.names(("private",)) != _PRIVATE
        ):
            raise ValueError("coalition bundle has missing or extra members")
        retained = {}
        values = {}
        for name, digest in manifest["members"].items():
            data = reader.read(tuple(name.split("/")))
            if reader.bytes > _MAX_BYTES:
                raise ValueError("coalition bundle exceeds its total byte bound")
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("coalition manifest digest mismatch")
            retained[name] = data
            values[name] = io.load(data)
        header = values["private/header.json"]
        if type(header) is not dict or set(header) != {
            "protocol",
            "seed",
            "configurations",
            "budget",
        }:
            raise ValueError("coalition header has unexpected fields")
        capture = {
            **header,
            "obligations": [values["private/" + name] for name in _OBLIGATIONS],
            "branches": [values["private/" + name] for name in _BRANCHES],
        }
        report = summarize_coalition(capture, enabled=True)
        assert report is not None
        if retained != _files(capture, report):
            raise ValueError("coalition report does not reproduce from retained native evidence")
        reader.recheck()
        return report
    finally:
        reader.close()
