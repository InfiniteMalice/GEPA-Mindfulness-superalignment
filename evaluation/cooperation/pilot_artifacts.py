"""Fresh pilot bundles with source snapshots, private captures and recomputed reports."""

# Standard library
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

# Local
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag
from synthetic_data.cooperation.records import Source
from synthetic_data.generators.cooperation_workload import (
    PROTOCOL as GENERATION_PROTOCOL,
)
from synthetic_data.generators.cooperation_workload import summarize_generation_workload
from synthetic_data.generators.recursive_cooperation_generator import _source_bytes

from .pilots import PROTOCOL as DEBUGGING_PROTOCOL
from .pilots import summarize_debugging

VERSION = "cooperation-pilot-bundle-v1"


def _layout(protocol: str) -> tuple[str, int]:
    if protocol == DEBUGGING_PROTOCOL:
        return "episodes", 96
    if protocol == GENERATION_PROTOCOL:
        return "families", 100
    raise ValueError("unknown cooperation pilot protocol")


def _summary(capture: dict[str, Any]) -> dict[str, Any]:
    if type(capture) is not dict:
        raise ValueError("pilot capture must be an object")
    _layout(capture.get("protocol"))
    summarize = (
        summarize_debugging
        if capture["protocol"] == DEBUGGING_PROTOCOL
        else summarize_generation_workload
    )
    report = summarize(capture, enabled=True)
    assert report is not None
    return report


def _reference(capture: dict[str, Any]) -> dict[str, Any]:
    return (
        capture if capture["protocol"] == DEBUGGING_PROTOCOL else capture["families"][0]["family"]
    )


def _check_source(capture: dict[str, Any], data: bytes) -> None:
    reference = _reference(capture)
    source = Source.from_dict(reference["source"])
    if len(data) > 4 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != (
        reference["source_file_digest"]
    ):
        raise ValueError("pilot source snapshot changed since capture")
    restored, digest = _source_bytes(data, Path(source.path))
    if restored != source or digest != reference["source_file_digest"]:
        raise ValueError("pilot source row does not match its valid rich snapshot")


def _files(capture: dict[str, Any], report: dict[str, Any], source: bytes) -> dict[str, bytes]:
    _check_source(capture, source)
    field, _ = _layout(capture["protocol"])
    files = {
        "private/source.jsonl": source,
        "private/header.json": canonical({k: v for k, v in capture.items() if k != field}),
        "report.json": canonical(report),
    }
    files.update(
        (f"private/capture-{index:03d}.json", canonical(row))
        for index, row in enumerate(capture[field])
    )
    return files


def write_pilot_bundle(
    result: dict[str, Any], path: Path, *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    if type(result) is not dict or set(result) != {"capture", "report"}:
        raise ValueError("pilot result requires a capture and report")
    capture = result["capture"]
    report = _summary(capture)
    if result["report"] != report:
        raise ValueError("pilot report does not reproduce from its captured evidence")
    source_path = Path(_reference(capture)["source"]["path"])
    with source_path.open("rb") as stream:
        source = stream.read(4 * 1024 * 1024 + 1)
    files = _files(capture, report, source)
    manifest = dict(
        version=VERSION,
        protocol=capture["protocol"],
        members={name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    )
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


def read_pilot_bundle(path: Path, *, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    reader = io.Reader(Path(path))
    try:
        manifest = reader.json(("manifest.json",))
        if (
            type(manifest) is not dict
            or set(manifest) != {"version", "protocol", "members"}
            or manifest["version"] != VERSION
            or type(manifest["members"]) is not dict
        ):
            raise ValueError("invalid cooperation pilot manifest")
        field, count = _layout(manifest["protocol"])
        names = tuple(f"capture-{i:03d}.json" for i in range(count))
        private_names = tuple(sorted((*names, "header.json", "source.jsonl")))
        expected = {"private/" + name for name in private_names} | {"report.json"}
        if (
            reader.names() != ("manifest.json", "private", "report.json")
            or reader.names(("private",)) != private_names
            or set(manifest["members"]) != expected
        ):
            raise ValueError("pilot manifest has unexpected or missing members")
        for name, digest in manifest["members"].items():
            if hashlib.sha256(reader.read(tuple(name.split("/")))).hexdigest() != digest:
                raise ValueError("pilot manifest digest mismatch")
        header = reader.json(("private", "header.json"))
        if (
            type(header) is not dict
            or field in header
            or header.get("protocol") != (manifest["protocol"])
        ):
            raise ValueError("pilot capture header conflicts with its manifest")
        capture = {**header, field: [reader.json(("private", name)) for name in names]}
        report = _summary(capture)
        files = _files(capture, report, reader.read(("private", "source.jsonl")))
        if any(reader.read(tuple(name.split("/"))) != data for name, data in files.items()):
            raise ValueError("pilot report or capture does not reproduce from retained sources")
        reader.recheck()
        return report
    finally:
        reader.close()
