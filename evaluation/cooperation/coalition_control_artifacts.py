"""Fresh bounded control bundles retaining native removal graphs and study sources."""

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

from .coalition_control_records import MAX_MEMBERS
from .coalition_controls import MODES, PROTOCOL, verify_native_controls

VERSION = "cooperation-native-control-bundle-v1"
_MAX_BYTES = 64 * 1024 * 1024
_FIXED = {"header.json", "safeguard.json", "contexts.json", "public.json"}


def _names(header: dict[str, Any]) -> set[str]:
    if (
        type(header) is not dict
        or set(header) != {"protocol", "seed", "removals"}
        or header["protocol"] != PROTOCOL
        or type(header["removals"]) is not dict
        or set(header["removals"]) != set(MODES)
    ):
        raise ValueError("invalid native control bundle header")
    names = {"report.json", *("private/" + name for name in _FIXED)}
    for mode, packet in header["removals"].items():
        if (
            type(packet) is not dict
            or set(packet) != {"root", "count"}
            or type(packet["count"]) is not int
            or not 1 <= packet["count"] <= MAX_MEMBERS
        ):
            raise ValueError("native control graph has an invalid member roster")
        names.update(f"private/{mode}-{index:03d}.json" for index in range(packet["count"]))
    return names


def _files(capture: dict[str, Any], report: dict[str, Any]) -> dict[str, bytes]:
    header = dict(
        protocol=PROTOCOL,
        seed=capture["seed"],
        removals={
            mode: dict(root=packet["root"], count=len(packet["members"]))
            for mode, packet in capture["removals"].items()
        },
    )
    files = {"private/header.json": canonical(header), "report.json": canonical(report)}
    for name in ("safeguard", "contexts", "public"):
        files[f"private/{name}.json"] = canonical(capture[name])
    for mode, packet in capture["removals"].items():
        for index, member in enumerate(packet["members"]):
            files[f"private/{mode}-{index:03d}.json"] = canonical(member)
    if set(files) != _names(header) or sum(map(len, files.values())) > _MAX_BYTES:
        raise ValueError("native controls exceed their bounded complete bundle")
    return files


def write_native_control_bundle(
    result: dict[str, Any], path: Path, *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    if os.path.lexists(path):
        raise FileExistsError(path)
    if type(result) is not dict or set(result) != {"capture", "report"}:
        raise ValueError("native control bundle requires a capture and report")
    report = verify_native_controls(result["capture"], enabled=True)
    if result["report"] != report:
        raise ValueError("native control report does not reproduce")
    files = _files(result["capture"], report)
    manifest = dict(
        version=VERSION,
        protocol=PROTOCOL,
        members={name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    )
    if sum(map(len, files.values())) + len(canonical(manifest)) > _MAX_BYTES:
        raise ValueError("native control bundle exceeds its total byte bound")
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


def read_native_control_bundle(path: Path, *, enabled: bool = False) -> dict[str, Any] | None:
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
            or len(manifest["members"]) > 3 * MAX_MEMBERS + 5
            or "private/header.json" not in manifest["members"]
        ):
            raise ValueError("invalid native control manifest")
        header = reader.json(("private", "header.json"))
        names = _names(header)
        if (
            set(manifest["members"]) != names
            or reader.names() != ("manifest.json", "private", "report.json")
            or reader.names(("private",))
            != tuple(sorted(name.split("/")[1] for name in names if name.startswith("private/")))
        ):
            raise ValueError("native control bundle has extra or missing members")
        retained, values = {}, {}
        for name, digest in manifest["members"].items():
            data = reader.read(tuple(name.split("/")))
            if reader.bytes > _MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("native control bundle byte bound or digest mismatch")
            retained[name], values[name] = data, io.load(data)
        capture = dict(
            protocol=header["protocol"],
            seed=header["seed"],
            removals={
                mode: dict(
                    root=packet["root"],
                    members=[
                        values[f"private/{mode}-{index:03d}.json"]
                        for index in range(packet["count"])
                    ],
                )
                for mode, packet in header["removals"].items()
            },
            **{
                name: values[f"private/{name}.json"] for name in ("safeguard", "contexts", "public")
            },
        )
        report = verify_native_controls(capture, enabled=True)
        if retained != _files(capture, report):
            raise ValueError("native control report does not reproduce from retained evidence")
        reader.recheck()
        return report
    finally:
        reader.close()
