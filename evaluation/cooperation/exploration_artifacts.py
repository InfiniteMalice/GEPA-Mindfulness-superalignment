"""Bounded native exploration bundles with independently reconstructed evidence."""

# Standard library
from __future__ import annotations

import hashlib
import os
from pathlib import Path

# Local
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .exploration_replay import ReplayMismatch
from .exploration_study import PROTOCOL, verify_exploration

VERSION = "cooperation-exploration-bundle-v1"
_MAX_BYTES = 64 * 1024 * 1024
_EPISODES = tuple(f"episode-{index:03d}.json" for index in range(216))
_BANKS = ("bank-000.json", "bank-001.json")
_PRIVATE = tuple(sorted(("header.json", "calibration.json", *_BANKS, *_EPISODES)))
_MEMBERS = {"report.json", *("private/" + name for name in _PRIVATE)}
_HEADER = {"protocol", "seed", "restriction", "source_families", "roster", "budget"}


def _io_work() -> dict:
    return dict(
        artifact_file_read_attempts=0,
        artifact_files_read=0,
        artifact_bytes_read=0,
        artifact_file_write_attempts=0,
        artifact_files_written=0,
        artifact_bytes_written=0,
    )


def _add(work: dict, extra: dict) -> None:
    for key, value in extra.items():
        work[key] = work.get(key, 0) + value


def _failure(error: Exception, work: dict) -> ReplayMismatch:
    if isinstance(error, ReplayMismatch):
        _add(work, error.work)
    return ReplayMismatch(str(error), work)


class _Reader(io.Reader):
    """Count completed physical reads, including the owner's descriptor recheck."""

    def __init__(self, path: Path, work: dict) -> None:
        self.work = work
        super().__init__(path)

    def read(self, parts: tuple[str, ...]) -> bytes:
        self.work["artifact_file_read_attempts"] += 1
        data = super().read(parts)
        self.work["artifact_files_read"] += 1
        self.work["artifact_bytes_read"] += len(data)
        return data


def _files(capture: dict, report: dict) -> dict[str, bytes]:
    files = {
        "private/header.json": canonical({key: capture[key] for key in _HEADER}),
        "private/calibration.json": canonical(capture["calibration"]),
        "report.json": canonical(report),
    }
    for name, bank in zip(_BANKS, capture["banks"], strict=True):
        files["private/" + name] = canonical(bank)
    for name, episode in zip(_EPISODES, capture["episodes"], strict=True):
        files["private/" + name] = canonical(episode)
    if set(files) != _MEMBERS or sum(map(len, files.values())) > _MAX_BYTES:
        raise ValueError("exploration bundle exceeds its complete bounded member roster")
    return files


def _same_directory(path: Path, descriptor: int) -> None:
    current = io._directory(path)
    try:
        if io._identity(os.fstat(current))[:2] != io._identity(os.fstat(descriptor))[:2]:
            raise ValueError("exploration output directory identity changed")
    finally:
        os.close(current)


def _write(result: dict, path: Path) -> tuple[dict, dict]:
    if os.path.lexists(path):
        raise FileExistsError(path)
    path = io._absolute(Path(path))
    parent = io._directory(path.parent)
    work = _io_work()
    try:
        if type(result) is not dict or set(result) != {"capture", "report"}:
            raise ValueError("exploration bundle requires native capture and report")
        report = verify_exploration(result["capture"], enabled=True)
        _add(work, report["work"])
        if canonical(report) != canonical(result["report"]):
            raise ValueError("exploration report does not reproduce from native evidence")
        files = _files(result["capture"], report)
        digests = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
        manifest = dict(
            version=VERSION,
            protocol=PROTOCOL,
            members=digests,
        )
        files["manifest.json"] = canonical(manifest)
        if sum(map(len, files.values())) > _MAX_BYTES:
            raise ValueError("exploration bundle exceeds its whole byte bound")
        _same_directory(path.parent, parent)
        root = io.mkdir(parent, path.name)
        try:
            private = io.mkdir(root, "private")
            try:
                for name, data in files.items():
                    descriptor = private if name.startswith("private/") else root
                    work["artifact_file_write_attempts"] += 1
                    io.write(descriptor, name.split("/")[-1], data)
                    work["artifact_files_written"] += 1
                    work["artifact_bytes_written"] += len(data)
                _same_directory(path.parent, parent)
                _same_directory(path, root)
            finally:
                os.close(private)
        finally:
            os.close(root)
        return manifest, work
    except (ValueError, OSError) as error:
        raise _failure(error, work) from error
    finally:
        os.close(parent)


def _read(path: Path) -> tuple[dict, dict]:
    work = _io_work()
    reader = _Reader(Path(path), work)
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
            raise ValueError("exploration bundle requires its exact frozen manifest")
        if reader.names() != ("manifest.json", "private", "report.json") or (
            reader.names(("private",)) != _PRIVATE
        ):
            raise ValueError("exploration bundle has extra or missing members")
        retained, values = {}, {}
        for name, digest in manifest["members"].items():
            data = reader.read(tuple(name.split("/")))
            if reader.bytes > _MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("exploration bundle byte bound or digest mismatch")
            retained[name], values[name] = data, io.load(data)
        header = values["private/header.json"]
        if type(header) is not dict or set(header) != _HEADER:
            raise ValueError("exploration header differs from its frozen schema")
        capture = dict(
            **header,
            calibration=values["private/calibration.json"],
            banks=[values["private/" + name] for name in _BANKS],
            episodes=[values["private/" + name] for name in _EPISODES],
        )
        report = verify_exploration(capture, enabled=True)
        _add(work, report["work"])
        if retained != _files(capture, report):
            raise ValueError("exploration evidence or aggregate report does not reproduce")
        reader.recheck()
        if reader.names() != ("manifest.json", "private", "report.json") or (
            reader.names(("private",)) != _PRIVATE
        ):
            raise ValueError("exploration bundle member roster changed during verification")
        return report, work
    except (ValueError, OSError) as error:
        raise _failure(error, work) from error
    finally:
        reader.close()


def write_exploration_bundle(result: dict, path: Path, *, enabled: bool = False) -> dict | None:
    """Publish to a fresh real path only after native verification; return the manifest."""
    if not enabled_flag(enabled):
        return None
    return _write(result, path)[0]


def read_exploration_bundle(path: Path, *, enabled: bool = False) -> dict | None:
    """Reconstruct native evidence before returning public aggregates."""
    if not enabled_flag(enabled):
        return None
    return _read(path)[0]
