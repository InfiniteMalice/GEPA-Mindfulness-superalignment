"""Closed Case18 bundles with pinned native I/O and complete evidence reconstruction."""

# Standard library
from __future__ import annotations

import hashlib
import os
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

# Local
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .case18_execution import Case18WorkError, _add_work
from .case18_study import PROTOCOL, _parts, verify_case18_extension

VERSION = "cooperation-case18-bundle-v1"
_MAX_BYTES = 64 * 1024 * 1024
_CLAIMS = tuple(f"claim-{i:03d}.json" for i in range(26))
_ORIGINALS = tuple(f"feasibility-original-{i:03d}.json" for i in range(2))
_AUDITS = tuple(f"feasibility-audit-{i:03d}.json" for i in range(2))
_PROFILES = tuple(tuple(f"profile-{p}-{i:03d}.json" for i in range(26)) for p in range(2))
_PRIVATE = tuple(
    sorted(
        (
            "header.json",
            "legacy.json",
            *_CLAIMS,
            *_ORIGINALS,
            *_AUDITS,
            *_PROFILES[0],
            *_PROFILES[1],
        )
    )
)
_MEMBERS = {"report.json", *("private/" + name for name in _PRIVATE)}
_HEADER = {
    "protocol",
    "seed",
    "restriction",
    "source_families",
    "budget",
    "roster",
    "profiles",
    "work",
}
_PROFILE_HEADER = {"name", "budget", "quota", "required_reserve", "remaining_budget", "work"}


def _io_work() -> dict:
    return dict(
        artifact_file_read_attempts=0,
        artifact_files_read=0,
        artifact_bytes_read=0,
        artifact_file_write_attempts=0,
        artifact_files_written=0,
        artifact_bytes_written=0,
    )


def _failure(error: Exception, work: dict) -> Case18WorkError:
    if isinstance(error, Case18WorkError):
        _add_work(work, error.work)
    return Case18WorkError(str(error), work)


class _Reader(io.Reader):
    """Count attempts and completed native reads; failed-transfer bytes are unavailable."""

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
    files = {"private/" + name: canonical(value) for name, value in _parts(capture).items()}
    files["report.json"] = canonical(report)
    if set(files) != _MEMBERS or sum(map(len, files.values())) > _MAX_BYTES:
        raise ValueError("Case18 bundle differs from its complete bounded member roster")
    return files


def _same_directory(path: Path, descriptor: int) -> None:
    current = io._directory(path)
    try:
        if io._identity(os.fstat(current))[:2] != io._identity(os.fstat(descriptor))[:2]:
            raise ValueError("Case18 output directory identity changed")
    finally:
        os.close(current)


def _write(
    result: dict, path: Path, *, parent: int | None = None
) -> tuple[dict, dict, tuple[int, int]]:
    if os.path.lexists(path):
        raise FileExistsError(path)
    path = io._absolute(Path(path))
    parent = io._directory(path.parent) if parent is None else os.dup(parent)
    work = _io_work()
    try:
        _same_directory(path.parent, parent)
        if type(result) is not dict or set(result) != {"capture", "report"}:
            raise ValueError("Case18 bundle requires native capture and aggregate report")
        result = deepcopy(result)
        report = verify_case18_extension(result["capture"], enabled=True)
        _add_work(work, report["work"])
        if canonical(report) != canonical(result["report"]):
            raise ValueError("Case18 report does not reproduce from native evidence")
        files = _files(result["capture"], report)
        manifest = dict(
            version=VERSION,
            protocol=PROTOCOL,
            members={
                name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())
            },
        )
        files["manifest.json"] = canonical(manifest)
        if sum(map(len, files.values())) > _MAX_BYTES:
            raise ValueError("Case18 bundle exceeds its whole byte bound")
        _same_directory(path.parent, parent)
        with ExitStack() as cleanup:
            root = io.mkdir(parent, path.name)
            cleanup.callback(os.close, root)
            private = io.mkdir(root, "private")
            cleanup.callback(os.close, private)
            reader = _Reader(path, work)
            cleanup.callback(reader.close)
            if reader.identity != io._identity(os.fstat(root))[:2]:
                raise ValueError("Case18 output directory identity changed")
            reader.directories[("private",)] = io._identity(os.fstat(private))[:2]
            for name, data in files.items():
                descriptor = private if name.startswith("private/") else root
                work["artifact_file_write_attempts"] += 1
                io.write(descriptor, name.split("/")[-1], data)
                work["artifact_files_written"] += 1
                work["artifact_bytes_written"] += len(data)
                if reader.read(tuple(name.split("/"))) != data:
                    raise ValueError("Case18 written member differs from verified evidence")
            _closed_roster(reader)
            reader.recheck()
            _closed_roster(reader)
            _same_directory(path.parent, parent)
        return manifest, work, reader.identity
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise _failure(error, work) from error
    finally:
        os.close(parent)


def _assemble(values: dict) -> dict:
    header = values["private/header.json"]
    if type(header) is not dict or set(header) != _HEADER:
        raise ValueError("Case18 bundle header differs from its frozen schema")
    profiles = header["profiles"]
    if (
        type(profiles) is not list
        or len(profiles) != 2
        or any(type(row) is not dict or set(row) != _PROFILE_HEADER for row in profiles)
    ):
        raise ValueError("Case18 bundle requires both frozen coverage profiles")
    return dict(
        **{key: value for key, value in header.items() if key != "profiles"},
        legacy=values["private/legacy.json"],
        claims=[values["private/" + name] for name in _CLAIMS],
        feasibility_originals=[values["private/" + name] for name in _ORIGINALS],
        feasibility_audits=[values["private/" + name] for name in _AUDITS],
        profiles=[
            dict(**row, rows=[values["private/" + name] for name in names])
            for row, names in zip(profiles, _PROFILES, strict=True)
        ],
    )


def _closed_roster(reader: _Reader) -> None:
    if reader.names() != ("manifest.json", "private", "report.json") or (
        reader.names(("private",)) != _PRIVATE
    ):
        raise ValueError("Case18 bundle has extra, missing or changed members")


def _read(
    path: Path, *, identity: tuple[int, int] | None = None, parent: int | None = None
) -> tuple[dict, dict]:
    work = _io_work()
    reader = _Reader(Path(path), work)
    try:
        if identity is not None and reader.identity != identity:
            raise ValueError("Case18 read-back directory differs from published bundle")
        if parent is not None:
            _same_directory(reader.path.parent, parent)
        manifest = reader.json(("manifest.json",))
        if (
            type(manifest) is not dict
            or set(manifest) != {"version", "protocol", "members"}
            or manifest["version"] != VERSION
            or manifest["protocol"] != PROTOCOL
            or type(manifest["members"]) is not dict
            or set(manifest["members"]) != _MEMBERS
        ):
            raise ValueError("Case18 bundle requires its exact frozen manifest")
        _closed_roster(reader)
        retained, values = {}, {}
        for name, digest in manifest["members"].items():
            data = reader.read(tuple(name.split("/")))
            if reader.bytes > _MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Case18 bundle byte bound or digest mismatch")
            retained[name], values[name] = data, io.load(data)
        capture = _assemble(values)
        report = verify_case18_extension(capture, enabled=True)
        _add_work(work, report["work"])
        if retained != _files(capture, report):
            raise ValueError("Case18 evidence or aggregate report does not reproduce")
        reader.recheck()
        _closed_roster(reader)
        if parent is not None:
            _same_directory(reader.path.parent, parent)
        return report, work
    except (ValueError, TypeError, KeyError, OSError) as error:
        raise _failure(error, work) from error
    finally:
        reader.close()


def write_case18_bundle(result: dict, path: Path, *, enabled: bool = False) -> dict | None:
    """Verify before exclusive publication to a fresh real path; return the manifest."""
    if not enabled_flag(enabled):
        return None
    return _write(result, path)[0]


def read_case18_bundle(path: Path, *, enabled: bool = False) -> dict | None:
    """Return public aggregates only after native reconstruction and descriptor recheck."""
    if not enabled_flag(enabled):
        return None
    return _read(path)[0]
