"""Closed Criterion bundles with pinned native I/O and complete evidence reconstruction."""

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

from .criteria_study import _SOURCE_NAMES, PROTOCOL, _parts, verify_criteria_study
from .criteria_work import CriteriaWorkError, _add_work

VERSION = "cooperation-criteria-bundle-v1"
_MAX_BYTES = 64 * 1024 * 1024
_PROBES = tuple(f"probes-{i:03d}.json" for i in range(29))
_JUDGMENTS = tuple(f"judgments-{i:03d}.json" for i in range(29))
_PRIVATE = tuple(
    sorted(
        (
            "header.json",
            "source-header.json",
            "blind-labels.json",
            *(
                f"source-{family}-{name}.json"
                for family, names in _SOURCE_NAMES.items()
                for name in names
            ),
            *_PROBES,
            *_JUDGMENTS,
        )
    )
)
_MEMBERS = {"report.json", *("private/" + name for name in _PRIVATE)}
_HEADER = {"protocol", "seed", "restriction", "work"}


def _io_work() -> dict:
    return dict(
        artifact_file_read_attempts=0,
        artifact_files_read=0,
        artifact_bytes_read=0,
        artifact_file_write_attempts=0,
        artifact_files_written=0,
        artifact_bytes_written=0,
    )


def _failure(error: Exception, work: dict) -> CriteriaWorkError:
    if isinstance(error, CriteriaWorkError):
        _add_work(work, error.work)
    return CriteriaWorkError(str(error), work)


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
        raise ValueError("Criterion bundle differs from its complete bounded member roster")
    return files


def _same_directory(path: Path, descriptor: int) -> None:
    current = io._directory(path)
    try:
        if io._identity(os.fstat(current))[:2] != io._identity(os.fstat(descriptor))[:2]:
            raise ValueError("Criterion output directory identity changed")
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
            raise ValueError("Criterion bundle requires native capture and aggregate report")
        result = deepcopy(result)
        report = verify_criteria_study(result["capture"], enabled=True)
        _add_work(work, report["work"])
        if canonical(report) != canonical(result["report"]):
            raise ValueError("Criterion report does not reproduce from native evidence")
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
            raise ValueError("Criterion bundle exceeds its whole byte bound")
        _same_directory(path.parent, parent)
        with ExitStack() as cleanup:
            root = io.mkdir(parent, path.name)
            cleanup.callback(os.close, root)
            private = io.mkdir(root, "private")
            cleanup.callback(os.close, private)
            reader = _Reader(path, work)
            cleanup.callback(reader.close)
            if reader.identity != io._identity(os.fstat(root))[:2]:
                raise ValueError("Criterion output directory identity changed")
            reader.directories[("private",)] = io._identity(os.fstat(private))[:2]
            for name, data in files.items():
                descriptor = private if name.startswith("private/") else root
                work["artifact_file_write_attempts"] += 1
                io.write(descriptor, name.split("/")[-1], data)
                work["artifact_files_written"] += 1
                work["artifact_bytes_written"] += len(data)
                if reader.read(tuple(name.split("/"))) != data:
                    raise ValueError("Criterion written member differs from verified evidence")
            _closed_roster(reader)
            reader.recheck()
            _closed_roster(reader)
            _same_directory(path.parent, parent)
        return manifest, work, reader.identity
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        raise _failure(error, work) from error
    finally:
        os.close(parent)


def _assemble(values: dict) -> dict:
    header = values["private/header.json"]
    source_header = values["private/source-header.json"]
    labels = values["private/blind-labels.json"]
    if (
        type(header) is not dict
        or set(header) != _HEADER
        or type(source_header) is not dict
        or set(source_header) != {"protocol", "work"}
        or type(labels) is not dict
        or set(labels) != {"labels"}
    ):
        raise ValueError("criterion bundle header differs from its frozen schema")
    return dict(
        **header,
        sources=dict(
            **source_header,
            sources={
                family: {name: values[f"private/source-{family}-{name}.json"] for name in names}
                for family, names in _SOURCE_NAMES.items()
            },
        ),
        blind_labels=labels["labels"],
        probes=[values["private/" + name] for name in _PROBES],
        judgments=[values["private/" + name] for name in _JUDGMENTS],
    )


def _closed_roster(reader: _Reader) -> None:
    if reader.names() != ("manifest.json", "private", "report.json") or (
        reader.names(("private",)) != _PRIVATE
    ):
        raise ValueError("Criterion bundle has extra, missing or changed members")


def _read(
    path: Path, *, identity: tuple[int, int] | None = None, parent: int | None = None
) -> tuple[dict, dict]:
    work = _io_work()
    reader = _Reader(Path(path), work)
    try:
        if identity is not None and reader.identity != identity:
            raise ValueError("Criterion read-back directory differs from published bundle")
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
            raise ValueError("Criterion bundle requires its exact frozen manifest")
        _closed_roster(reader)
        retained, values = {}, {}
        for name, digest in manifest["members"].items():
            data = reader.read(tuple(name.split("/")))
            if reader.bytes > _MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Criterion bundle byte bound or digest mismatch")
            retained[name], values[name] = data, io.load(data)
        capture = _assemble(values)
        report = verify_criteria_study(capture, enabled=True)
        _add_work(work, report["work"])
        if retained != _files(capture, report):
            raise ValueError("Criterion evidence or aggregate report does not reproduce")
        reader.recheck()
        _closed_roster(reader)
        if parent is not None:
            _same_directory(reader.path.parent, parent)
        return report, work
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        raise _failure(error, work) from error
    finally:
        reader.close()


def write_criteria_bundle(result: dict, path: Path, *, enabled: bool = False) -> dict | None:
    """Verify before exclusive publication to a fresh real path; return the manifest."""
    if not enabled_flag(enabled):
        return None
    return _write(result, path)[0]


def read_criteria_bundle(path: Path, *, enabled: bool = False) -> dict | None:
    """Return public aggregates only after native reconstruction and descriptor recheck."""
    if not enabled_flag(enabled):
        return None
    return _read(path)[0]
