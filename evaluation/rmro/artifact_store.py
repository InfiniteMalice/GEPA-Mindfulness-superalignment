"""Exclusive append-only snapshots of closed declaration graphs, without execution authority."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..causal_records import content_digest
from . import artifact_graph as graph
from . import artifact_io as io
from . import artifact_summary as public
from . import profiles, records, search
from .cpu_records import NativeFile

MAX_EPOCHS = 161
MAX_CHUNK_MEMBERS = 256
MAX_CHUNKS = 1024
FORMAT = public.FORMAT


@dataclass(frozen=True)
class ArtifactSnapshot:
    sequence: int
    checkpoint_digest: str
    graph_digest: str
    semantic_digest: str
    kind: str
    profile: str
    run: Any
    measurements: dict[str, Any]
    validation_scope: str = public.SCOPE
    confers_authority: bool = False


class IncompleteArtifactError(ValueError):
    """An exclusive intent exists without a committed outcome; dispatch must not be retried."""


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def exact(value: Any, names: set[str]) -> None:
    if type(value) is not dict or set(value) != names:
        raise ValueError("artifact requires exact fields")


def manifest(protocol: records.StudyProtocol, kind: str, profile: str) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "kind": kind,
        "profile": profile,
        "seed": protocol.seed,
        "protocol_digest": records.record_digest(protocol),
        "source_roster_digest": content_digest([s.to_dict() for s in protocol.sources]),
        "checkpoint_digest": protocol.checkpoint_digest,
        "confers_authority": False,
    }


def declaration(run: Any, kind: str) -> tuple[records.StudyProtocol, str]:
    if kind == "search":
        graph.validate_search(run)
        protocol = run.state.protocol
        profile = "smoke-v1" if profiles.is_smoke_protocol(protocol) else "substantive-v1"
    elif kind == "experiment":
        graph.validate_experiment(run)
        protocol, profile = run.plan.protocol, run.plan.profile
    elif kind == "cpu":
        graph.validate_cpu(run)
        protocol, profile = run.plan.protocol, "native-cpu-v1"
    else:
        raise ValueError("unknown artifact root kind")
    return protocol, profile


def _stats() -> dict[str, Any]:
    return {"members": 0, "files": 0, "bytes": 0, "chunks": 0}


def _account(stats: dict[str, dict[str, int]], segment: str, size: int, members: int) -> None:
    row = stats.setdefault(segment, _stats())
    row["files"] += 1
    row["bytes"] += size
    row["members"] += members
    if members:
        row["chunks"] += 1
    if (
        row["files"] > io.MAX_FILES
        or row["bytes"] > graph.MAX_SEGMENT_BYTES
        or row["members"] > graph.MAX_MEMBERS
        or row["chunks"] > MAX_CHUNKS
    ):
        raise ValueError("artifact cumulative segment bound exceeded")


class Writer:
    def __init__(
        self,
        root: int,
        sequence: int,
        previous: str | None,
        header: dict[str, Any],
        keys: set[tuple[str, str]],
        stats: dict[str, dict[str, int]],
        total: int,
        operation: str,
        max_dispatches: int | None,
        max_members: int | None,
        native_commitments: tuple[NativeFile, ...] = (),
    ) -> None:
        if not 0 <= sequence < MAX_EPOCHS:
            raise ValueError("artifact snapshot bound exceeded")
        self.root, self.sequence, self.previous, self.header = root, sequence, previous, header
        self.keys, self.stats, self.total = keys, stats, total
        self.native_commitments = native_commitments
        private = os.open("private", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        try:
            self.epoch = io.mkdir(private, f"epoch-{sequence:06d}")
        finally:
            os.close(private)
        self.files: list[dict[str, Any]] = []
        try:
            self._file(
                "intent.json",
                graph.canonical(
                    {
                        "format": FORMAT,
                        "sequence": sequence,
                        "prior": previous,
                        "operation": operation,
                        "max_dispatches": max_dispatches,
                        "max_members": max_members,
                    }
                ),
                "outer",
                0,
            )
            os.fsync(self.epoch)
        except BaseException:
            os.close(self.epoch)
            raise

    def close(self) -> None:
        os.close(self.epoch)
        os.close(self.root)

    def _bounded_write(self, descriptor: int, name: str, data: bytes) -> None:
        if self.total + len(data) > io.MAX_OUTPUT_BYTES:
            raise ValueError("whole artifact output byte bound exceeded")
        io.write(descriptor, name, data)
        self.total += len(data)

    def _file(self, name: str, data: bytes, segment: str, members: int) -> None:
        _account(self.stats, segment, len(data), members)
        self._bounded_write(self.epoch, name, data)
        self.files.append(
            {
                "name": name,
                "sha256": sha(data),
                "bytes": len(data),
                "segment": segment,
                "members": members,
            }
        )
        if len(self.files) > io.MAX_FILES:
            raise ValueError("artifact epoch file bound exceeded")

    def finish(self, run: Any) -> ArtifactSnapshot:
        protocol, profile = declaration(run, self.header["kind"])
        if manifest(protocol, self.header["kind"], profile) != self.header:
            raise ValueError("manifest/root declaration binding mismatch")
        if self.header["kind"] == "cpu":
            require_cpu_native_extension(self.native_commitments, run.native_files)
        buffers: dict[str, tuple[list[dict[str, Any]], int]] = {}
        references: list[list[str]] = []
        index = 0

        def flush(segment: str) -> None:
            nonlocal index
            rows, _ = buffers.get(segment, ([], 0))
            if rows:
                data = graph.canonical({"format": FORMAT, "members": rows})
                self._file(f"data-{index:06d}.json", data, segment, len(rows))
                index += 1
                buffers[segment] = [], 64

        def emit(member: dict[str, Any]) -> None:
            key = member["kind"], member["digest"]
            references.append(["ref", *key])
            if key in self.keys:
                return
            segment = encoder.segments[key]
            rows, size = buffers.setdefault(segment, ([], 64))
            cost = len(graph.canonical(member)) + 1
            if rows and (len(rows) >= MAX_CHUNK_MEMBERS or size + cost > graph.MAX_FILE_BYTES):
                flush(segment)
                rows, size = buffers[segment]
            if size + cost > graph.MAX_FILE_BYTES:
                raise ValueError("artifact member cannot fit in a bounded chunk")
            rows.append(member)
            buffers[segment] = rows, size + cost
            self.keys.add(key)

        encoder = graph.Encoder(emit)
        reference = encoder.encode(run)
        for segment in tuple(buffers):
            flush(segment)
        root_segment = "search:1" if self.header["kind"] == "search" else "outer"
        for offset in range(0, len(references), MAX_CHUNK_MEMBERS):
            self._file(
                f"index-{offset // MAX_CHUNK_MEMBERS:06d}.json",
                graph.canonical(
                    {
                        "format": FORMAT,
                        "references": references[offset : offset + MAX_CHUNK_MEMBERS],
                    }
                ),
                root_segment,
                0,
            )
        summary = public.summarize(run, self.header["kind"], profile)
        summary_bytes, markdown = graph.canonical(summary), public.markdown(summary)
        stem = f"summary-{self.sequence:06d}"
        _account(self.stats, "outer", len(summary_bytes), 0)
        _account(self.stats, "outer", len(markdown), 0)
        self._bounded_write(self.root, stem + ".json", summary_bytes)
        self._bounded_write(self.root, stem + ".md", markdown)
        os.fsync(self.epoch)
        checkpoint = {
            "format": FORMAT,
            "sequence": self.sequence,
            "prior": self.previous,
            "manifest_digest": content_digest(self.header),
            "root": reference,
            "semantic_digest": run.semantic_digest,
            "files": self.files,
            "summary_json_sha256": sha(summary_bytes),
            "summary_md_sha256": sha(markdown),
        }
        data = graph.canonical(checkpoint)
        _account(self.stats, "outer", len(data), 0)
        self._bounded_write(self.epoch, "checkpoint.json", data)
        os.fsync(self.epoch)
        os.fsync(self.root)
        return ArtifactSnapshot(
            self.sequence,
            sha(data),
            reference[2],
            run.semantic_digest,
            self.header["kind"],
            profile,
            run,
            {"segments": self.stats, "bytes": self.total, "members": len(self.keys)},
        )


def begin(
    path: Path,
    protocol: records.StudyProtocol,
    kind: str,
    profile: str,
    *,
    operation: str,
    max_dispatches: int | None = None,
    max_members: int | None = None,
) -> Writer:
    header = manifest(protocol, kind, profile)
    root = io.create(path)
    try:
        io.write(root, "manifest.json", graph.canonical(header))
        private = io.mkdir(root, "private")
        os.close(private)
        if kind == "cpu":
            native = io.mkdir(root, "native")
            os.close(native)
        stats: dict[str, dict[str, int]] = {}
        _account(stats, "outer", len(graph.canonical(header)), 0)
        return Writer(
            root,
            0,
            None,
            header,
            set(),
            stats,
            len(graph.canonical(header)),
            operation,
            max_dispatches,
            max_members,
        )
    except BaseException:
        os.close(root)
        raise


class ReadRun:
    """Pinned consumed declarations and append coordinates; never a resumed host."""

    def __init__(self, path: Path) -> None:
        self.reader = io.Reader(path)
        self.keys: set[tuple[str, str]] = set()
        self.stats: dict[str, dict[str, int]] = {}
        self.members: dict[tuple[str, str], dict[str, Any]] = {}
        try:
            self.snapshot = self._read()
        except (AttributeError, KeyError, TypeError, IndexError) as error:
            self.reader.close()
            raise ValueError("malformed artifact declaration graph") from error
        except BaseException:
            self.reader.close()
            raise

    def close(self) -> None:
        self.reader.close()

    def _read(self) -> ArtifactSnapshot:
        reader = self.reader
        self.header = reader.json(("manifest.json",))
        _account(self.stats, "outer", len(graph.canonical(self.header)), 0)
        exact(
            self.header,
            {
                "format",
                "kind",
                "profile",
                "seed",
                "protocol_digest",
                "source_roster_digest",
                "checkpoint_digest",
                "confers_authority",
            },
        )
        if (
            self.header["format"] != FORMAT
            or self.header["confers_authority"] is not False
            or type(self.header["seed"]) is not int
        ):
            raise ValueError("unsupported artifact manifest")
        epochs = reader.names(("private",))
        if not epochs or len(epochs) > MAX_EPOCHS:
            raise ValueError("artifact requires a bounded committed epoch sequence")
        expected_root = {"manifest.json", "private"}
        previous = None
        native_commitments: tuple[NativeFile, ...] = ()
        snapshot = None
        for sequence, name in enumerate(epochs):
            if name != f"epoch-{sequence:06d}":
                raise ValueError("artifact epoch gap or unexpected entry")
            parts = ("private", name)
            prior_keys = set(self.keys)
            names = set(reader.names(parts))
            if "checkpoint.json" not in names:
                raise IncompleteArtifactError("incomplete intent: outcome unknown; cannot replay")
            data = reader.read(parts + ("checkpoint.json",))
            checkpoint = io.load(data)
            _account(self.stats, "outer", len(data), 0)
            exact(
                checkpoint,
                {
                    "format",
                    "sequence",
                    "prior",
                    "manifest_digest",
                    "root",
                    "semantic_digest",
                    "files",
                    "summary_json_sha256",
                    "summary_md_sha256",
                },
            )
            if (
                checkpoint["format"] != FORMAT
                or type(checkpoint["sequence"]) is not int
                or checkpoint["sequence"] != sequence
                or checkpoint["prior"] != previous
                or checkpoint["manifest_digest"] != content_digest(self.header)
            ):
                raise ValueError("checkpoint sequence/manifest binding mismatch")
            descriptors = checkpoint["files"]
            if type(descriptors) is not list or not 1 <= len(descriptors) <= io.MAX_FILES:
                raise ValueError("checkpoint file roster bound exceeded")
            expected_names = {"checkpoint.json"}
            references: list[tuple[str, str]] = []
            counters = {"data": 0, "index": 0}
            for descriptor in descriptors:
                exact(descriptor, {"name", "sha256", "bytes", "segment", "members"})
                if type(descriptor["bytes"]) is not int or descriptor["bytes"] < 0:
                    raise ValueError("invalid checkpoint byte count")
                filename = descriptor["name"]
                if filename in expected_names:
                    raise ValueError("duplicate checkpoint file")
                expected_names.add(filename)
                raw = reader.read(parts + (filename,))
                if sha(raw) != descriptor["sha256"] or len(raw) != descriptor["bytes"]:
                    raise ValueError("checkpoint file digest/size mismatch")
                content = io.load(raw)
                if filename == "intent.json":
                    exact(
                        content,
                        {
                            "format",
                            "sequence",
                            "prior",
                            "operation",
                            "max_dispatches",
                            "max_members",
                        },
                    )
                    if (
                        type(content["sequence"]) is not int
                        or content["sequence"] != sequence
                        or content["prior"] != previous
                        or content["format"] != FORMAT
                        or content["operation"]
                        not in ("offline", "snapshot", "resume", "experiment")
                    ):
                        raise ValueError("intent binding mismatch")
                    search._limit(content["max_dispatches"], "max_dispatches", 160)
                    search._limit(content["max_members"], "max_members", 4096)
                    count = 0
                else:
                    prefix = "data" if filename.startswith("data-") else "index"
                    if filename != f"{prefix}-{counters[prefix]:06d}.json":
                        raise ValueError("unexpected or unordered chunk name")
                    counters[prefix] += 1
                    field = "members" if prefix == "data" else "references"
                    exact(content, {"format", field})
                    rows = content[field]
                    if (
                        content["format"] != FORMAT
                        or type(rows) is not list
                        or not 1 <= len(rows) <= MAX_CHUNK_MEMBERS
                    ):
                        raise ValueError("chunk member/reference bound exceeded")
                    count = len(rows) if prefix == "data" else 0
                    for row in rows:
                        if prefix == "data":
                            if type(row) is not dict or "kind" not in row or "digest" not in row:
                                raise ValueError("invalid member envelope")
                            key = row["kind"], row["digest"]
                            if (
                                type(key[0]) is not str
                                or type(key[1]) is not str
                                or key in self.keys
                            ):
                                raise ValueError("duplicate or invalid graph member")
                            self.keys.add(key)
                            self.members[key] = row
                        else:
                            if (
                                type(row) is not list
                                or len(row) != 3
                                or row[0] != "ref"
                                or type(row[1]) is not str
                                or type(row[2]) is not str
                            ):
                                raise ValueError("invalid index reference")
                            references.append((row[1], row[2]))
                if type(descriptor["members"]) is not int or descriptor["members"] != count:
                    raise ValueError("chunk member count mismatch")
                segment = descriptor["segment"]
                if type(segment) is not str or segment not in {
                    "outer",
                    *(f"search:{n}" for n in range(1, graph.MAX_SEARCHES + 1)),
                }:
                    raise ValueError("invalid storage segment")
                _account(self.stats, segment, len(raw), count)
            if names != expected_names or not {"intent.json"}.issubset(names):
                raise ValueError("unexpected or missing epoch files")
            if len(references) != len(set(references)):
                raise ValueError("duplicate ordered graph index")
            decoder = graph.Decoder(self.members)
            run = decoder.decode(checkpoint["root"])
            if set(decoder.cache) != set(references):
                raise ValueError("incomplete or extraneous graph index")
            if not (self.keys - prior_keys).issubset(decoder.cache):
                raise ValueError("unreachable newly supplied graph member")
            protocol, profile = declaration(run, self.header["kind"])
            if manifest(protocol, self.header["kind"], profile) != self.header:
                raise ValueError("manifest/root declaration binding mismatch")
            if run.semantic_digest != checkpoint["semantic_digest"]:
                raise ValueError("checkpoint semantic binding mismatch")
            if self.header["kind"] == "cpu":
                require_cpu_native_extension(native_commitments, run.native_files)
                native_commitments = run.native_files
            stem = f"summary-{sequence:06d}"
            for suffix, expected in (
                ("json", graph.canonical(public.summarize(run, self.header["kind"], profile))),
                ("md", public.markdown(public.summarize(run, self.header["kind"], profile))),
            ):
                filename = stem + "." + suffix
                expected_root.add(filename)
                content = reader.read((filename,))
                _account(self.stats, "outer", len(content), 0)
                if (
                    content != expected
                    or sha(content) != checkpoint[f"summary_{suffix}_sha256"]
                    or len(content) > public.MAX_SUMMARY_BYTES
                ):
                    raise ValueError("redacted summary binding mismatch")
            previous = sha(data)
            snapshot = ArtifactSnapshot(
                sequence,
                previous,
                checkpoint["root"][2],
                run.semantic_digest,
                self.header["kind"],
                profile,
                run,
                {
                    "segments": self.stats,
                    "bytes": reader.bytes,
                    "members": len(self.keys),
                    "files": len(reader.files),
                },
            )
        if self.header["kind"] == "cpu" and snapshot is not None:
            expected_root.add("native")
            if _native_inventory(reader) != snapshot.run.native_files:
                raise ValueError("native immutable inventory mismatch")
        if set(reader.names()) != expected_root or snapshot is None:
            raise ValueError("unexpected artifact root entries")
        reader.recheck()
        return snapshot

    def append(self, max_dispatches: int | None, max_members: int | None) -> Writer:
        self.reader.recheck()
        root = os.dup(self.reader.fd)
        try:
            return Writer(
                root,
                self.snapshot.sequence + 1,
                self.snapshot.checkpoint_digest,
                self.header,
                self.keys,
                self.stats,
                self.reader.bytes,
                "resume",
                max_dispatches,
                max_members,
                self.snapshot.run.native_files if self.header["kind"] == "cpu" else (),
            )
        except BaseException:
            os.close(root)
            raise


def require_cpu_native_extension(
    previous: tuple[NativeFile, ...], current: tuple[NativeFile, ...]
) -> None:
    """A later snapshot may add names but cannot change an earlier named commitment."""
    for inventory in (previous, current):
        if type(inventory) is not tuple or len(inventory) > io.MAX_FILES:
            raise ValueError("native inventory tuple bound exceeded")
        for entry in inventory:
            if type(entry) is not NativeFile:
                raise ValueError("native inventory requires exact named file records")
            entry.__post_init__()
        names = tuple(entry.relative_name for entry in inventory)
        # Match the existing sorted directory traversal, including directory/file
        # names whose punctuation orders differently as a joined path string.
        if names != tuple(sorted(set(names), key=lambda name: tuple(name.split("/")))):
            raise ValueError("native inventory requires sorted unique paths")
    by_name = {entry.relative_name: entry for entry in current}
    if any(by_name.get(entry.relative_name) != entry for entry in previous):
        raise ValueError("native immutable commitment changed or removed")


def _native_inventory(reader: io.Reader) -> tuple[NativeFile, ...]:

    result = []
    entries = 0

    def visit(parts: tuple[str, ...]) -> None:
        nonlocal entries
        if len(parts) > 10:
            raise ValueError("native directory depth exceeded")
        descriptor = reader.directory(parts)
        try:
            for name in reader.names(parts):
                # Empty directories consume traversal work without producing file records.
                entries += 1
                if entries > io.MAX_FILES:
                    raise ValueError("native cumulative entry bound exceeded")
                io.safe_name(name)
                metadata = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                if stat.S_ISDIR(metadata.st_mode):
                    visit(parts + (name,))
                elif stat.S_ISREG(metadata.st_mode):
                    data = reader.read(parts + (name,))
                    result.append(
                        NativeFile(
                            relative_name="/".join(parts + (name,)),
                            sha256=sha(data),
                            size=len(data),
                        )
                    )
                else:
                    raise ValueError("native inventory requires regular files/directories")
        finally:
            os.close(descriptor)

    visit(("native",))
    return tuple(result)


def cpu_native_inventory(path: Path) -> tuple[NativeFile, ...]:
    reader = io.Reader(path)
    try:
        result = _native_inventory(reader)
        reader.recheck()
        return result
    finally:
        reader.close()


def cpu_native_directory(path: Path, name: str) -> None:
    if not name.startswith("invocation-") or len(name) != 15 or not name[11:].isdigit():
        raise ValueError("native invocation requires its bounded fixed name")
    root = io._directory(path)
    try:
        native = os.open("native", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        try:
            child = io.mkdir(native, name)
            os.close(child)
        finally:
            os.close(native)
    finally:
        os.close(root)


def cpu_write_inputs(path: Path, payload: bytes) -> None:
    root = io._directory(path)
    try:
        native = os.open("native", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        try:
            child = io.mkdir(native, "inputs")
            try:
                io.write(child, "pairs.jsonl", payload)
            finally:
                os.close(child)
        finally:
            os.close(native)
    finally:
        os.close(root)
