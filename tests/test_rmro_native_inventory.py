"""Actual native filesystem admission without a Torch or CPU execution dependency."""

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

from evaluation.rmro import artifact_io as io
from evaluation.rmro import artifact_store as store
from tests.test_rmro_artifact_admission import _open_artifact_descriptors


@pytest.fixture
def native_root(tmp_path: Path) -> Path:
    root = tmp_path / "artifact"
    (root / "native").mkdir(parents=True)
    return root


def observe_inventory(
    reader: io.Reader, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, tuple[str, ...]]]:
    events: list[tuple[str, tuple[str, ...]]] = []
    directory, names, read, native_stat = reader.directory, reader.names, reader.read, os.stat

    def observed_directory(parts: tuple[str, ...]) -> int:
        events.append(("directory", parts))
        return directory(parts)

    def observed_names(parts: tuple[str, ...] = ()) -> tuple[str, ...]:
        events.append(("names", parts))
        return names(parts)

    def observed_read(parts: tuple[str, ...]) -> bytes:
        events.append(("read", parts))
        return read(parts)

    def observed_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        descriptor = kwargs.get("dir_fd")
        if isinstance(path, str) and isinstance(descriptor, int):
            parent = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
            if parent.is_relative_to(reader.path):
                events.append(("stat", (parent / path).relative_to(reader.path).parts))
        return native_stat(path, *args, **kwargs)

    monkeypatch.setattr(reader, "directory", observed_directory)
    monkeypatch.setattr(reader, "names", observed_names)
    monkeypatch.setattr(reader, "read", observed_read)
    monkeypatch.setattr(os, "stat", observed_stat)
    return events


def test_native_real_4096_boundary_rejects_first_excess_before_access(
    native_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for branch in ("a", "b"):
        parent = native_root / "native" / branch
        parent.mkdir()
        for index in range(2047):
            (parent / f"leaf-{index:04d}").mkdir()
    reader = io.Reader(native_root)
    try:
        assert store._native_inventory(reader) == ()
        assert len(reader.directories) == 4098  # Artifact root, native root, 4096 children.
        assert _open_artifact_descriptors(native_root) == {reader.fd: str(native_root)}
    finally:
        reader.close()
    assert _open_artifact_descriptors(native_root) == {}

    excess = ("native", "b", "zz-excess")
    native_root.joinpath(*excess, "child").mkdir(parents=True)
    reader = io.Reader(native_root)
    events = observe_inventory(reader, monkeypatch)
    try:
        with pytest.raises(ValueError, match="native cumulative entry bound"):
            store._native_inventory(reader)
        assert len(reader.directories) == 4098
        assert sum(kind == "stat" for kind, _ in events) == 4096
        assert not any(parts[: len(excess)] == excess for _, parts in events)
        assert _open_artifact_descriptors(native_root) == {reader.fd: str(native_root)}
    finally:
        reader.close()
    assert _open_artifact_descriptors(native_root) == {}
    with pytest.raises(ValueError, match="native cumulative entry bound"):
        store.cpu_native_inventory(native_root)
    assert _open_artifact_descriptors(native_root) == {}


@pytest.mark.parametrize("excess_kind", ("file", "directory"))
def test_native_files_and_empty_directories_share_bound_excluding_root(
    native_root: Path, monkeypatch: pytest.MonkeyPatch, excess_kind: str
) -> None:
    monkeypatch.setattr(io, "MAX_FILES", 4)
    (native_root / "native/a").mkdir()
    (native_root / "native/a/file.bin").write_bytes(b"nested")
    (native_root / "native/empty").mkdir()
    (native_root / "native/z.bin").write_bytes(b"last")
    inventory = store.cpu_native_inventory(native_root)
    assert [(entry.relative_name, entry.size, entry.sha256) for entry in inventory] == [
        ("native/a/file.bin", 6, hashlib.sha256(b"nested").hexdigest()),
        ("native/z.bin", 4, hashlib.sha256(b"last").hexdigest()),
    ]
    excess = native_root / "native/zz-excess"
    if excess_kind == "file":
        excess.write_bytes(b"must not read")
    else:
        (excess / "child").mkdir(parents=True)
    reader = io.Reader(native_root)
    events = observe_inventory(reader, monkeypatch)
    try:
        with pytest.raises(ValueError, match="native cumulative entry bound"):
            store._native_inventory(reader)
        assert not any(parts[:2] == ("native", "zz-excess") for _, parts in events)
        assert _open_artifact_descriptors(native_root) == {reader.fd: str(native_root)}
    finally:
        reader.close()
    assert _open_artifact_descriptors(native_root) == {}


@pytest.mark.parametrize("kind", ("file_symlink", "directory_symlink", "fifo"))
def test_native_rejects_nonregular_entries_without_following(
    native_root: Path, tmp_path: Path, kind: str
) -> None:
    entry = native_root / "native/unsafe"
    if kind == "fifo":
        os.mkfifo(entry)
    elif kind == "file_symlink":
        target = tmp_path / "outside.bin"
        target.write_bytes(b"outside")
        entry.symlink_to(target)
    else:
        target = tmp_path / "outside"
        target.mkdir()
        entry.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="native inventory requires regular files/directories"):
        store.cpu_native_inventory(native_root)
    assert _open_artifact_descriptors(native_root) == {}


def test_native_preserves_directory_depth_limit(native_root: Path) -> None:
    parent = native_root / "native"
    for _ in range(9):
        parent = parent / "child"
        parent.mkdir()
    assert store.cpu_native_inventory(native_root) == ()
    (parent / "child").mkdir()
    with pytest.raises(ValueError, match="native directory depth exceeded"):
        store.cpu_native_inventory(native_root)
    assert _open_artifact_descriptors(native_root) == {}


def test_native_preserves_per_directory_limit(
    native_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(io, "MAX_FILES", 4)
    for index in range(5):
        (native_root / "native" / str(index)).mkdir()
    with pytest.raises(ValueError, match="artifact directory file bound exceeded"):
        store.cpu_native_inventory(native_root)
    assert _open_artifact_descriptors(native_root) == {}


def test_native_preserves_regular_file_size_limit(
    native_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(io, "MAX_FILE_BYTES", 4)
    (native_root / "native/oversize.bin").write_bytes(b"12345")
    with pytest.raises(ValueError, match="artifact requires a bounded regular file"):
        store.cpu_native_inventory(native_root)
    assert _open_artifact_descriptors(native_root) == {}


def test_native_preserves_consumed_directory_identity(native_root: Path, tmp_path: Path) -> None:
    consumed = native_root / "native/consumed"
    consumed.mkdir()
    reader = io.Reader(native_root)
    try:
        assert store._native_inventory(reader) == ()
        consumed.rename(tmp_path / "displaced")
        consumed.mkdir()
        with pytest.raises(ValueError, match="artifact directory identity changed"):
            reader.recheck()
        assert _open_artifact_descriptors(native_root) == {reader.fd: str(native_root)}
    finally:
        reader.close()
    assert _open_artifact_descriptors(native_root) == {}
