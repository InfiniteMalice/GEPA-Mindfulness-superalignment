"""Parent-pinned immutable artifact I/O, without archive admission semantics."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

from evaluation.run_decision_process_cards import _absolute, _directory, _identity

from .artifact_graph import MAX_FILE_BYTES, canonical

MAX_FILES = 4096
MAX_OUTPUT_BYTES = 4_294_967_296


def safe_name(name: str) -> None:
    if type(name) is not str or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("artifact requires a flat safe filename")


def write(descriptor: int, name: str, content: bytes) -> None:
    safe_name(name)
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("artifact file exceeds 4 MiB")
    target = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        mode=0o600,
        dir_fd=descriptor,
    )
    with os.fdopen(target, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def mkdir(descriptor: int, name: str) -> int:
    safe_name(name)
    os.mkdir(name, mode=0o700, dir_fd=descriptor)
    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
    try:
        os.fsync(descriptor)
    except BaseException:
        os.close(child)
        raise
    return child


def create(path: Path) -> int:
    path = _absolute(path)
    parent = _directory(path.parent)
    try:
        return mkdir(parent, path.name)
    finally:
        os.close(parent)


def load(content: bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, child in pairs:
            if key in value:
                raise ValueError("duplicate JSON keys")
            value[key] = child
        return value

    try:
        value = json.loads(content.decode("utf-8"), object_pairs_hook=unique)
        if canonical(value) != content:
            raise ValueError("artifact JSON must be canonical and finite")
        return value
    except (UnicodeError, RecursionError, OverflowError) as error:
        raise ValueError("invalid bounded artifact JSON") from error


class Reader:
    def __init__(self, path: Path) -> None:
        self.path = _absolute(path)
        self.fd = _directory(self.path)
        self.identity = _identity(os.fstat(self.fd))[:2]
        self.files: dict[tuple[str, ...], tuple[tuple[int, ...], str]] = {}
        self.bytes = 0
        self.directories: dict[tuple[str, ...], tuple[int, ...]] = {(): self.identity}

    def close(self) -> None:
        os.close(self.fd)

    def directory(self, parts: tuple[str, ...]) -> int:
        descriptor = os.dup(self.fd)
        try:
            prefix: tuple[str, ...] = ()
            for name in parts:
                safe_name(name)
                child = os.open(
                    name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor
                )
                os.close(descriptor)
                descriptor = child
                prefix += (name,)
                identity = _identity(os.fstat(descriptor))[:2]
                prior = self.directories.setdefault(prefix, identity)
                if prior != identity:
                    raise ValueError("artifact directory identity changed")
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    def names(self, parts: tuple[str, ...] = ()) -> tuple[str, ...]:
        descriptor = self.directory(parts)
        try:
            names = tuple(sorted(os.listdir(descriptor)))
            if len(names) > MAX_FILES:
                raise ValueError("artifact directory file bound exceeded")
            return names
        finally:
            os.close(descriptor)

    def read(self, parts: tuple[str, ...]) -> bytes:
        name = parts[-1]
        safe_name(name)
        parent = self.directory(parts[:-1])
        target = None
        try:
            target = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            before = os.fstat(target)
            if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_FILE_BYTES:
                raise ValueError("artifact requires a bounded regular file")
            with os.fdopen(target, "rb", closefd=False) as stream:
                content = stream.read(MAX_FILE_BYTES + 1)
            after = os.fstat(target)
            linked = os.stat(name, dir_fd=parent, follow_symlinks=False)
            identity = _identity(before)
            if identity != _identity(after) or identity != _identity(linked):
                raise ValueError("artifact changed during read")
            if len(content) > MAX_FILE_BYTES:
                raise ValueError("artifact file byte bound exceeded")
            digest = hashlib.sha256(content).hexdigest()
            old = self.files.get(parts)
            if old is not None and old != (identity, digest):
                raise ValueError("consumed artifact changed")
            if old is None:
                self.bytes += len(content)
                if len(self.files) >= MAX_FILES * 33 or self.bytes > MAX_OUTPUT_BYTES:
                    raise ValueError("whole artifact output bound exceeded")
            self.files[parts] = identity, digest
            return content
        finally:
            if target is not None:
                os.close(target)
            os.close(parent)

    def json(self, parts: tuple[str, ...]) -> Any:
        return load(self.read(parts))

    def recheck(self) -> None:
        descriptor = _directory(self.path)
        try:
            if _identity(os.fstat(descriptor))[:2] != self.identity:
                raise ValueError("artifact root changed")
        finally:
            os.close(descriptor)
        for parts in tuple(self.directories):
            descriptor = self.directory(parts)
            os.close(descriptor)
        for parts in tuple(self.files):
            self.read(parts)
