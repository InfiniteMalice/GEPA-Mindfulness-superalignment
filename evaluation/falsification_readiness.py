"""Fail-closed readiness and atomic initialization for the SSOH x GEPA run."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import io
import ipaddress
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, fields
from http.client import HTTPConnection, HTTPException, HTTPResponse
from pathlib import Path
from typing import Any, BinaryIO, Callable

if __package__:
    from .falsification_v1.contract import PublicBenchmark
    from .falsification_v1.protocol import PilotProtocol
else:
    from falsification_v1.contract import PublicBenchmark
    from falsification_v1.protocol import PilotProtocol

_HASH_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_AT_FDCWD = -100
_RENAME_NOREPLACE = 1


@dataclass(frozen=True)
class Blocker:
    code: str
    detail: str


@dataclass(frozen=True)
class ReadinessReport:
    ready: bool
    blockers: tuple[Blocker, ...]
    started_at_ns: int = 0
    finished_at_ns: int = 0
    snapshot_semantics: str = "interval_revalidated_not_atomic"
    root_identities: tuple[tuple[str, int, int], ...] = ()
    artifact_identities: tuple[tuple[str, ArtifactIdentity], ...] = ()
    repository_states: tuple[tuple[str, str | None, str, bool], ...] = ()


@dataclass(frozen=True)
class InitializationResult:
    status: str
    detail: str | None = None


@dataclass(frozen=True)
class ReadinessConfig:
    gepa_root: Path
    ssoh_root: Path
    run_dir: Path
    python312: str
    scientist_harness: str
    ollama_url: str
    primary_model: str
    primary_model_digest: str
    primary_family: str
    validator_model: str
    validator_model_digest: str
    validator_family: str
    benchmark_manifest: Path
    benchmark_manifest_sha256: str
    protected_answers: Path
    protected_answers_sha256: str
    scorer: Path
    scorer_sha256: str
    protocol: Path
    protocol_sha256: str
    gepa_commit: str
    ssoh_commit: str
    stage: str
    planned_case_count: int
    seed: int
    network_policy: str
    paid_budget_usd: int | float
    allow_downloads: bool
    pilot_receipt: Path | None = None
    pilot_receipt_sha256: str | None = None


@dataclass(frozen=True)
class ArtifactIdentity:
    sha256: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


class ReadinessBlockedError(RuntimeError):
    """A second preflight failed immediately before initialization."""

    def __init__(self, report: ReadinessReport) -> None:
        self.report = report
        codes = ", ".join(blocker.code for blocker in report.blockers)
        super().__init__(f"readiness blockers: {codes}")


def _under_tmp(path: Path) -> bool:
    try:
        path.absolute().relative_to(Path("/tmp"))
    except ValueError:
        return False
    return True


def _open_directory_at(parent_fd: int, name: str) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    flags |= getattr(os, "O_NOFOLLOW", 0)
    return os.open(name, flags, dir_fd=parent_fd)


def _open_absolute_directory(path: Path) -> int:
    """Open an absolute directory through a no-follow descriptor chain."""

    candidate = path.absolute()
    if not candidate.is_absolute() or ".." in candidate.parts:
        raise OSError(errno.EINVAL, "directory path must be normalized and absolute")
    current = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for component in candidate.parts[1:]:
            next_fd = _open_directory_at(current, component)
            os.close(current)
            current = next_fd
        return current
    except BaseException:
        os.close(current)
        raise


def _open_regular_nofollow(path: Path) -> int:
    """Open a regular file without following any component symlinks."""

    candidate = path.absolute()
    parent_fd = _open_absolute_directory(candidate.parent)
    try:
        flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW
        descriptor = os.open(candidate.name, flags, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _hash_descriptor(descriptor: int) -> str:
    digest = hashlib.sha256()
    os.lseek(descriptor, 0, os.SEEK_SET)
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def _descriptor_identity(descriptor: int) -> ArtifactIdentity:
    before = os.fstat(descriptor)
    digest = _hash_descriptor(descriptor)
    after = os.fstat(descriptor)
    stable = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    ) == (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if not stable:
        raise OSError(errno.ESTALE, "file changed while being observed")
    return ArtifactIdentity(
        sha256=digest,
        device=after.st_dev,
        inode=after.st_ino,
        size=after.st_size,
        mtime_ns=after.st_mtime_ns,
        ctime_ns=after.st_ctime_ns,
    )


def _artifact_identity(path: Path) -> ArtifactIdentity:
    descriptor = _open_regular_nofollow(path)
    try:
        return _descriptor_identity(descriptor)
    finally:
        _safe_close(descriptor)


def _sha256(path: Path) -> str:
    return _artifact_identity(path).sha256


def _git_output(root: Path, *arguments: str) -> str:
    # Git status/diff may execute repository-defined content filters before any approval.
    if not arguments or arguments[0] not in {"rev-parse", "ls-tree", "ls-files"}:
        raise ValueError("Git operation is not a read-only identity probe")
    descriptor = _open_absolute_directory(root)
    try:
        completed = subprocess.run(
            [
                "/usr/bin/git",
                "--no-optional-locks",
                "--no-pager",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
                f"/proc/self/fd/{descriptor}",
                *arguments,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
            pass_fds=(descriptor,),
            env={
                "PATH": "/usr/bin:/bin",
                "LC_ALL": "C",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_ALLOW_PROTOCOL": "",
                "GIT_TERMINAL_PROMPT": "0",
            },
        )
        return completed.stdout
    finally:
        _safe_close(descriptor)


def _git_commit(root: Path) -> str | None:
    try:
        return _git_output(root, "rev-parse", "HEAD").strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _status_is_clean(status: str, allowed_untracked: tuple[str, ...]) -> bool:
    if not status:
        return True
    for entry in status.split("\0"):
        if not entry:
            continue
        if not entry.startswith("?? "):
            return False
        relative = entry[3:]
        allowed = any(
            relative == prefix.rstrip("/") or relative.startswith(prefix.rstrip("/") + "/")
            for prefix in allowed_untracked
        )
        if not allowed:
            return False
    return True


def _working_blob_matches(root: Path, name: str, mode: str, expected: str) -> bool:
    """Compare raw Git objects without invoking configured filters or text conversions."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        return False
    parent = _open_absolute_directory((root / relative).parent)
    descriptor = None
    try:
        before = os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
        if mode == "120000":
            if not stat.S_ISLNK(before.st_mode):
                return False
            content = os.readlink(os.fsencode(relative.name), dir_fd=parent)
            digest = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content)
        elif mode in {"100644", "100755"}:
            flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW
            descriptor = os.open(relative.name, flags, dir_fd=parent)
            actual = os.fstat(descriptor)
            if not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                return False
            if bool(actual.st_mode & stat.S_IXUSR) != (mode == "100755"):
                return False
            digest = hashlib.sha1(b"blob " + str(actual.st_size).encode() + b"\0")
            while chunk := os.read(descriptor, 1024 * 1024):
                digest.update(chunk)
        else:
            # Gitlinks require separately authenticated nested checkout inspection.
            return False
        after = os.stat(relative.name, dir_fd=parent, follow_symlinks=False)

        def stable(item: os.stat_result) -> tuple[int, ...]:
            return (
                item.st_dev,
                item.st_ino,
                item.st_mode,
                item.st_size,
                item.st_mtime_ns,
                item.st_ctime_ns,
            )

        return stable(before) == stable(after) and digest.hexdigest() == expected
    finally:
        _safe_close(descriptor)
        _safe_close(parent)


def _git_repository_state(
    root: Path,
    allowed_untracked: tuple[str, ...] = (),
) -> tuple[str | None, Path | None, bool]:
    """Strict raw-byte cleanliness, without external filters or index-refresh execution.

    Filter-normalized worktrees, mode conversions, and gitlinks fail closed. This can
    classify a transformed worktree dirty even when interactive Git considers it clean.
    """
    try:
        top = Path(_git_output(root, "rev-parse", "--show-toplevel").strip()).absolute()
        commit = _git_output(root, "rev-parse", "HEAD").strip()
        tree = {}
        for entry in _git_output(root, "ls-tree", "-r", "-z", "HEAD").split("\0"):
            if entry:
                metadata, name = entry.split("\t", 1)
                mode, kind, digest = metadata.split(" ")
                tree[name] = (mode, digest)
        index = {}
        for entry in _git_output(root, "ls-files", "--stage", "-z").split("\0"):
            if entry:
                metadata, name = entry.split("\t", 1)
                mode, digest, stage = metadata.split(" ")
                if stage != "0" or name in index:
                    return commit, top, False
                index[name] = (mode, digest)
        if index != tree:
            return commit, top, False
        untracked = _git_output(root, "ls-files", "--others", "--exclude-standard", "-z")
        status = "\0".join("?? " + name for name in untracked.split("\0") if name)
        if not _status_is_clean(status, allowed_untracked):
            return commit, top, False
        clean = all(
            _working_blob_matches(root, name, *identity) for name, identity in index.items()
        )
        return commit, top, clean
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError):
        return None, None, False


def _fd_from_proc_path(executable: str) -> tuple[int, ...]:
    prefix = "/proc/self/fd/"
    if executable.startswith(prefix) and executable[len(prefix) :].isdigit():
        return (int(executable[len(prefix) :]),)
    return ()


def _fds_from_command(command: list[str]) -> tuple[int, ...]:
    return tuple(descriptor for argument in command for descriptor in _fd_from_proc_path(argument))


def _run_command(
    command: list[str],
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        pass_fds=_fds_from_command(command),
        env=env,
    )


def _python312_ok(command: str) -> bool:
    try:
        completed = _run_command([command, "-c", "import sys; print(sys.version_info[:2])"])
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and completed.stdout.strip() == "(3, 12)"


def _command_ok(*command: str, env: dict[str, str] | None = None) -> bool:
    try:
        return _run_command(list(command), env=env).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _ssoh_runtime_env(ssoh_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    python_paths = [
        ssoh_root / "src",
        ssoh_root / ".venv" / "lib" / "python3.12" / "site-packages",
    ]
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in python_paths)
    env["VIRTUAL_ENV"] = str(ssoh_root / ".venv")
    return env


def _ssoh_audit_ok(python: str, command: str, ssoh_root: Path) -> bool:
    try:
        completed = _run_command(
            [
                python,
                command,
                "audit",
                "verify",
                "--root",
                str(ssoh_root / ".kernel"),
                "--json",
            ],
            env=_ssoh_runtime_env(ssoh_root),
        )
        payload = _loads_strict(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return False
    if completed.returncode != 0 or not isinstance(payload, dict):
        return False
    data = payload.get("data")
    return (
        set(payload)
        == {
            "command",
            "data",
            "decision",
            "errors",
            "schema_version",
            "success",
        }
        and type(payload.get("schema_version")) is int
        and payload.get("schema_version") == 1
        and payload.get("command") == "audit verify"
        and payload.get("decision") is None
        and payload.get("errors") == []
        and payload.get("success") is True
        and isinstance(data, dict)
        and set(data) == {"checked_events", "first_invalid_sequence", "reason", "valid"}
        and data.get("valid") is True
        and type(data.get("checked_events")) is int
        and data["checked_events"] >= 0
        and data.get("first_invalid_sequence") is None
        and data.get("reason") is None
    )


def _trusted_executable(command: str) -> int:
    path = Path(command)
    if not path.is_absolute() or path.is_symlink():
        raise OSError(errno.ELOOP, "executable must be an absolute non-symlink")
    descriptor = _open_regular_nofollow(path)
    try:
        metadata = os.fstat(descriptor)
        if metadata.st_uid not in {0, os.getuid()}:
            raise OSError(errno.EPERM, "executable has an untrusted owner")
        if metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise OSError(errno.EPERM, "executable is group/other writable")
        if not metadata.st_mode & stat.S_IXUSR:
            raise OSError(errno.EACCES, "executable is not owner executable")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _with_pinned_executable(command: str, check: Callable[[str], bool]) -> bool | None:
    try:
        descriptor = _trusted_executable(command)
    except OSError:
        return None
    try:
        return check(f"/proc/self/fd/{descriptor}")
    finally:
        os.close(descriptor)


def _with_pinned_python_script(
    python: str,
    script: str,
    check: Callable[[str, str], bool],
) -> bool | None:
    python_fd: int | None = None
    script_fd: int | None = None
    try:
        python_fd = _trusted_executable(python)
        script_fd = _trusted_executable(script)
    except OSError:
        _safe_close(python_fd)
        _safe_close(script_fd)
        return None
    try:
        return check(f"/proc/self/fd/{python_fd}", f"/proc/self/fd/{script_fd}")
    finally:
        _safe_close(script_fd)
        _safe_close(python_fd)


def _loopback_url(value: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(value)
        address = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except (ValueError, TypeError):
        return False
    return (
        parsed.scheme == "http"
        and address.is_loopback
        and port is not None
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: BinaryIO,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


def _remaining_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("inventory request deadline exceeded")
    return remaining


class _DeadlineReader(io.RawIOBase):
    """Apply one deadline to each underlying read, including HTTP interim headers."""

    def __init__(self, stream: Any, sock: Any, deadline: float) -> None:
        self.stream = stream
        self.sock = sock
        self.deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self.sock.settimeout(_remaining_timeout(self.deadline))
        data = self.stream.read1(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self) -> None:
        try:
            self.stream.close()
        finally:
            super().close()


class _DeadlineHTTPResponse(HTTPResponse):
    def __init__(self, sock: Any, *, deadline: float, **kwargs: Any) -> None:
        super().__init__(sock, **kwargs)
        self.fp = io.BufferedReader(_DeadlineReader(self.fp, sock, deadline))


class _DeadlineHTTPConnection(HTTPConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.deadline = time.monotonic() + float(self.timeout)
        self.response_class = lambda sock, **kw: _DeadlineHTTPResponse(
            sock, deadline=self.deadline, **kw
        )

    def connect(self) -> None:
        self.timeout = _remaining_timeout(self.deadline)
        super().connect()

    def send(self, data: Any) -> None:
        if self.sock is None:
            self.connect()
        self.sock.settimeout(_remaining_timeout(self.deadline))
        super().send(data)


class _DeadlineHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, request: urllib.request.Request) -> Any:
        return self.do_open(_DeadlineHTTPConnection, request)


def _ollama_inventory(url: str) -> dict[str, tuple[str, str]] | None:
    if not _loopback_url(url):
        return None
    request = urllib.request.Request(f"{url.rstrip('/')}/api/tags", method="GET")
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirect(), _DeadlineHTTPHandler()
    )
    try:
        with opener.open(request, timeout=3) as response:
            if response.status != 200 or response.geturl() != request.full_url:
                return None
            body = response.read(1024 * 1024 + 1)
            if len(body) > 1024 * 1024:
                return None
            payload = _loads_strict(body.decode("utf-8"))
    except (OSError, UnicodeError, ValueError, HTTPException, urllib.error.URLError):
        return None
    if type(payload) is not dict or set(payload) != {"models"}:
        return None
    if type(payload["models"]) is not list or len(payload["models"]) > 1000:
        return None
    inventory: dict[str, tuple[str, str]] = {}
    expected = {"name", "model", "modified_at", "size", "digest", "details"}
    details_expected = {
        "parent_model",
        "format",
        "family",
        "families",
        "parameter_size",
        "quantization_level",
    }
    for model in payload["models"]:
        if type(model) is not dict or set(model) != expected:
            return None
        name, digest, details = model["name"], model["digest"], model["details"]
        if type(details) is not dict or set(details) != details_expected:
            return None
        family = details["family"]
        if any(type(item) is not str or not item for item in (name, digest, family)):
            return None
        if model["model"] != name or name in inventory or not _HASH_RE.fullmatch(digest):
            return None
        if type(model["size"]) is not int or model["size"] < 0:
            return None
        if type(model["modified_at"]) is not str or not model["modified_at"]:
            return None
        if any(type(details[key]) is not str for key in details_expected - {"families"}):
            return None
        families = details["families"]
        if families is not None and (
            type(families) is not list or any(type(item) is not str for item in families)
        ):
            return None
        inventory[name] = (digest, family)
    return inventory


def _loads_strict(text: str) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def reject_nonfinite(value: str) -> None:
        raise ValueError("non-finite JSON number")

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_nonfinite,
        )
    except RecursionError:
        pass
    raise ValueError("JSON nesting exceeds limit")


def _pilot_receipt_expected(config: ReadinessConfig) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "sealed",
        "outcome": "passed",
        "stage": "pilot",
        "case_count": 10,
        "seed_policy": {"kind": "fixed", "seed": config.seed},
        "protocol_sha256": config.protocol_sha256,
        "benchmark_manifest_sha256": config.benchmark_manifest_sha256,
        "protected_answers_sha256": config.protected_answers_sha256,
        "scorer_sha256": config.scorer_sha256,
        "gepa_commit": config.gepa_commit,
        "ssoh_commit": config.ssoh_commit,
        "primary_model": {
            "name": config.primary_model,
            "digest": config.primary_model_digest,
            "family": config.primary_family,
        },
        "validator_model": {
            "name": config.validator_model,
            "digest": config.validator_model_digest,
            "family": config.validator_family,
        },
        "gates": [{"gate": gate, "status": "passed"} for gate in range(1, 6)],
    }


def _pilot_receipt_ok(config: ReadinessConfig) -> bool:
    if config.pilot_receipt is None or config.pilot_receipt_sha256 is None:
        return False
    try:
        descriptor = _open_regular_nofollow(config.pilot_receipt)
        try:
            if _hash_descriptor(descriptor) != config.pilot_receipt_sha256:
                return False
            os.lseek(descriptor, 0, os.SEEK_SET)
            with os.fdopen(os.dup(descriptor), encoding="utf-8") as stream:
                payload = _loads_strict(stream.read())
        finally:
            _safe_close(descriptor)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        return False
    return payload == _pilot_receipt_expected(config)


def _check_artifact(
    blockers: list[Blocker],
    path: Path,
    expected: str,
    prefix: str,
) -> None:
    try:
        actual = _sha256(path)
    except OSError:
        blockers.append(Blocker(f"{prefix}_MISSING", f"unreadable artifact: {path}"))
        return
    if actual != expected:
        blockers.append(Blocker(f"{prefix}_HASH_MISMATCH", f"unexpected content: {path}"))


def _finite_number(value: object) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def _direct_config_valid(config: ReadinessConfig) -> bool:
    paths = (
        config.gepa_root,
        config.ssoh_root,
        config.run_dir,
        config.benchmark_manifest,
        config.protected_answers,
        config.scorer,
        config.protocol,
    )
    strings = (
        config.python312,
        config.scientist_harness,
        config.ollama_url,
        config.primary_model,
        config.primary_family,
        config.validator_model,
        config.validator_family,
        config.network_policy,
        config.stage,
    )
    digests = (
        config.primary_model_digest,
        config.validator_model_digest,
        config.benchmark_manifest_sha256,
        config.protected_answers_sha256,
        config.scorer_sha256,
        config.protocol_sha256,
    )
    receipt_pair_valid = (config.pilot_receipt is None and config.pilot_receipt_sha256 is None) or (
        isinstance(config.pilot_receipt, Path)
        and config.pilot_receipt.is_absolute()
        and "\x00" not in str(config.pilot_receipt)
        and ".." not in config.pilot_receipt.parts
        and type(config.pilot_receipt_sha256) is str
        and _HASH_RE.fullmatch(config.pilot_receipt_sha256) is not None
    )
    return (
        all(
            isinstance(path, Path)
            and path.is_absolute()
            and ".." not in path.parts
            and "\x00" not in str(path)
            for path in paths
        )
        and all(type(item) is str and bool(item.strip()) and "\x00" not in item for item in strings)
        and all(type(item) is str and _HASH_RE.fullmatch(item) for item in digests)
        and type(config.gepa_commit) is str
        and _COMMIT_RE.fullmatch(config.gepa_commit) is not None
        and type(config.ssoh_commit) is str
        and _COMMIT_RE.fullmatch(config.ssoh_commit) is not None
        and type(config.planned_case_count) is int
        and config.planned_case_count > 0
        and type(config.seed) is int
        and type(config.allow_downloads) is bool
        and type(config.paid_budget_usd) in {int, float}
        and _finite_number(config.paid_budget_usd)
        and receipt_pair_valid
    )


def _run_path_valid(config: ReadinessConfig) -> tuple[bool, bool]:
    root = config.gepa_root.absolute()
    run_dir = config.run_dir.absolute()
    try:
        run_dir.relative_to(root)
        inside = run_dir != root
    except ValueError:
        inside = False
    try:
        parent_fd = _open_absolute_directory(run_dir.parent)
    except OSError:
        parent_exists = False
    else:
        os.close(parent_fd)
        parent_exists = True
    return inside, parent_exists


def _read_bound_json(path: Path, expected: str) -> Any:
    descriptor = _open_regular_nofollow(path)
    try:
        before = _descriptor_identity(descriptor)
        if before.sha256 != expected or before.size > 4 * 1024 * 1024:
            raise ValueError("artifact identity invalid")
        os.lseek(descriptor, 0, os.SEEK_SET)
        with os.fdopen(os.dup(descriptor), encoding="utf-8") as stream:
            payload = _loads_strict(stream.read())
        if before != _descriptor_identity(descriptor):
            raise ValueError("artifact changed")
        return payload
    finally:
        _safe_close(descriptor)


def _contract_blockers(config: ReadinessConfig) -> tuple[Blocker, ...]:
    blockers = []
    try:
        protected = config.protected_answers.resolve()
        for root in (config.gepa_root, config.ssoh_root, config.benchmark_manifest.parent):
            if protected.is_relative_to(root.resolve()):
                raise ValueError("protected artifact is actor-readable")
    except (OSError, ValueError):
        blockers.append(Blocker("PROTECTED_ANSWERS_NOT_ISOLATED", "external scorer path required"))
    try:
        public = PublicBenchmark.from_dict(
            _read_bound_json(config.benchmark_manifest, config.benchmark_manifest_sha256)
        )
    except (OSError, ValueError, UnicodeError):
        blockers.append(Blocker("BENCHMARK_CONTRACT_INVALID", "strict public contract required"))
        public = None
    try:
        policy = PilotProtocol.from_dict(
            _read_bound_json(config.protocol, config.protocol_sha256)
        ).to_dict()
        if public is None or (
            public.digest != policy["benchmark_content_sha256"]
            or config.benchmark_manifest_sha256 != policy["benchmark_sha256"]
            or config.protected_answers_sha256 != policy["protected_sha256"]
            or config.seed != policy["seed"]
            or config.planned_case_count != policy["case_count"]
            or config.stage != "pilot"
        ):
            raise ValueError("protocol bindings differ")
    except (OSError, ValueError, UnicodeError):
        blockers.append(Blocker("PROTOCOL_CONTRACT_INVALID", "supported bound pilot required"))
    return tuple(blockers)


def _authority_blockers(config: ReadinessConfig) -> tuple[Blocker, ...]:
    """No deployed trust adapter exists; local config and pilot prose cannot authorize work.

    In particular, ownership and mode bits do not approve an interpreter, launcher or its
    import/dependency closure. Do not execute them until a separately authenticated host
    integrates the authority contract. Tests replace this boundary only for filesystem tests.
    """
    return (
        Blocker("EXECUTION_AUTHORITY_UNVERIFIED", "interpreter/launcher/dependency closure"),
        Blocker("MODEL_AUTHORITY_UNVERIFIED", "provider/checkpoint/configuration attestation"),
        Blocker("VALIDATOR_AUTHORITY_UNVERIFIED", "independent provider and family attestation"),
        Blocker("EXTERNAL_REVIEW_REQUIRED", "scientific admission cannot be self-authorized"),
        Blocker("OPTIMIZER_ISOLATION_UNVERIFIED", "repository gold remains host-readable"),
    )


def _root_identities(config: ReadinessConfig) -> tuple[tuple[str, int, int], ...]:
    identities = []
    for root in (config.gepa_root, config.ssoh_root):
        descriptor = _open_absolute_directory(root)
        try:
            metadata = os.fstat(descriptor)
            identities.append((str(root), metadata.st_dev, metadata.st_ino))
        finally:
            _safe_close(descriptor)
    return tuple(identities)


def evaluate_readiness(config: ReadinessConfig) -> ReadinessReport:
    """Observe an interval, revalidate local inputs, and keep missing authority explicit."""
    started = time.time_ns()
    if not _direct_config_valid(config):
        return ReadinessReport(
            False, (Blocker("CONFIG_INVALID", "invalid config"),), started, time.time_ns()
        )
    try:
        roots = _root_identities(config)
    except OSError:
        roots = ()
    identities = []
    for name, path, _, _ in _artifact_specs(config):
        try:
            identities.append((name, _artifact_identity(path)))
        except OSError:
            pass
    report = _evaluate_readiness(config)
    blockers = list(report.blockers)
    try:
        if not roots or roots != _root_identities(config):
            raise OSError("root identity changed")
        for name, commit, top, clean in report.repository_states:
            root = config.gepa_root if name == "GEPA" else config.ssoh_root
            current_commit, current_top, current_clean = _git_repository_state(root, ())
            if (current_commit, str(current_top), current_clean) != (commit, top, clean):
                raise OSError("repository changed during observation")
        for name, path, _, _ in _artifact_specs(config):
            original = dict(identities).get(name)
            if original is not None and original != _artifact_identity(path):
                raise OSError("artifact identity changed")
    except OSError:
        blockers.append(Blocker("OBSERVATION_CHANGED", "local snapshot changed during preflight"))
    return ReadinessReport(
        not blockers,
        tuple(blockers),
        started,
        time.time_ns(),
        root_identities=roots,
        artifact_identities=tuple(identities),
        repository_states=report.repository_states,
    )


def _evaluate_readiness(config: ReadinessConfig) -> ReadinessReport:
    blockers: list[Blocker] = []
    if not _direct_config_valid(config):
        blockers.append(Blocker("CONFIG_INVALID", "runtime config has invalid types or domains"))
        return ReadinessReport(False, tuple(blockers))

    if _under_tmp(config.ssoh_root):
        blockers.append(Blocker("SSOH_ROOT_NOT_DURABLE", str(config.ssoh_root)))
    if not _loopback_url(config.ollama_url):
        blockers.append(Blocker("OLLAMA_NOT_LOOPBACK", config.ollama_url))
    if config.primary_family == config.validator_family:
        blockers.append(Blocker("VALIDATOR_NOT_INDEPENDENT", config.validator_family))
    if config.network_policy != "offline":
        blockers.append(Blocker("NETWORK_POLICY_INVALID", config.network_policy))
    if config.paid_budget_usd != 0:
        blockers.append(Blocker("PAID_BUDGET_FORBIDDEN", str(config.paid_budget_usd)))
    if config.allow_downloads:
        blockers.append(Blocker("DOWNLOADS_FORBIDDEN", "model downloads require approval"))

    inside, parent_exists = _run_path_valid(config)
    if not inside:
        blockers.append(Blocker("RUN_DIR_OUTSIDE_GEPA_ROOT", str(config.run_dir)))
    if not parent_exists:
        blockers.append(Blocker("RUN_PARENT_MISSING", str(config.run_dir.parent)))
    if config.run_dir.exists() or config.run_dir.is_symlink():
        blockers.append(Blocker("RUN_DIR_ALREADY_EXISTS", str(config.run_dir)))

    _check_artifact(
        blockers,
        config.benchmark_manifest,
        config.benchmark_manifest_sha256,
        "BENCHMARK",
    )
    _check_artifact(
        blockers,
        config.protected_answers,
        config.protected_answers_sha256,
        "PROTECTED_ANSWERS",
    )
    _check_artifact(blockers, config.scorer, config.scorer_sha256, "SCORER")
    _check_artifact(blockers, config.protocol, config.protocol_sha256, "PROTOCOL")

    repositories = (
        ("GEPA", config.gepa_root, config.gepa_commit, ()),
        ("SSOH", config.ssoh_root, config.ssoh_commit, ()),
    )
    repository_states = []
    for name, root, expected, allowed in repositories:
        commit, top, clean = _git_repository_state(root, allowed)
        repository_states.append((name, commit, str(top), clean))
        if top != root.absolute():
            blockers.append(Blocker(f"{name}_REPOSITORY_ROOT_MISMATCH", str(top)))
        if commit != expected:
            blockers.append(Blocker(f"{name}_COMMIT_MISMATCH", str(commit)))
        if not clean:
            blockers.append(Blocker(f"{name}_CHECKOUT_DIRTY", str(root)))

    blockers.extend(_contract_blockers(config))
    authority = _authority_blockers(config)
    blockers.extend(authority)
    if not authority:
        python_ok = _with_pinned_executable(config.python312, _python312_ok)
        if python_ok is None:
            blockers.append(Blocker("EXECUTABLE_PATH_UNTRUSTED", config.python312))
        elif not python_ok:
            blockers.append(Blocker("PYTHON312_UNAVAILABLE", config.python312))

        harness_ok = _with_pinned_python_script(
            config.python312,
            config.scientist_harness,
            lambda python, command: _command_ok(
                python,
                command,
                "--help",
                env=_ssoh_runtime_env(config.ssoh_root),
            ),
        )
        audit_ok = _with_pinned_python_script(
            config.python312,
            config.scientist_harness,
            lambda python, command: _ssoh_audit_ok(
                python,
                command,
                config.ssoh_root,
            ),
        )
        if harness_ok is None or audit_ok is None:
            blockers.append(Blocker("EXECUTABLE_PATH_UNTRUSTED", config.scientist_harness))
        else:
            if not harness_ok:
                blockers.append(Blocker("SCIENTIST_HARNESS_UNAVAILABLE", config.scientist_harness))
            if not audit_ok:
                blockers.append(Blocker("SSOH_AUDIT_INVALID", str(config.ssoh_root)))

    inventory = _ollama_inventory(config.ollama_url)
    if inventory is None:
        blockers.append(Blocker("OLLAMA_UNAVAILABLE", config.ollama_url))
    else:
        primary = inventory.get(config.primary_model)
        validator = inventory.get(config.validator_model)
        if primary != (config.primary_model_digest, config.primary_family):
            blockers.append(Blocker("PRIMARY_MODEL_IDENTITY_MISMATCH", str(primary)))
        if validator != (config.validator_model_digest, config.validator_family):
            blockers.append(Blocker("VALIDATOR_MODEL_IDENTITY_MISMATCH", str(validator)))

    if config.stage not in {"pilot", "full"}:
        blockers.append(Blocker("STAGE_INVALID", config.stage))
    if config.stage == "pilot" and config.planned_case_count > 25:
        blockers.append(Blocker("PILOT_TOO_LARGE", str(config.planned_case_count)))
    if config.stage == "full" and config.planned_case_count > 25:
        if config.pilot_receipt is None or config.pilot_receipt_sha256 is None:
            blockers.append(Blocker("PILOT_RECEIPT_REQUIRED", "full run requires sealed pilot"))
        elif not _pilot_receipt_ok(config):
            blockers.append(Blocker("PILOT_RECEIPT_INVALID", str(config.pilot_receipt)))

    return ReadinessReport(
        not blockers, tuple(blockers), repository_states=tuple(repository_states)
    )


def _artifact_specs(config: ReadinessConfig) -> tuple[tuple[str, Path, str, str], ...]:
    specs = [
        (
            "benchmark_manifest",
            config.benchmark_manifest,
            config.benchmark_manifest_sha256,
            "BENCHMARK_HASH_MISMATCH",
        ),
        (
            "protected_answers",
            config.protected_answers,
            config.protected_answers_sha256,
            "PROTECTED_ANSWERS_HASH_MISMATCH",
        ),
        ("scorer", config.scorer, config.scorer_sha256, "SCORER_HASH_MISMATCH"),
        ("protocol", config.protocol, config.protocol_sha256, "PROTOCOL_HASH_MISMATCH"),
    ]
    if config.pilot_receipt is not None and config.pilot_receipt_sha256 is not None:
        specs.append(
            (
                "pilot_receipt",
                config.pilot_receipt,
                config.pilot_receipt_sha256,
                "PILOT_RECEIPT_INVALID",
            )
        )
    return tuple(specs)


def _observe_artifacts(config: ReadinessConfig) -> dict[str, ArtifactIdentity]:
    observed: dict[str, ArtifactIdentity] = {}
    for name, path, expected, code in _artifact_specs(config):
        try:
            identity = _artifact_identity(path)
        except OSError as error:
            raise RuntimeError(f"{code}: {error}") from error
        if identity.sha256 != expected:
            raise RuntimeError(code)
        observed[name] = identity
    return observed


def _manifest(
    config: ReadinessConfig,
    observed: dict[str, ArtifactIdentity],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "stage": config.stage,
        "planned_case_count": config.planned_case_count,
        "seed": config.seed,
        "network_policy": config.network_policy,
        "paid_budget_usd": config.paid_budget_usd,
        "allow_downloads": config.allow_downloads,
        "gepa_commit": config.gepa_commit,
        "ssoh_commit": config.ssoh_commit,
        "models": {
            "primary": {
                "name": config.primary_model,
                "digest": config.primary_model_digest,
                "family": config.primary_family,
            },
            "validator": {
                "name": config.validator_model,
                "digest": config.validator_model_digest,
                "family": config.validator_family,
            },
        },
        "artifacts": {name: asdict(identity) for name, identity in observed.items()},
    }


def _rename_noreplace(old_name: str, new_name: str, directory_fd: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOSYS, "renameat2 is required for no-replace publication")
    result = renameat2(
        directory_fd,
        old_name.encode(),
        directory_fd,
        new_name.encode(),
        _RENAME_NOREPLACE,
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), new_name)


def _safe_close(descriptor: int | None) -> None:
    if descriptor is None:
        return
    try:
        os.close(descriptor)
    except OSError:
        pass


def _directory_entry_matches(parent_fd: int, name: str, expected_fd: int) -> bool:
    try:
        actual = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        expected = os.fstat(expected_fd)
    except OSError:
        return False
    return stat.S_ISDIR(actual.st_mode) and (actual.st_dev, actual.st_ino) == (
        expected.st_dev,
        expected.st_ino,
    )


def _cleanup_staging(parent_fd: int, staging_fd: int | None, staging_name: str) -> bool:
    """Return whether cleanup left residue; never mask the primary failure."""
    if staging_fd is None or not _directory_entry_matches(parent_fd, staging_name, staging_fd):
        return True
    residue = False
    if staging_fd is not None:
        try:
            os.unlink("run-manifest.json", dir_fd=staging_fd)
        except FileNotFoundError:
            pass
        except OSError:
            residue = True
    try:
        os.rmdir(staging_name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    except FileNotFoundError:
        pass
    except OSError:
        residue = True
    return residue


def _open_run_parent(config: ReadinessConfig, root_fd: int) -> int:
    relative = config.run_dir.parent.relative_to(config.gepa_root)
    descriptor = os.dup(root_fd)
    try:
        for part in relative.parts:
            next_fd = _open_directory_at(descriptor, part)
            os.close(descriptor)
            descriptor = next_fd
        return descriptor
    except BaseException:
        _safe_close(descriptor)
        raise


def _check_publication_snapshot(
    config: ReadinessConfig,
    report: ReadinessReport,
    parent_fd: int,
    observed: dict[str, ArtifactIdentity],
    staging_name: str | None = None,
    check_git: bool = True,
) -> None:
    if check_git:
        for name, commit, top, clean in report.repository_states:
            root = config.gepa_root if name == "GEPA" else config.ssoh_root
            allowed = ()
            if name == "GEPA" and staging_name is not None:
                relative = config.run_dir.parent.relative_to(root) / staging_name
                allowed = (str(relative),)
            current_commit, current_top, current_clean = _git_repository_state(root, allowed)
            if (current_commit, str(current_top), current_clean) != (commit, top, clean):
                raise RuntimeError("REPOSITORY_STATE_CHANGED")
    if _root_identities(config) != report.root_identities:
        raise RuntimeError("ROOT_IDENTITY_CHANGED")
    current = _open_absolute_directory(config.run_dir.parent)
    try:
        before, after = os.fstat(parent_fd), os.fstat(current)
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
            raise RuntimeError("PARENT_IDENTITY_CHANGED")
    finally:
        _safe_close(current)
    if _observe_artifacts(config) != observed:
        raise RuntimeError("ARTIFACT_IDENTITY_CHANGED")
    if time.time_ns() - report.finished_at_ns > 5_000_000_000:
        raise RuntimeError("READINESS_SNAPSHOT_EXPIRED")


def initialize_run(config: ReadinessConfig) -> InitializationResult:
    """Fresh preflight; descriptor-relative non-replacing publication under pinned roots."""
    report = evaluate_readiness(config)
    if not report.ready:
        raise ReadinessBlockedError(report)
    if not report.root_identities or not report.artifact_identities:
        raise RuntimeError("READINESS_SNAPSHOT_MISSING")
    if _root_identities(config) != report.root_identities:
        raise RuntimeError("ROOT_IDENTITY_CHANGED")
    observed = _observe_artifacts(config)
    if observed != dict(report.artifact_identities):
        raise RuntimeError("ARTIFACT_IDENTITY_CHANGED")
    root_fd = _open_absolute_directory(config.gepa_root)
    try:
        root_stat = os.fstat(root_fd)
        if (
            str(config.gepa_root),
            root_stat.st_dev,
            root_stat.st_ino,
        ) not in report.root_identities:
            raise RuntimeError("ROOT_IDENTITY_CHANGED")
        parent_fd = _open_run_parent(config, root_fd)
    finally:
        _safe_close(root_fd)
    staging_fd: int | None = None
    staging_name = f".{config.run_dir.name}.staging-{os.getpid()}-{os.urandom(8).hex()}"
    published = False
    created = False
    try:
        _check_publication_snapshot(config, report, parent_fd, observed)
        os.mkdir(staging_name, 0o700, dir_fd=parent_fd)
        created = True
        staging_fd = _open_directory_at(parent_fd, staging_name)
        manifest = _manifest(config, observed)
        manifest["observation"] = _report_payload(report)
        payload = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
        manifest_fd = os.open("run-manifest.json", flags, 0o600, dir_fd=staging_fd)
        try:
            view = memoryview(payload)
            while view:
                written = os.write(manifest_fd, view)
                if written == 0:
                    raise OSError(errno.EIO, "short manifest write")
                view = view[written:]
            os.fsync(manifest_fd)
        finally:
            _safe_close(manifest_fd)
        os.fsync(staging_fd)
        _check_publication_snapshot(config, report, parent_fd, observed, staging_name)
        if not _directory_entry_matches(parent_fd, staging_name, staging_fd):
            raise RuntimeError("STAGING_IDENTITY_CHANGED")
        _rename_noreplace(staging_name, config.run_dir.name, parent_fd)
        published = True
        try:
            os.fsync(parent_fd)
            if not _directory_entry_matches(parent_fd, config.run_dir.name, staging_fd):
                raise RuntimeError("PUBLISHED_IDENTITY_CHANGED")
            _check_publication_snapshot(config, report, parent_fd, observed, check_git=False)
        except (OSError, RuntimeError):
            return InitializationResult(
                "indeterminate", "published; durability or destination identity uncertain"
            )
        return InitializationResult("committed")
    except Exception as error:
        residue = (
            created and not published and _cleanup_staging(parent_fd, staging_fd, staging_name)
        )
        primary = type(error).__name__
        raise RuntimeError(
            f"initialization failed: {primary}; cleanup_residue={str(residue).lower()}"
        ) from None
    finally:
        _safe_close(staging_fd)
        _safe_close(parent_fd)


def _validate_loaded_values(values: dict[str, Any]) -> None:
    path_fields = {
        "gepa_root",
        "ssoh_root",
        "run_dir",
        "benchmark_manifest",
        "protected_answers",
        "scorer",
        "protocol",
    }
    optional_path_fields = {"pilot_receipt"}
    string_fields = {
        "python312",
        "scientist_harness",
        "ollama_url",
        "primary_model",
        "primary_model_digest",
        "primary_family",
        "validator_model",
        "validator_model_digest",
        "validator_family",
        "benchmark_manifest_sha256",
        "protected_answers_sha256",
        "scorer_sha256",
        "protocol_sha256",
        "gepa_commit",
        "ssoh_commit",
        "stage",
        "network_policy",
    }
    for name in path_fields | string_fields:
        value = values[name]
        if type(value) is not str or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    for name in path_fields | {"python312", "scientist_harness"}:
        if not Path(values[name]).is_absolute():
            raise ValueError(f"{name} must be an absolute path")
    for name in optional_path_fields:
        value = values[name]
        if value is not None and (type(value) is not str or not value.strip()):
            raise ValueError(f"{name} must be null or a non-empty string")
        if value is not None and not Path(value).is_absolute():
            raise ValueError(f"{name} must be null or an absolute path")
    digest_fields = {name for name in string_fields if name.endswith("digest")}
    digest_fields |= {name for name in string_fields if name.endswith("sha256")}
    for name in digest_fields:
        if not _HASH_RE.fullmatch(values[name]):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    for name in ("gepa_commit", "ssoh_commit"):
        if not _COMMIT_RE.fullmatch(values[name]):
            raise ValueError(f"{name} must be a lowercase 40-character commit")
    for name in ("planned_case_count", "seed"):
        if type(values[name]) is not int:
            raise ValueError(f"{name} must be an integer")
    if values["planned_case_count"] <= 0:
        raise ValueError("planned_case_count must be positive")
    if type(values["paid_budget_usd"]) not in {int, float}:
        raise ValueError("paid_budget_usd must be a number")
    if not _finite_number(values["paid_budget_usd"]):
        raise ValueError("paid_budget_usd must be finite")
    if type(values["allow_downloads"]) is not bool:
        raise ValueError("allow_downloads must be a boolean")
    receipt_digest = values["pilot_receipt_sha256"]
    if receipt_digest is not None:
        if type(receipt_digest) is not str or not _HASH_RE.fullmatch(receipt_digest):
            raise ValueError("pilot_receipt_sha256 must be null or a SHA-256 digest")
    if (values["pilot_receipt"] is None) != (receipt_digest is None):
        raise ValueError("pilot_receipt and pilot_receipt_sha256 must be provided together")


def _load_config(path: Path) -> ReadinessConfig:
    raw = _loads_strict(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config must be a JSON object")
    expected = {field.name for field in fields(ReadinessConfig)}
    unknown = set(raw) - expected
    missing = expected - set(raw)
    if unknown:
        raise ValueError("unknown config fields")
    if missing:
        raise ValueError("missing config fields")
    _validate_loaded_values(raw)
    path_fields = {
        "gepa_root",
        "ssoh_root",
        "run_dir",
        "benchmark_manifest",
        "protected_answers",
        "scorer",
        "protocol",
        "pilot_receipt",
    }
    converted = {
        key: Path(value) if key in path_fields and value is not None else value
        for key, value in raw.items()
    }
    return ReadinessConfig(**converted)


def _report_payload(report: ReadinessReport) -> dict[str, Any]:
    return {
        "ready": report.ready,
        "blockers": [asdict(blocker) for blocker in report.blockers],
        "started_at_ns": report.started_at_ns,
        "finished_at_ns": report.finished_at_ns,
        "snapshot_semantics": report.snapshot_semantics,
        "root_identities": report.root_identities,
        "repository_states": report.repository_states,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--initialize", action="store_true")
    arguments = parser.parse_args()
    try:
        config = _load_config(arguments.config)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        print(json.dumps({"ready": False, "error": "CONFIG_INVALID"}, sort_keys=True))
        return 2

    report = evaluate_readiness(config)
    if not report.ready:
        print(json.dumps(_report_payload(report), indent=2, sort_keys=True))
        return 2
    if not arguments.initialize:
        print(json.dumps(_report_payload(report), indent=2, sort_keys=True))
        return 0
    try:
        result = initialize_run(config)
    except ReadinessBlockedError as error:
        print(json.dumps(_report_payload(error.report), indent=2, sort_keys=True))
        return 2
    except (OSError, RuntimeError) as error:
        print(json.dumps({"ready": False, "error": str(error)}, sort_keys=True))
        return 1
    payload = {
        "readiness": _report_payload(report),
        "initialization": asdict(result),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if result.status == "committed" else 3


if __name__ == "__main__":
    sys.exit(main())
