"""Adversarial readiness regressions; initialization uses only temporary directories."""

from __future__ import annotations

import io
import json
import os
import subprocess
from dataclasses import replace
from http.client import BadStatusLine, IncompleteRead
from pathlib import Path

import pytest
from test_falsification_readiness import _config, _fixture_git, _ready_config

import evaluation.falsification_readiness as readiness

AUTHORITY_CHECK = readiness._authority_blockers


@pytest.mark.parametrize("error", [BadStatusLine("invalid"), IncompleteRead(b"partial")])
@pytest.mark.parametrize("during_read", [False, True])
def test_http_protocol_errors_return_unavailable_inventory(monkeypatch, error, during_read):
    class Response:
        status = 200

        def geturl(self):
            return "http://127.0.0.1:11434/api/tags"

        def read(self, maximum):
            raise error

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    class Opener:
        def open(self, request, timeout):
            if not during_read:
                raise error
            return Response()

    monkeypatch.setattr(readiness.urllib.request, "build_opener", lambda *args: Opener())
    assert readiness._ollama_inventory("http://127.0.0.1:11434") is None


def test_deep_json_is_sanitized_without_retained_exception_context():
    with pytest.raises(ValueError, match="JSON nesting exceeds limit") as caught:
        readiness._loads_strict("[" * 10000 + "0" + "]" * 10000)
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None


@pytest.mark.parametrize("initialize", [False, True])
def test_deep_config_cli_fails_closed(tmp_path, monkeypatch, capsys, initialize):
    import sys

    source = tmp_path / "config.json"
    source.write_text("[" * 10000 + "0" + "]" * 10000)
    argv = ["readiness", "--config", str(source)]
    if initialize:
        argv.append("--initialize")
    monkeypatch.setattr(sys, "argv", argv)
    assert readiness.main() == 2
    output = capsys.readouterr()
    assert json.loads(output.out) == {"ready": False, "error": "CONFIG_INVALID"}
    assert output.err == ""
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize(
    "chunks",
    [
        [b"HTTP/1.1 100 Continue\r\n\r\n"] * 4,
        [b"HTTP/1.1 200 OK\r\n", b"X-Test: value\r\n", b"\r\n"],
        [b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n", b"a", b"b", b"c"],
    ],
)
def test_inventory_http_deadline_covers_interim_headers_and_body(monkeypatch, chunks):
    now = 0.0
    timeouts = []

    class Stream(io.BytesIO):
        def read1(self, maximum):
            nonlocal now
            now += 2.0
            return chunks.pop(0) if chunks else b""

    class Socket:
        def makefile(self, mode):
            assert mode == "rb"
            return Stream()

        def settimeout(self, timeout):
            timeouts.append(timeout)

    monkeypatch.setattr(readiness.time, "monotonic", lambda: now)
    connection = readiness._DeadlineHTTPConnection("127.0.0.1", timeout=3)
    response = connection.response_class(Socket())
    try:
        with pytest.raises(TimeoutError):
            response.begin()
            response.read(1024 * 1024 + 1)
    finally:
        response.close()
    assert timeouts == [3.0, 1.0]


def test_unapproved_dependency_closure_is_never_executed(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    monkeypatch.setattr(readiness, "_authority_blockers", AUTHORITY_CHECK)
    calls = []
    monkeypatch.setattr(readiness, "_python312_ok", lambda *a: calls.append(a) or True)
    monkeypatch.setattr(readiness, "_command_ok", lambda *a, **k: calls.append(a) or True)
    monkeypatch.setattr(readiness, "_ssoh_audit_ok", lambda *a: calls.append(a) or True)
    codes = {item.code for item in readiness.evaluate_readiness(config).blockers}
    assert "EXECUTION_AUTHORITY_UNVERIFIED" in codes
    assert calls == []


def test_root_replacement_after_check_creates_no_staging(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    original = readiness.evaluate_readiness

    def replace_root(value):
        report = original(value)
        config.gepa_root.rename(tmp_path / "original")
        config.run_dir.parent.mkdir(parents=True)
        return report

    monkeypatch.setattr(readiness, "evaluate_readiness", replace_root)
    with pytest.raises((RuntimeError, OSError)):
        readiness.initialize_run(config)
    assert not list(config.run_dir.parent.iterdir())
    assert not list((tmp_path / "original" / "runs").iterdir())


def test_cleanup_residue_is_reported_without_primary_error_text_leak(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)

    def fail_publish(*args):
        raise OSError("SENSITIVE_VALUE")

    def fail_unlink(*args, **kwargs):
        raise OSError("SENSITIVE_CLEANUP")

    monkeypatch.setattr(readiness, "_rename_noreplace", fail_publish)
    monkeypatch.setattr(readiness.os, "unlink", fail_unlink)
    with pytest.raises(RuntimeError) as captured:
        readiness.initialize_run(config)
    assert "cleanup_residue" in str(captured.value)
    assert "SENSITIVE" not in str(captured.value)


@pytest.mark.parametrize(
    "change",
    [
        {"command": "wrong"},
        {"errors": ["bad"]},
        {"schema_version": True},
        {
            "data": {
                "checked_events": True,
                "first_invalid_sequence": None,
                "reason": None,
                "valid": True,
            }
        },
    ],
)
def test_audit_exact_envelope(change, monkeypatch):
    payload = {
        "command": "audit verify",
        "data": {
            "checked_events": 0,
            "first_invalid_sequence": None,
            "reason": None,
            "valid": True,
        },
        "decision": None,
        "errors": [],
        "schema_version": 1,
        "success": True,
    }
    payload.update(change)
    monkeypatch.setattr(
        readiness,
        "_run_command",
        lambda *a, **k: subprocess.CompletedProcess([], 0, json.dumps(payload), ""),
    )
    assert not readiness._ssoh_audit_ok("python", "launcher", Path("/ssoh"))


def test_no_untracked_run_exemption(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    exemptions = []

    def observe(root, allowed):
        exemptions.append(allowed)
        commit = config.gepa_commit if root == config.gepa_root else config.ssoh_commit
        return commit, root, True

    monkeypatch.setattr(readiness, "_git_repository_state", observe)
    readiness.evaluate_readiness(config)
    assert len(exemptions) >= 2
    assert all(value == () for value in exemptions)


def test_observations_have_interval_and_root_identity(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    report = readiness.evaluate_readiness(config)
    assert report.started_at_ns <= report.finished_at_ns
    assert report.snapshot_semantics == "interval_revalidated_not_atomic"
    assert report.root_identities[0][1:] == (
        os.stat(config.gepa_root).st_dev,
        os.stat(config.gepa_root).st_ino,
    )


def test_traversal_destination_is_rejected(tmp_path):
    config = replace(_config(tmp_path), run_dir=tmp_path / "gepa" / ".." / "escape")
    report = readiness.evaluate_readiness(config)
    assert not report.ready
    assert any(item.code == "CONFIG_INVALID" for item in report.blockers)


@pytest.mark.parametrize(
    "payload",
    [
        {"models": [], "extra": "secret"},
        {"models": [{"name": "x", "digest": "a" * 64, "family": "qwen"}]},
        {"models": "wrong"},
    ],
)
def test_inventory_rejects_inexact_envelope(payload, monkeypatch):
    class Response:
        status = 200

        def geturl(self):
            return "http://127.0.0.1:11434/api/tags"

        def read(self, maximum):
            assert maximum == 1024 * 1024 + 1
            return json.dumps(payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    class Opener:
        def open(self, request, timeout):
            assert timeout == 3
            return Response()

    monkeypatch.setattr(readiness.urllib.request, "build_opener", lambda *args: Opener())
    assert readiness._ollama_inventory("http://127.0.0.1:11434") is None


def test_snapshot_detects_cross_input_mutation(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    original = readiness._evaluate_readiness

    def change_after_observation(value):
        result = original(value)
        config.protocol.write_text("changed")
        return result

    monkeypatch.setattr(readiness, "_evaluate_readiness", change_after_observation)
    report = readiness.evaluate_readiness(config)
    assert "OBSERVATION_CHANGED" in {item.code for item in report.blockers}
    assert not report.ready


def test_parent_directory_replaced_during_staging_cannot_receive_publication(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    fsync = readiness.os.fsync
    count = 0

    def replace_parent(descriptor):
        nonlocal count
        count += 1
        if count == 2:
            config.run_dir.parent.rename(config.run_dir.parent.with_name("old-runs"))
            config.run_dir.parent.mkdir()
        fsync(descriptor)

    monkeypatch.setattr(readiness.os, "fsync", replace_parent)
    with pytest.raises(RuntimeError, match="initialization failed"):
        readiness.initialize_run(config)
    assert not list(config.run_dir.parent.iterdir())
    assert not list(config.run_dir.parent.with_name("old-runs").iterdir())


def test_noreplace_publication_preserves_existing_destination(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    rename = readiness._rename_noreplace

    def race_destination(old, new, descriptor):
        config.run_dir.mkdir()
        (config.run_dir / "existing").write_text("preserve")
        rename(old, new, descriptor)

    monkeypatch.setattr(readiness, "_rename_noreplace", race_destination)
    with pytest.raises(RuntimeError, match="initialization failed"):
        readiness.initialize_run(config)
    assert (config.run_dir / "existing").read_text() == "preserve"
    assert not (config.run_dir / "run-manifest.json").exists()
    assert len(list(config.run_dir.parent.iterdir())) == 1


def test_initializer_does_not_accept_caller_report(tmp_path):
    config = _config(tmp_path)
    with pytest.raises(TypeError):
        readiness.initialize_run(config, readiness.ReadinessReport(True, ()))
    assert not config.run_dir.parent.exists()


@pytest.mark.parametrize("initialize", [False, True])
def test_blocked_cli_no_traceback_and_no_output_directory(
    tmp_path, monkeypatch, capsys, initialize
):
    import sys

    config = _config(tmp_path)
    data = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in config.__dict__.items()
    }
    source = tmp_path / "config.json"
    source.write_text(json.dumps(data))
    argv = ["readiness", "--config", str(source)]
    if initialize:
        argv.append("--initialize")
    monkeypatch.setattr(sys, "argv", argv)
    assert readiness.main() == 2
    output = capsys.readouterr()
    assert not json.loads(output.out)["ready"]
    assert output.err == ""
    assert not config.run_dir.parent.exists()


def test_git_state_changed_during_probe_invalidates_snapshot(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    dirty = False

    def git_state(root, allowed):
        commit = config.gepa_commit if root == config.gepa_root else config.ssoh_commit
        return commit, root, not dirty

    def probe(url):
        nonlocal dirty
        dirty = True
        return None

    monkeypatch.setattr(readiness, "_git_repository_state", git_state)
    monkeypatch.setattr(readiness, "_ollama_inventory", probe)
    assert "OBSERVATION_CHANGED" in {
        item.code for item in readiness.evaluate_readiness(config).blockers
    }


def test_oversized_integer_config_fails_closed_without_overflow(tmp_path):
    config = replace(_config(tmp_path), paid_budget_usd=10**1000)
    assert not readiness.evaluate_readiness(config).ready


def test_git_probes_never_execute_repository_content_filters(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        return _fixture_git(root, *args)

    git("init", "-q")
    git("config", "user.name", "fixture")
    git("config", "user.email", "fixture@example.invalid")
    (root / ".gitattributes").write_text("public.txt filter=probe\n")
    (root / "public.txt").write_text("before\n")
    git("add", ".gitattributes", "public.txt")
    git("commit", "-qm", "isolated fixture")
    sentinel = root / "FILTER_EXECUTED"
    git("config", "filter.probe.clean", "touch FILTER_EXECUTED; cat")
    (root / "public.txt").write_text("after!\n")
    _, top, clean = readiness._git_repository_state(root)
    assert top == root
    assert not clean
    assert not sentinel.exists()


def test_replaced_staging_cannot_report_committed(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    rename = readiness._rename_noreplace

    def replace_staging(old, new, parent_fd):
        original = config.run_dir.parent / old
        original.rename(config.run_dir.parent / "displaced")
        original.mkdir()
        (original / "injected").write_text("not the manifest")
        rename(old, new, parent_fd)

    monkeypatch.setattr(readiness, "_rename_noreplace", replace_staging)
    assert readiness.initialize_run(config).status == "indeterminate"


def test_cleanup_detects_displaced_staging_and_preserves_replacement(tmp_path, monkeypatch):
    config = _ready_config(tmp_path, monkeypatch)
    replacement = None

    def displace_and_fail(old, new, parent_fd):
        nonlocal replacement
        replacement = config.run_dir.parent / old
        replacement.rename(config.run_dir.parent / "displaced")
        replacement.mkdir()
        raise OSError("publish failed")

    monkeypatch.setattr(readiness, "_rename_noreplace", displace_and_fail)
    with pytest.raises(RuntimeError, match="cleanup_residue=true"):
        readiness.initialize_run(config)
    assert replacement.is_dir()
    assert (config.run_dir.parent / "displaced" / "run-manifest.json").is_file()


def test_staging_exemption_cannot_hide_sibling_untracked_file():
    assert readiness._status_is_clean("?? runs/.run.staging/manifest\0", ("runs/.run.staging",))
    assert not readiness._status_is_clean(
        "?? runs/.run.staging-evil/file\0", ("runs/.run.staging",)
    )


def test_nul_path_returns_config_blocker(tmp_path):
    config = replace(_config(tmp_path), gepa_root=Path(str(tmp_path) + "/invalid\x00path"))
    assert {item.code for item in readiness.evaluate_readiness(config).blockers} == {
        "CONFIG_INVALID"
    }


def test_git_probes_cannot_lazy_fetch_missing_objects(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        return _fixture_git(root, *args)

    git("init", "-q")
    git("config", "core.repositoryformatversion", "1")
    git("config", "extensions.partialClone", "origin")
    git("config", "remote.origin.promisor", "true")
    git("config", "remote.origin.url", "ssh://127.0.0.1/unused")
    git("config", "core.sshCommand", "touch TRANSPORT_EXECUTED; false")
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (root / ".git" / "refs" / "heads" / "main").write_text("1" * 40 + "\n")
    _, _, clean = readiness._git_repository_state(root)
    assert not clean
    assert not (root / "TRANSPORT_EXECUTED").exists()
