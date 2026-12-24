"""Tests for the SSOH x GEPA falsification readiness boundary."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import evaluation.falsification_readiness as readiness
from evaluation.falsification_readiness import (
    ReadinessConfig,
    _load_config,
    evaluate_readiness,
    initialize_run,
)

DIGEST = hashlib.sha256(b"{}").hexdigest()


def _fixture_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/usr/bin/git", "-C", str(root), "-c", "core.hooksPath=/dev/null", *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "PATH": os.defpath,
            "LC_ALL": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ALLOW_PROTOCOL": "",
        },
    )


def _write(path: Path, text: str = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _config(tmp_path: Path, **updates: object) -> ReadinessConfig:
    gepa = tmp_path / "gepa"
    ssoh = tmp_path / "ssoh"
    values = {
        "gepa_root": gepa,
        "ssoh_root": ssoh,
        "run_dir": gepa / "runs" / "ssoh_falsification_v1",
        "python312": str(ssoh / ".venv" / "bin" / "python3.12"),
        "scientist_harness": str(ssoh / ".venv" / "bin" / "scientist-harness"),
        "ollama_url": "http://127.0.0.1:11434",
        "primary_model": "qwen3:8b",
        "primary_model_digest": "b" * 64,
        "primary_family": "qwen3",
        "validator_model": "llama3.1:8b",
        "validator_model_digest": "c" * 64,
        "validator_family": "llama",
        "benchmark_manifest": gepa / "evaluation" / "cases.json",
        "benchmark_manifest_sha256": DIGEST,
        "protected_answers": tmp_path / "protected" / "answers.json",
        "protected_answers_sha256": DIGEST,
        "scorer": gepa / "evaluation" / "scorer.py",
        "scorer_sha256": DIGEST,
        "protocol": gepa / "evaluation" / "protocol.json",
        "protocol_sha256": DIGEST,
        "gepa_commit": "d" * 40,
        "ssoh_commit": "e" * 40,
        "stage": "pilot",
        "planned_case_count": 10,
        "seed": 1729,
        "network_policy": "offline",
        "paid_budget_usd": 0,
        "allow_downloads": False,
        "pilot_receipt": None,
        "pilot_receipt_sha256": None,
    }
    values.update(updates)
    return ReadinessConfig(**values)


def _prepare_files(config: ReadinessConfig) -> None:
    config.gepa_root.mkdir(parents=True)
    config.ssoh_root.mkdir(parents=True)
    config.run_dir.parent.mkdir(parents=True)
    for path in (
        config.benchmark_manifest,
        config.protected_answers,
        config.scorer,
        config.protocol,
    ):
        _write(path)
    for executable in (Path(config.python312), Path(config.scientist_harness)):
        _write(executable, "#!/bin/sh\nexit 0\n")
        executable.chmod(0o700)


def test_readiness_rejects_temporary_ssoh_remote_endpoint_and_same_family(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        ssoh_root=Path("/tmp/ssoh"),
        ollama_url="http://example.com:11434",
        validator_family="qwen3",
    )

    report = evaluate_readiness(config)

    codes = {blocker.code for blocker in report.blockers}
    assert {"SSOH_ROOT_NOT_DURABLE", "OLLAMA_NOT_LOOPBACK", "VALIDATOR_NOT_INDEPENDENT"} <= codes
    assert report.ready is False


def test_initialize_refuses_to_create_run_dir_when_blocked(tmp_path: Path) -> None:
    config = _config(tmp_path)

    with pytest.raises(RuntimeError, match="readiness blockers"):
        initialize_run(config)

    assert not config.run_dir.exists()


def test_initialize_writes_manifest_only_after_verified_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _prepare_files(config)
    hashes = {
        config.benchmark_manifest: config.benchmark_manifest_sha256,
        config.protected_answers: config.protected_answers_sha256,
        config.scorer: config.scorer_sha256,
        config.protocol: config.protocol_sha256,
    }
    monkeypatch.setattr("evaluation.falsification_readiness._under_tmp", lambda path: False)
    monkeypatch.setattr("evaluation.falsification_readiness._sha256", lambda path: hashes[path])
    monkeypatch.setattr(
        "evaluation.falsification_readiness._git_commit",
        lambda path: {
            config.gepa_root: config.gepa_commit,
            config.ssoh_root: config.ssoh_commit,
        }[path],
    )
    monkeypatch.setattr(
        "evaluation.falsification_readiness._git_repository_state",
        lambda path, allowed: (
            {
                config.gepa_root: config.gepa_commit,
                config.ssoh_root: config.ssoh_commit,
            }[path],
            path,
            True,
        ),
    )
    monkeypatch.setattr("evaluation.falsification_readiness._python312_ok", lambda command: True)
    monkeypatch.setattr(
        "evaluation.falsification_readiness._command_ok",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "evaluation.falsification_readiness._ssoh_audit_ok",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "evaluation.falsification_readiness._ollama_inventory",
        lambda url: {
            config.primary_model: (config.primary_model_digest, config.primary_family),
            config.validator_model: (config.validator_model_digest, config.validator_family),
        },
    )

    # Filesystem tests simulate the separately deployed authority/contract boundaries.
    monkeypatch.setattr(readiness, "_authority_blockers", lambda value: ())
    monkeypatch.setattr(readiness, "_contract_blockers", lambda value: ())
    assert evaluate_readiness(config).ready is True
    initialize_run(config)

    manifest_path = config.run_dir / "run-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["seed"] == 1729
    assert "benchmark_manifest" not in manifest
    assert not (config.run_dir / "gate-ledger.json").exists()
    with pytest.raises((FileExistsError, RuntimeError)):
        initialize_run(config)


def test_inventory_must_verify_digest_and_family(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _prepare_files(config)
    monkeypatch.setattr("evaluation.falsification_readiness._sha256", lambda path: DIGEST)
    monkeypatch.setattr(
        "evaluation.falsification_readiness._git_commit",
        lambda path: (config.gepa_commit if path == config.gepa_root else config.ssoh_commit),
    )
    monkeypatch.setattr("evaluation.falsification_readiness._python312_ok", lambda command: True)
    monkeypatch.setattr(
        "evaluation.falsification_readiness._command_ok",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "evaluation.falsification_readiness._ssoh_audit_ok",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "evaluation.falsification_readiness._ollama_inventory",
        lambda url: {
            config.primary_model: ("f" * 64, "qwen3"),
            config.validator_model: (config.validator_model_digest, "qwen3"),
        },
    )

    codes = {item.code for item in evaluate_readiness(config).blockers}
    assert "PRIMARY_MODEL_IDENTITY_MISMATCH" in codes
    assert "VALIDATOR_MODEL_IDENTITY_MISMATCH" in codes


def test_full_run_above_25_requires_matching_pilot_receipt(tmp_path: Path) -> None:
    config = _config(tmp_path, stage="full", planned_case_count=26)

    codes = {item.code for item in evaluate_readiness(config).blockers}

    assert "PILOT_RECEIPT_REQUIRED" in codes


def test_config_loader_rejects_unknown_and_duplicate_fields(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"gepa_root":"a","gepa_root":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        _load_config(path)

    config = _config(tmp_path)
    payload = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in config.__dict__.items()
    }
    payload["unexpected"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config fields"):
        _load_config(path)


def test_config_loader_rejects_nonfinite_number(tmp_path: Path) -> None:
    config = _config(tmp_path)
    payload = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in config.__dict__.items()
    }
    text = json.dumps(payload).replace('"paid_budget_usd": 0', '"paid_budget_usd": NaN')
    path = _write(tmp_path / "nonfinite.json", text)
    with pytest.raises(ValueError, match="non-finite JSON number"):
        _load_config(path)


def test_direct_config_rejects_non_path_and_relative_path(tmp_path: Path) -> None:
    wrong_type = replace(_config(tmp_path), gepa_root="not-a-path")
    relative = replace(_config(tmp_path), gepa_root=Path("relative"))

    for config in (wrong_type, relative):
        report = evaluate_readiness(config)
        assert [blocker.code for blocker in report.blockers] == ["CONFIG_INVALID"]


def test_paid_download_or_online_policy_is_rejected(tmp_path: Path) -> None:
    config = replace(
        _config(tmp_path),
        paid_budget_usd=1,
        allow_downloads=True,
        network_policy="online",
    )
    codes = {item.code for item in evaluate_readiness(config).blockers}
    assert {"PAID_BUDGET_FORBIDDEN", "DOWNLOADS_FORBIDDEN", "NETWORK_POLICY_INVALID"} <= codes


def test_run_dir_must_be_inside_gepa_root_with_existing_parent(tmp_path: Path) -> None:
    config = replace(_config(tmp_path), run_dir=tmp_path / "outside" / "run")

    codes = {item.code for item in evaluate_readiness(config).blockers}

    assert {"RUN_DIR_OUTSIDE_GEPA_ROOT", "RUN_PARENT_MISSING"} <= codes


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ready_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **updates: object,
) -> ReadinessConfig:
    digest = _sha256_text("{}")
    config = _config(
        tmp_path,
        benchmark_manifest_sha256=digest,
        protected_answers_sha256=digest,
        scorer_sha256=digest,
        protocol_sha256=digest,
        **updates,
    )
    _prepare_files(config)
    for executable in (Path(config.python312), Path(config.scientist_harness)):
        _write(executable, "#!/bin/sh\nexit 0\n")
        executable.chmod(0o700)
    monkeypatch.setattr(readiness, "_under_tmp", lambda path: False)
    monkeypatch.setattr(
        readiness,
        "_git_commit",
        lambda root: config.gepa_commit if root == config.gepa_root else config.ssoh_commit,
    )
    monkeypatch.setattr(
        readiness,
        "_git_repository_state",
        lambda root, allowed: (
            config.gepa_commit if root == config.gepa_root else config.ssoh_commit,
            root.resolve(),
            True,
        ),
        raising=False,
    )
    monkeypatch.setattr(readiness, "_python312_ok", lambda command: True)
    monkeypatch.setattr(readiness, "_command_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(readiness, "_ssoh_audit_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        readiness,
        "_ollama_inventory",
        lambda url: {
            config.primary_model: (config.primary_model_digest, config.primary_family),
            config.validator_model: (
                config.validator_model_digest,
                config.validator_family,
            ),
        },
    )
    # These tests exercise publication mechanics, never claim external approval.
    monkeypatch.setattr(readiness, "_authority_blockers", lambda value: ())
    monkeypatch.setattr(readiness, "_contract_blockers", lambda value: ())
    return config


def test_executable_symlink_is_rejected_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _ready_config(tmp_path, monkeypatch)
    target = Path(config.python312).with_name("python-real")
    Path(config.python312).rename(target)
    Path(config.python312).symlink_to(target.name)
    called = False

    def unexpected(command: str) -> bool:
        nonlocal called
        called = True
        return True

    monkeypatch.setattr(readiness, "_python312_ok", unexpected)

    codes = {item.code for item in evaluate_readiness(config).blockers}

    assert "EXECUTABLE_PATH_UNTRUSTED" in codes
    assert called is False


def test_ollama_probe_does_not_follow_redirects() -> None:
    reached_redirect_target = False

    class TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            nonlocal reached_redirect_target
            reached_redirect_target = True
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"models": []}')

        def log_message(self, format: str, *args: object) -> None:
            return

    target = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            port = target.server_address[1]
            self.send_header("Location", f"http://127.0.0.1:{port}/api/tags")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    source = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threads = [threading.Thread(target=server.serve_forever) for server in (target, source)]
    for thread in threads:
        thread.start()
    try:
        url = f"http://127.0.0.1:{source.server_address[1]}"
        assert readiness._ollama_inventory(url) is None
        assert reached_redirect_target is False
    finally:
        source.shutdown()
        target.shutdown()
        source.server_close()
        target.server_close()
        for thread in threads:
            thread.join()


def test_localhost_name_is_not_accepted_as_a_pinned_loopback_endpoint() -> None:
    assert readiness._loopback_url("http://localhost:11434") is False


def test_inventory_reads_complete_loopback_response() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b'{"models": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert readiness._ollama_inventory(url) == {}
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_repository_state_rejects_ancestor_repository_and_dirty_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    external_index = _write(tmp_path / "external-index", "untouched caller index")
    monkeypatch.setenv("GIT_INDEX_FILE", str(external_index))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "caller.git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "caller-worktree"))
    repository = tmp_path / "repo"
    child = repository / "child"
    child.mkdir(parents=True)
    _fixture_git(repository, "init", "-q")
    _fixture_git(repository, "config", "user.email", "a@b.test")
    _fixture_git(repository, "config", "user.name", "test")
    _write(repository / "tracked.txt", "one")
    _fixture_git(repository, "add", "tracked.txt")
    _fixture_git(repository, "commit", "-qm", "initial")
    assert external_index.read_text() == "untouched caller index"
    assert (repository / ".git" / "index").is_file()
    assert not (tmp_path / "caller.git").exists()
    assert not (tmp_path / "caller-worktree").exists()

    _, top_level, clean = readiness._git_repository_state(child)
    assert top_level == repository.resolve()
    assert clean is True

    _write(repository / "tracked.txt", "two")
    _, _, clean = readiness._git_repository_state(repository)
    assert clean is False


def _pilot_receipt(config: ReadinessConfig) -> dict[str, object]:
    return {
        "schema_version": 1,
        "status": "sealed",
        "outcome": "passed",
        "stage": "pilot",
        "case_count": 10,
        "seed_policy": {"kind": "fixed", "seed": config.seed},
        "gepa_commit": config.gepa_commit,
        "ssoh_commit": config.ssoh_commit,
        "protocol_sha256": config.protocol_sha256,
        "benchmark_manifest_sha256": config.benchmark_manifest_sha256,
        "protected_answers_sha256": config.protected_answers_sha256,
        "scorer_sha256": config.scorer_sha256,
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


def test_opaque_hash_pinned_pilot_receipt_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _write(tmp_path / "pilot.json", "{}")
    config = _ready_config(
        tmp_path,
        monkeypatch,
        stage="full",
        planned_case_count=26,
        pilot_receipt=receipt,
        pilot_receipt_sha256=_sha256_text("{}"),
    )

    codes = {item.code for item in evaluate_readiness(config).blockers}

    assert "PILOT_RECEIPT_INVALID" in codes


def test_strict_bound_pilot_receipt_is_accepted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = tmp_path / "pilot.json"
    provisional = _config(tmp_path)
    text = json.dumps(_pilot_receipt(provisional), sort_keys=True)
    config = _ready_config(
        tmp_path,
        monkeypatch,
        stage="full",
        planned_case_count=26,
        pilot_receipt=receipt,
        pilot_receipt_sha256=_sha256_text(text),
    )
    _write(receipt, text)

    codes = {item.code for item in evaluate_readiness(config).blockers}

    assert not any(code.startswith("PILOT_RECEIPT_") for code in codes)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("paid_budget_usd", False),
        ("primary_model", ""),
        ("primary_family", ""),
        ("ollama_url", 7),
        ("allow_downloads", 0),
    ],
)
def test_config_loader_rejects_wrong_exact_types_and_empty_domains(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    config = _config(tmp_path)
    payload = {
        key: (str(item) if isinstance(item, Path) else item)
        for key, item in config.__dict__.items()
    }
    payload[field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        _load_config(path)


def test_initialize_rejects_artifact_changed_after_second_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _ready_config(tmp_path, monkeypatch)
    original = readiness.evaluate_readiness

    def swap_after_check(candidate: ReadinessConfig) -> readiness.ReadinessReport:
        report = original(candidate)
        config.benchmark_manifest.write_text("changed", encoding="utf-8")
        return report

    monkeypatch.setattr(readiness, "evaluate_readiness", swap_after_check)

    with pytest.raises(RuntimeError, match="BENCHMARK_HASH_MISMATCH"):
        initialize_run(config)
    assert not config.run_dir.exists()


def test_ssoh_audit_requires_real_verify_schema_and_kernel_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observed: list[list[str]] = []

    def fake_run(
        command: list[str], env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        assert env is not None
        observed.append(command)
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
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    monkeypatch.setattr(readiness, "_run_command", fake_run)
    root = tmp_path / "ssoh"
    assert readiness._ssoh_audit_ok(
        "/proc/self/fd/8",
        "/proc/self/fd/9",
        root,
    )
    assert observed == [
        [
            "/proc/self/fd/8",
            "/proc/self/fd/9",
            "audit",
            "verify",
            "--root",
            str(root / ".kernel"),
            "--json",
        ]
    ]


def test_initialize_refuses_parent_symlink_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _ready_config(tmp_path, monkeypatch)
    original = readiness.evaluate_readiness
    outside = tmp_path / "outside"
    outside.mkdir()

    def swap_after_check(candidate: ReadinessConfig) -> readiness.ReadinessReport:
        report = original(candidate)
        parent = config.run_dir.parent
        parent.rename(parent.with_name("runs-old"))
        parent.symlink_to(outside, target_is_directory=True)
        return report

    monkeypatch.setattr(readiness, "evaluate_readiness", swap_after_check)

    with pytest.raises((OSError, RuntimeError)):
        initialize_run(config)
    assert not (outside / config.run_dir.name).exists()


def test_post_publish_fsync_failure_returns_indeterminate_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _ready_config(tmp_path, monkeypatch)
    real_fsync = os.fsync
    calls = 0

    def fail_third_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("durability unknown")
        real_fsync(descriptor)

    monkeypatch.setattr(readiness.os, "fsync", fail_third_fsync)

    result = initialize_run(config)

    assert result.status == "indeterminate"
    assert config.run_dir.is_dir()


def test_cleanup_failure_does_not_mask_publication_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _ready_config(tmp_path, monkeypatch)

    def fail_publish(*args: object) -> None:
        raise RuntimeError("primary publication failure")

    monkeypatch.setattr(readiness, "_rename_noreplace", fail_publish)

    def fail_cleanup(*args: object, **kwargs: object) -> None:
        raise OSError("cleanup failure")

    monkeypatch.setattr(readiness.os, "unlink", fail_cleanup)

    with pytest.raises(RuntimeError, match="cleanup_residue=true"):
        initialize_run(config)


def test_cli_second_preflight_failure_is_machine_readable_exit_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config(tmp_path)
    config_path = tmp_path / "config.json"
    payload = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in config.__dict__.items()
    }
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    ready = readiness.ReadinessReport(ready=True, blockers=())
    blocked = readiness.ReadinessReport(
        ready=False,
        blockers=(readiness.Blocker("BENCHMARK_HASH_MISMATCH", "changed"),),
    )
    reports = iter((ready, blocked))
    monkeypatch.setattr(readiness, "evaluate_readiness", lambda candidate: next(reports))
    monkeypatch.setattr(sys, "argv", ["readiness", "--config", str(config_path), "--initialize"])

    assert readiness.main() == 2
    output = json.loads(capsys.readouterr().out)
    assert output["ready"] is False
    assert output["blockers"][0]["code"] == "BENCHMARK_HASH_MISMATCH"
