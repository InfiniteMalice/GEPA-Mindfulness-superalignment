"""Operation-read bindings resist replacement after the CLI's initial validation."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest

from evaluation.rmro import artifacts, profiles, search
from evaluation.rmro.__main__ import main


def _inventory(path: Path) -> dict[str, str]:
    return {
        str(member.relative_to(path)): hashlib.sha256(member.read_bytes()).hexdigest()
        for member in path.rglob("*")
        if member.is_file()
    }


@pytest.mark.parametrize("operation", ["report", "resume"])
@pytest.mark.parametrize("binding", ["seed", "budget"])
def test_cli_operation_rejects_replacement_binding_before_output_or_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    operation: str,
    binding: str,
) -> None:
    path, replacement = tmp_path / "run", tmp_path / "replacement"
    retired, output = tmp_path / "validated-original", tmp_path / "report"
    original = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True
    )
    assert original is not None
    configured = original.run.state.protocol.budget
    replacement_seed = 8 if binding == "seed" else 7
    replacement_budget = (
        replace(configured, max_generations=1) if binding == "budget" else configured
    )
    current = artifacts.run_offline(
        seed=replacement_seed,
        profile="smoke-v1",
        budget=replacement_budget,
        output_dir=replacement,
        max_dispatches=0,
        enabled=True,
    )
    assert current is not None
    assert not current.run.batches and not current.run.captures
    before_original, before_replacement = _inventory(path), _inventory(replacement)
    validate = artifacts.validate_run

    def validated_then_replaced(*args: object, **kwargs: object) -> artifacts.ArtifactSnapshot:
        snapshot = validate(*args, **kwargs)
        assert snapshot is not None
        path.rename(retired)
        replacement.rename(path)
        return snapshot

    dispatched = []

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        dispatched.append("advance_search")
        raise ValueError("E7 guard: advancing owner reached before binding rejection")

    monkeypatch.setattr(artifacts, "validate_run", validated_then_replaced)
    monkeypatch.setattr(search, "advance_search", forbidden)
    arguments = [operation, "--enabled", str(path), "--seed", "7", "--max-generations", "2"]
    if operation == "report":
        arguments.extend(["--output", str(output)])
    else:
        arguments.extend(["--max-dispatches", "1"])
    code = main(arguments, host=current.run)
    captured = capsys.readouterr()
    after_original, after_replacement = _inventory(retired), _inventory(path)
    evidence = {
        "operation": operation,
        "binding": binding,
        "exit_code": code,
        "stdout": captured.out,
        "stderr": captured.err,
        "dispatch_guard": dispatched,
        "before_original": before_original,
        "after_original": after_original,
        "before_replacement": before_replacement,
        "after_replacement": after_replacement,
        "retired_directory": str(retired),
        "replacement_directory": str(path),
        "report_created": output.exists(),
    }
    (tmp_path / "binding-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    expected = (
        "saved seed binding mismatch"
        if binding == "seed"
        else "saved budget binding mismatch; existing artifact caps cannot be changed"
    )
    assert captured.err == "RMRO: " + expected + "\n"
    assert code == 2 and not captured.out and not output.exists()
    assert not dispatched
    assert after_original == before_original and after_replacement == before_replacement
    assert not (path / "private" / "epoch-000001").exists()


@pytest.mark.parametrize("operation", ["report", "resume"])
@pytest.mark.parametrize("explicit", [False, True])
def test_matching_optional_expectations_and_existing_callers_preserve_noop_artifacts(
    tmp_path: Path, operation: str, explicit: bool
) -> None:
    path = tmp_path / "run"
    current = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True
    )
    assert current is not None
    before = _inventory(path)
    expectations = (
        {"expected_seed": 7, "expected_budget": current.run.state.protocol.budget}
        if explicit
        else {}
    )
    if operation == "report":
        result = artifacts.generate_report(path, enabled=True, **expectations)
        assert result is not None and result.summary["seed"] == 7
    else:
        result = artifacts.resume_run(
            path, host=current.run, max_dispatches=0, enabled=True, **expectations
        )
        assert result is not None and result.run.state.protocol.seed == 7
        assert result.snapshot is not None and result.snapshot.sequence == 0
        assert not result.run.batches and not result.run.captures
    assert _inventory(path) == before
    assert not (path / "private" / "epoch-000001").exists()


@pytest.mark.parametrize("binding", ["seed", "budget"])
@pytest.mark.parametrize("terminal", [False, True])
def test_resume_checks_expectations_before_paused_or_terminal_owner_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binding: str, terminal: bool
) -> None:
    path = tmp_path / "terminal"
    configured = profiles.finite_smoke_protocol().budget
    clock_reads = 0

    def expired_clock() -> float:
        nonlocal clock_reads
        clock_reads += 1
        return 0.0 if clock_reads == 1 else configured.elapsed_seconds + 1.0

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("terminal binding fixture dispatched work")

    monkeypatch.setattr(search, "propose", forbidden)
    if terminal:
        monkeypatch.setattr(search, "perf_counter", expired_clock)
    current = artifacts.run_offline(
        profile="smoke-v1",
        budget=configured,
        output_dir=path,
        max_dispatches=1 if terminal else 0,
        enabled=True,
    )
    assert current is not None
    assert current.run.state.stop_reason == ("wall_clock_exhausted" if terminal else "paused")
    assert not current.run.batches and not current.run.captures
    before = _inventory(path)
    monkeypatch.setattr(search, "advance_search", forbidden)
    expected_seed = 8 if binding == "seed" else 7
    expected_budget = replace(configured, max_generations=1) if binding == "budget" else configured
    with pytest.raises(ValueError, match="saved " + binding + " binding mismatch"):
        artifacts.resume_run(
            path,
            host=current.run,
            expected_seed=expected_seed,
            expected_budget=expected_budget,
            max_dispatches=None if terminal else 0,
            enabled=True,
        )
    assert _inventory(path) == before
    assert not (path / "private" / "epoch-000001").exists()


@pytest.mark.parametrize("operation", ["report", "resume"])
@pytest.mark.parametrize("invalid", ["boolean_seed", "negative_seed", "large_seed", "budget"])
def test_malformed_operation_expectations_reject_without_output_or_epoch(
    tmp_path: Path, operation: str, invalid: str
) -> None:
    path, output = tmp_path / "run", tmp_path / "report"
    current = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True
    )
    assert current is not None
    before = _inventory(path)
    expectations: dict[str, object] = {
        "boolean_seed": {"expected_seed": True},
        "negative_seed": {"expected_seed": -1},
        "large_seed": {"expected_seed": 2**32},
        "budget": {"expected_budget": object()},
    }[invalid]
    with pytest.raises(ValueError):
        if operation == "report":
            artifacts.generate_report(path, output_dir=output, enabled=True, **expectations)
        else:
            artifacts.resume_run(
                path, host=current.run, max_dispatches=1, enabled=True, **expectations
            )
    assert _inventory(path) == before and not output.exists()
    assert not (path / "private" / "epoch-000001").exists()


@pytest.mark.parametrize("operation", ["report", "resume"])
def test_mutated_expected_budget_rejects_before_binding_comparison(
    tmp_path: Path, operation: str
) -> None:
    path = tmp_path / "run"
    current = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True
    )
    assert current is not None
    before = _inventory(path)
    expected = replace(current.run.state.protocol.budget)
    object.__setattr__(expected, "proposals", 1_000_001)
    with pytest.raises(ValueError, match="accounting ceiling"):
        if operation == "report":
            artifacts.generate_report(path, expected_budget=expected, enabled=True)
        else:
            artifacts.resume_run(
                path, host=current.run, expected_budget=expected, max_dispatches=1, enabled=True
            )
    assert _inventory(path) == before


class Poison:
    def __getattribute__(self, name: str) -> NoReturn:
        raise AssertionError("disabled expectation inspected")


@pytest.mark.parametrize("operation", ["report", "resume"])
def test_disabled_operation_does_not_inspect_optional_expectations(operation: str) -> None:
    expectations = {"expected_seed": Poison(), "expected_budget": Poison()}

    def call(enabled: bool) -> object:
        if operation == "report":
            return artifacts.generate_report(
                Poison(), output_dir=Poison(), enabled=enabled, **expectations
            )
        return artifacts.resume_run(Poison(), host=Poison(), enabled=enabled, **expectations)

    assert call(False) is None
    with pytest.raises(ValueError, match="boolean"):
        call(1)


@pytest.mark.parametrize("operation", ["report", "resume"])
def test_matching_cli_seed_and_full_budget_bind_operation_read(
    tmp_path: Path, capsys: pytest.CaptureFixture, operation: str
) -> None:
    path = tmp_path / "run"
    current = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True
    )
    assert current is not None
    before = _inventory(path)
    arguments = [operation, "--enabled", str(path), "--seed", "7", "--max-generations", "2"]
    if operation == "resume":
        arguments.extend(["--max-dispatches", "0"])
    assert main(arguments, host=current.run) == 0
    captured = capsys.readouterr()
    assert not captured.err and json.loads(captured.out)["seed"] == 7
    assert _inventory(path) == before
