"""Actual short owner prefixes and adversaries for immutable RMRO declaration artifacts."""

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest

from evaluation.rmro import artifacts, search
from evaluation.rmro.__main__ import main
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.artifact_store import IncompleteArtifactError


def _bytes(path: Path) -> dict[Path, bytes]:
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_empty_and_disabled_cli_does_not_parse_or_execute(tmp_path: Path) -> None:
    assert main([]) == 0
    assert (
        main(["offline", "--budget-rollouts", "invalid", "--output", str(tmp_path / "absent")]) == 0
    )
    assert not list(tmp_path.iterdir())


def test_cli_budget_bindings_and_standalone_host_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = tmp_path / "run"
    assert (
        main(
            [
                "offline",
                "--enabled",
                "--profile",
                "smoke-v1",
                "--output",
                str(path),
                "--max-dispatches",
                "0",
                "--max-generations",
                "1",
            ]
        )
        == 0
    )
    assert main(["validate", "--enabled", str(path), "--max-generations", "1"]) == 0
    assert main(["validate", "--enabled", str(path), "--max-generations", "2"]) == 2
    assert "cannot be changed" in capsys.readouterr().err
    assert main(["resume", "--enabled", str(path)]) == 2
    assert "current live" in capsys.readouterr().err
    assert main(["report", "--enabled", str(path), "--output", str(tmp_path / "report")]) == 0
    assert main(["cpu", "--enabled"]) == 2
    assert not (path / "private" / "epoch-000001").exists()


def test_actual_pause_resume_matches_uninterrupted_prefix_and_redacts(tmp_path: Path) -> None:
    path = tmp_path / "run"
    first = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=3, enabled=True
    )
    before = _bytes(path)
    continued = artifacts.resume_run(path, host=first.run, max_dispatches=3, enabled=True)
    direct = search.run_offline(profile="smoke-v1", max_dispatches=6, enabled=True)
    assert continued.run.semantic_digest == direct.semantic_digest
    assert len(continued.run.captures) == len(direct.captures)
    assert all((path / p).read_bytes() == data for p, data in before.items())
    assert continued.snapshot.sequence == 1
    assert not hasattr(continued.snapshot.run, "custody")
    report = artifacts.generate_report(path, enabled=True)
    rendered = json.dumps(report.summary) + report.markdown
    for source in continued.run.state.protocol.sources:
        assert source.source_id not in rendered
    assert "authenticate_source" not in rendered and "world" not in rendered
    assert report.summary["confers_authority"] is False
    with pytest.raises(ValueError, match="stale|binding"):
        artifacts.resume_run(path, host=first.run, max_dispatches=1, enabled=True)
    assert not (path / "private" / "epoch-000002").exists()


def test_actual_uncertain_return_is_retained_and_never_replayed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    owner = search.finite.run_episode

    def counted(*args: object, **kwargs: object) -> object:
        nonlocal calls
        result = owner(*args, **kwargs)
        calls += 1
        return result

    def missing(*args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("RAW_PRIVATE_EXCEPTION")

    monkeypatch.setattr(search.finite, "run_episode", counted)
    monkeypatch.setattr(search.finite, "rescore_episode_with_usage", missing)
    path = tmp_path / "uncertain"
    first = artifacts.run_offline(profile="smoke-v1", output_dir=path, enabled=True)
    assert first.run.state.stop_reason == "uncertain_pending" and calls == 1
    assert len(first.run.captures) == 1 and first.run.state.budget.pending.rollouts > 0
    before = _bytes(path)
    second = artifacts.resume_run(path, host=first.run, enabled=True)
    assert calls == 1 and second.run.state.budget == first.run.state.budget
    assert second.run.batches == first.run.batches and _bytes(path) == before
    report = artifacts.generate_report(path, enabled=True)
    assert "RAW_PRIVATE_EXCEPTION" not in json.dumps(report.summary) + report.markdown


def test_exclusive_paths_and_no_effects_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    (tmp_path / "linked").symlink_to(target, target_is_directory=True)

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("execution occurred before exclusive output claim")

    monkeypatch.setattr(search.finite, "run_episode", forbidden)
    for path in (existing, tmp_path / "linked" / "child", tmp_path / ".." / "traversal"):
        with pytest.raises((ValueError, OSError)):
            artifacts.run_offline(profile="smoke-v1", output_dir=path, enabled=True)
    assert not list(target.iterdir())


@pytest.mark.parametrize(
    "corruption", ["duplicate", "unknown", "nan", "oversize", "fifo", "symlink"]
)
def test_corrupt_or_unsafe_artifact_rejects(tmp_path: Path, corruption: str) -> None:
    path = tmp_path / "run"
    artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
    member = path / "manifest.json"
    original = member.read_bytes()
    if corruption == "duplicate":
        member.write_bytes(b'{"format":"x","format":"x"}')
    elif corruption == "unknown":
        data = json.loads(original)
        data["authority"] = True
        member.write_bytes(canonical(data))
    elif corruption == "nan":
        member.write_bytes(b'{"seed":NaN}')
    elif corruption == "oversize":
        member.write_bytes(b" " * 4194305)
    elif corruption == "fifo":
        member.unlink()
        os.mkfifo(member)
    else:
        other = tmp_path / "other.json"
        other.write_bytes(original)
        member.unlink()
        member.symlink_to(other)
    with pytest.raises((ValueError, OSError)):
        artifacts.validate_run(path, enabled=True)


def test_borrowed_capture_and_corrupt_prior_budget_reject_before_serialization(
    tmp_path: Path,
) -> None:
    run = search.run_offline(profile="smoke-v1", max_dispatches=2, enabled=True)
    capture = run.captures[0]
    borrowed = replace(capture.scenario.source, content_digest="f" * 64)
    broken = replace(
        run, captures=(replace(capture, scenario=replace(capture.scenario, source=borrowed)),)
    )
    with pytest.raises(ValueError, match="borrowed"):
        artifacts.write_run(broken, tmp_path / "borrowed", enabled=True)
    assert not (tmp_path / "borrowed").exists()
    object.__setattr__(
        run.state.budget, "charged", replace(run.state.budget.charged, rollouts=999999)
    )
    with pytest.raises(ValueError):
        artifacts.write_run(run, tmp_path / "corrupt", enabled=True)
    assert not (tmp_path / "corrupt").exists()


def test_append_failure_retains_live_evidence_and_blocks_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evaluation.rmro import artifact_store

    path = tmp_path / "run"
    first = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=1, enabled=True
    )
    before = _bytes(path)
    owner = artifact_store.Writer.finish

    def rejected(self: artifact_store.Writer, run: object) -> NoReturn:
        raise OSError("publication unavailable")

    monkeypatch.setattr(artifact_store.Writer, "finish", rejected)
    with pytest.raises(artifacts.ArtifactPublicationError) as failed:
        artifacts.resume_run(path, host=first.run, max_dispatches=1, enabled=True)
    retained = failed.value.returned_run
    assert len(retained.batches) == len(first.run.batches) + 1
    assert all((path / p).read_bytes() == data for p, data in before.items())
    monkeypatch.setattr(artifact_store.Writer, "finish", owner)
    for action in (artifacts.validate_run, artifacts.resume_run):
        with pytest.raises(IncompleteArtifactError, match="cannot replay"):
            action(path, enabled=True)


@pytest.mark.parametrize("axis", ["reward", "trajectory"])
def test_cli_real_budget_reaches_both_complete_roster_declarations(
    tmp_path: Path, axis: str
) -> None:
    path = tmp_path / axis
    assert (
        main(
            [
                "offline",
                "--enabled",
                "--axis",
                axis,
                "--profile",
                "smoke-v1",
                "--output",
                str(path),
                "--budget-rollouts",
                "1",
                "--confirmation-reserve-rollouts",
                "0",
            ]
        )
        == 0
    )
    snapshot = artifacts.validate_run(path, enabled=True)
    assert snapshot.kind == "experiment" and len(snapshot.run.arms) == 5
    assert snapshot.run.plan.protocol.budget.rollouts == 1
    assert not snapshot.run.complete_execution
    assert all(a.not_dispatched_attempts for a in snapshot.run.arms)
    assert snapshot.run.controls.guidance is None and snapshot.run.controls.reversible is None


def test_partial_meta_publication_retains_actual_parent_after_child_start(tmp_path: Path) -> None:
    # Isolate real owner phase boundaries without claiming a complete search or eligibility.
    initial = search.run_offline(profile="smoke-v1", max_dispatches=0, enabled=True)
    runner = initial.custody._runner
    runner.stage = "meta_parent"
    parent = runner.advance(max_dispatches=2, max_members=None)
    assert parent.meta_arms[0].batch is parent.active_batch
    assert len(parent.meta_arms[0].selections) == 1
    path = tmp_path / "meta"
    artifacts.write_run(parent, path, enabled=True)
    restored = artifacts.validate_run(path, enabled=True)
    assert restored.run.meta_arms[0] == parent.meta_arms[0]
    # The native phase fixture starts a child with exact already-returned parent evidence.
    runner.stage, runner.batch, runner.index = "meta_child", None, 0
    runner.phase_selections = {}
    child = runner.advance(max_dispatches=1, max_members=None)
    assert child.meta_arms[0] == parent.meta_arms[0]
    assert child.meta_arms[1].batch is child.active_batch
    second = tmp_path / "child"
    artifacts.write_run(child, second, enabled=True)
    restored_child = artifacts.validate_run(second, enabled=True)
    assert restored_child.run.meta_arms == child.meta_arms
    runner.meta_first["parent"] = 19
    with pytest.raises(ValueError, match="custody"):
        search.advance_search(child.state, child.custody, max_dispatches=0, enabled=True)


def test_reader_binds_directory_identity_and_rejects_extra_entries(tmp_path: Path) -> None:
    from evaluation.rmro import artifact_store

    path = tmp_path / "run"
    artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
    source = artifact_store.ReadRun(path)
    try:
        epoch = path / "private" / "epoch-000000"
        displaced = tmp_path / "displaced"
        epoch.rename(displaced)
        epoch.mkdir()
        for file in displaced.iterdir():
            os.link(file, epoch / file.name)
        with pytest.raises(ValueError, match="directory identity"):
            source.reader.recheck()
    finally:
        source.close()
    (path / "unexpected").write_text("unindexed evidence")
    with pytest.raises(ValueError, match="unexpected"):
        artifacts.validate_run(path, enabled=True)


def test_protected_owner_graph_keeps_plan_capture_observations_and_restrictions() -> None:
    from test_rmro_confirmation import eligible_runner

    from evaluation.rmro import artifact_graph

    # Reuse the confirmation owner's actual bounded fixture, not a default-study claim.
    runner = eligible_runner(count=1)
    prior = runner._publish()
    run = search.advance_search(prior.state, prior.custody, max_members=1, enabled=True)
    assert run.confirmation_plan is not None and run.state.confirmation_exposure
    assert run.state.stop_reason == "uncertain_pending"
    members = []
    reference = artifact_graph.Encoder(members.append).encode(run)
    detached = artifact_graph.Decoder({(x["kind"], x["digest"]): x for x in members}).decode(
        reference
    )
    assert detached.confirmation_plan == run.confirmation_plan
    assert detached.confirmation_observations == run.confirmation_observations
    assert detached.confirmation == run.confirmation
    protected = [c for c in detached.captures if c.phase == "confirmation"]
    assert protected and all(c.scenario.source.restriction == "HIDDEN_EVAL" for c in protected)
    assert not hasattr(detached, "custody")


@pytest.mark.parametrize(
    "option,value",
    [
        ("--budget-rollouts", "0"),
        ("--budget-rollouts", "1000001"),
        ("--budget-elapsed-seconds", "inf"),
        ("--max-depth", "0"),
        ("--max-generations", "33"),
        ("--confirmation-reserve-rollouts", "1000001"),
    ],
)
def test_cli_invalid_budget_fails_before_creating_output(
    tmp_path: Path, option: str, value: str
) -> None:
    path = tmp_path / "invalid"
    assert (
        main(
            [
                "offline",
                "--enabled",
                "--profile",
                "smoke-v1",
                "--output",
                str(path),
                option,
                value,
                "--max-dispatches",
                "0",
            ]
        )
        == 2
    )
    assert not path.exists()


@pytest.mark.parametrize("invalid", ["detached_state", "borrowed_custody"])
def test_detached_equal_state_cannot_borrow_live_custody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    path = tmp_path / "run"
    current = artifacts.run_offline(
        profile="smoke-v1", max_dispatches=0, output_dir=path, enabled=True
    )
    assert current is not None
    snapshot = artifacts.validate_run(path, enabled=True)
    assert snapshot is not None
    detached = snapshot.run
    assert detached.state == current.run.state and detached.state is not current.run.state
    reconstructed = replace(current.run, state=detached.state)
    if invalid == "borrowed_custody":
        foreign = search.run_offline(profile="smoke-v1", max_dispatches=0, enabled=True)
        assert foreign is not None
        reconstructed = replace(current.run, custody=foreign.custody)
    before = _bytes(path)

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("detached state reached proposal execution")

    with monkeypatch.context() as guard:
        guard.setattr(search, "propose", forbidden)
        with pytest.raises(ValueError, match="state/custody"):
            artifacts.resume_run(path, host=reconstructed, max_dispatches=1, enabled=True)
    assert current.run.state.budget.charged.rollouts == 0
    assert _bytes(path) == before and not (path / "private" / "epoch-000001").exists()
    assert artifacts.validate_run(path, enabled=True) is not None
    assert artifacts.generate_report(path, enabled=True) is not None
    continued = artifacts.resume_run(path, host=current.run, max_dispatches=1, enabled=True)
    assert continued is not None and len(continued.run.batches) == 1
    assert all((path / relative).read_bytes() == content for relative, content in before.items())


def test_admitted_unknown_owner_return_keeps_intent_and_blocks_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run"
    first = artifacts.run_offline(
        profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True
    )
    assert first is not None
    before = _bytes(path)
    advance = search.advance_search
    returned = []

    def unreturned(*args: object, **kwargs: object) -> NoReturn:
        result = advance(*args, **kwargs)
        assert result is not None
        returned.append(result)
        raise RuntimeError("owner result unavailable to artifact caller")

    monkeypatch.setattr(search, "advance_search", unreturned)
    with pytest.raises(RuntimeError, match="owner result unavailable"):
        artifacts.resume_run(path, host=first.run, max_dispatches=1, enabled=True)
    assert len(returned) == 1 and len(returned[0].batches) == 1
    assert returned[0].state.budget.charged.proposals > 0
    assert (path / "private" / "epoch-000001" / "intent.json").exists()
    assert not (path / "private" / "epoch-000001" / "checkpoint.json").exists()
    assert all((path / relative).read_bytes() == content for relative, content in before.items())
    with pytest.raises(IncompleteArtifactError, match="cannot replay"):
        artifacts.resume_run(path, host=returned[0], max_dispatches=1, enabled=True)
    assert len(returned) == 1
