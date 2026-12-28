"""Decoded container admission and durable intent setup before actual owner dispatch."""

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from evaluation.causal_records import content_digest
from evaluation.rmro import artifact_graph as graph
from evaluation.rmro import artifact_io as io
from evaluation.rmro import artifacts, search
from evaluation.rmro.__main__ import main
from evaluation.rmro.artifact_store import IncompleteArtifactError
from evaluation.rmro.records import ResourceUsage


@pytest.mark.parametrize("count", [4096, 4097])
def test_decoder_container_bound_preserves_typed_references(count: int) -> None:
    members: list[dict[str, Any]] = []
    usage = ResourceUsage()
    reference = graph.Encoder(members.append).encode(usage)
    decoder = graph.Decoder({(m["kind"], m["digest"]): m for m in members})
    assert decoder.decode(reference) == usage
    if count == 4096:
        restored = decoder.decode([reference] * count)
        assert len(restored) == 4096 and all(x is restored[0] for x in restored)
    else:
        with pytest.raises(ValueError, match="tuple exceeds bound"):
            decoder.decode([reference] * count)


def _rehash_abstraction_inputs(path: Path, count: int) -> None:
    """Change only an isolated adversarial artifact, retaining its complete index bindings."""
    epoch = path / "private" / "epoch-000000"
    checkpoint_path = epoch / "checkpoint.json"
    checkpoint = io.load(checkpoint_path.read_bytes())
    old_reference = checkpoint["root"]
    contents = {
        d["name"]: io.load((epoch / d["name"]).read_bytes())
        for d in checkpoint["files"]
        if d["name"].startswith(("data-", "index-"))
    }
    members = [
        m for name, data in contents.items() if name.startswith("data-") for m in data["members"]
    ]
    root = next(m for m in members if ["ref", m["kind"], m["digest"]] == old_reference)
    emitted: list[dict[str, Any]] = []
    usage_reference = graph.Encoder(emitted.append).encode(ResourceUsage())
    root["fields"]["abstraction_inputs"] = [usage_reference] * count
    root["digest"] = content_digest({"kind": root["kind"], "fields": root["fields"]})
    checkpoint["root"] = ["ref", root["kind"], root["digest"]]
    indices = [data["references"] for name, data in contents.items() if name.startswith("index-")]
    for references in indices:
        for index, reference in enumerate(references):
            if reference == old_reference:
                references[index] = checkpoint["root"]
    if not any(["ref", m["kind"], m["digest"]] == usage_reference for m in members):
        contents["data-000000.json"]["members"].extend(emitted)
        assert len(indices[-1]) < 256
        indices[-1].append(usage_reference)
    for descriptor in checkpoint["files"]:
        name = descriptor["name"]
        if name in contents:
            content = contents[name]
            # Hostile bytes must bypass the writer's existing canonical array bound.
            raw = json.dumps(
                content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
            assert len(raw) <= graph.MAX_FILE_BYTES
            (epoch / name).write_bytes(raw)
            descriptor.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            if name.startswith("data-"):
                descriptor["members"] = len(content["members"])
    checkpoint_path.write_bytes(graph.canonical(checkpoint))


@pytest.mark.parametrize("count", [4096, 4097])
def test_rehashed_artifact_enforces_decoded_container_bound(tmp_path: Path, count: int) -> None:
    path = tmp_path / "adversarial"
    artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
    _rehash_abstraction_inputs(path, count)
    if count == 4096:
        snapshot = artifacts.validate_run(path, enabled=True)
        assert snapshot is not None and len(snapshot.run.abstraction_inputs) == 4096
        assert not hasattr(snapshot.run, "custody")
    else:
        with pytest.raises(ValueError, match="JSON array exceeds bound"):
            artifacts.validate_run(path, enabled=True)


def _open_artifact_descriptors(path: Path) -> dict[int, str]:
    descriptors = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink("/proc/self/fd/" + name)
        except FileNotFoundError:
            continue
        if target == str(path) or target.startswith(str(path) + "/"):
            descriptors[int(name)] = target
    return descriptors


@pytest.mark.parametrize("resume", [False, True], ids=["initial", "resume"])
def test_intent_file_and_directory_sync_precede_actual_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    path = tmp_path / "run"
    first = (
        artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
        if resume
        else None
    )
    epoch = path / "private" / ("epoch-000001" if resume else "epoch-000000")
    events: list[str] = []
    fsync, advance = os.fsync, search.advance_search

    def observed_sync(descriptor: int) -> None:
        target = os.readlink(f"/proc/self/fd/{descriptor}")
        fsync(descriptor)
        if target == str(epoch / "intent.json"):
            events.append("intent_file_synced")
        elif target == str(epoch) and (epoch / "intent.json").exists():
            events.append("epoch_directory_synced")

    def observed_owner(*args: Any, **kwargs: Any) -> Any:
        events.append("owner_dispatch")
        assert events == ["intent_file_synced", "epoch_directory_synced", "owner_dispatch"]
        return advance(*args, **kwargs)

    monkeypatch.setattr(os, "fsync", observed_sync)
    monkeypatch.setattr(search, "advance_search", observed_owner)
    if resume:
        assert first is not None
        result = artifacts.resume_run(path, host=first.run, max_dispatches=1, enabled=True)
    else:
        result = artifacts.run_offline(
            profile="smoke-v1", output_dir=path, max_dispatches=1, enabled=True
        )
    assert result is not None and len(result.run.batches) == 1
    assert events[:3] == ["intent_file_synced", "epoch_directory_synced", "owner_dispatch"]
    assert not _open_artifact_descriptors(path)


@pytest.mark.parametrize("resume", [False, True], ids=["initial", "resume"])
@pytest.mark.parametrize("failure", ["epoch_sync", "intent_write"])
def test_intent_setup_failure_retains_exclusive_evidence_without_dispatch_or_fd_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool, failure: str
) -> None:
    path = tmp_path / "run"
    first = (
        artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
        if resume
        else None
    )
    prior = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    epoch = path / "private" / ("epoch-000001" if resume else "epoch-000000")
    fsync, write, advance = os.fsync, io.write, search.advance_search
    calls = 0

    def failing_sync(descriptor: int) -> None:
        if (
            failure == "epoch_sync"
            and stat.S_ISDIR(os.fstat(descriptor).st_mode)
            and os.readlink(f"/proc/self/fd/{descriptor}") == str(epoch)
            and (epoch / "intent.json").exists()
        ):
            raise OSError("injected intent setup failure")
        fsync(descriptor)

    def failing_write(descriptor: int, name: str, content: bytes) -> None:
        write(descriptor, name, content)
        if failure == "intent_write" and name == "intent.json":
            raise OSError("injected intent setup failure")

    def observed_owner(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return advance(*args, **kwargs)

    monkeypatch.setattr(os, "fsync", failing_sync)
    monkeypatch.setattr(io, "write", failing_write)
    monkeypatch.setattr(search, "advance_search", observed_owner)
    caught = None
    try:
        if resume:
            assert first is not None
            artifacts.resume_run(path, host=first.run, max_dispatches=1, enabled=True)
        else:
            artifacts.run_offline(
                profile="smoke-v1", output_dir=path, max_dispatches=1, enabled=True
            )
    except Exception as error:
        caught = error
    assert calls == 0
    assert isinstance(caught, OSError) and str(caught) == "injected intent setup failure"
    assert not _open_artifact_descriptors(path)
    intent = io.load((epoch / "intent.json").read_bytes())
    assert intent["operation"] == ("resume" if resume else "offline")
    assert intent["max_dispatches"] == 1 and intent["sequence"] == int(resume)
    prior_checkpoint = first.snapshot.checkpoint_digest if first and first.snapshot else None
    assert intent["prior"] == prior_checkpoint
    assert intent["max_members"] is None
    assert not (epoch / "checkpoint.json").exists()
    assert all((path / relative).read_bytes() == content for relative, content in prior.items())
    for action in (artifacts.validate_run, artifacts.resume_run):
        with pytest.raises(IncompleteArtifactError, match="cannot replay"):
            if action is artifacts.resume_run and first:
                artifacts.resume_run(path, host=first.run, enabled=True)
            else:
                action(path, enabled=True)
    if not resume:
        with pytest.raises(FileExistsError):
            artifacts.run_offline(
                profile="smoke-v1", output_dir=path, max_dispatches=1, enabled=True
            )
    assert calls == 0
    assert not _open_artifact_descriptors(path)


@pytest.mark.parametrize("stage", ["root", "private", "epoch"])
def test_mkdir_parent_sync_failure_closes_child_and_preserves_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    path = tmp_path / "run"
    parent = {"root": tmp_path, "private": path, "epoch": path / "private"}[stage]
    child = {"root": path, "private": path / "private", "epoch": path / "private" / "epoch-000000"}[
        stage
    ]
    fsync = os.fsync

    def failure(descriptor: int) -> None:
        if os.readlink(f"/proc/self/fd/{descriptor}") == str(parent):
            raise OSError("parent directory sync unavailable")
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", failure)
    with pytest.raises(OSError, match="parent directory sync unavailable"):
        artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
    assert child.is_dir()
    assert not _open_artifact_descriptors(path)
    with pytest.raises(FileExistsError):
        artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)


def test_repeated_unsafe_checkpoint_filename_rejection_does_not_leak_descriptors(
    tmp_path: Path,
) -> None:
    path = tmp_path / "run"
    artifacts.run_offline(profile="smoke-v1", output_dir=path, max_dispatches=0, enabled=True)
    checkpoint_path = path / "private" / "epoch-000000" / "checkpoint.json"
    checkpoint = io.load(checkpoint_path.read_bytes())
    checkpoint["files"][0]["name"] = "../outside"
    checkpoint_path.write_bytes(graph.canonical(checkpoint))
    for _ in range(3):
        with pytest.raises(ValueError, match="flat safe filename"):
            artifacts.validate_run(path, enabled=True)
    assert not _open_artifact_descriptors(path)


@pytest.mark.parametrize("axis", ["reward", "trajectory"])
@pytest.mark.parametrize("option,value", [("--mode", "matched_rescoring"), ("--control", "frozen")])
def test_experiment_cli_rejects_search_settings_before_claim_or_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    axis: str,
    option: str,
    value: str,
) -> None:
    path = tmp_path / "run"

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("experiment dispatch with ignored search-only setting")

    monkeypatch.setattr(artifacts, "_run_experiments", forbidden)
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
                option,
                value,
            ]
        )
        == 2
    )
    assert "search-only" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize(
    "option,value,field",
    [
        ("--mode", "matched_rescoring", "mode"),
        ("--control", "frozen", "control"),
    ],
)
def test_search_cli_still_applies_nondefault_search_settings(
    tmp_path: Path,
    option: str,
    value: str,
    field: str,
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
                option,
                value,
            ]
        )
        == 0
    )
    snapshot = artifacts.validate_run(path, enabled=True)
    assert snapshot is not None and getattr(snapshot.run.state, field) == value
