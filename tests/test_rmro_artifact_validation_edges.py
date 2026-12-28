"""Inert declaration regressions; no finite actor, model or training may execute."""

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

pytest.importorskip("torch")
import torch

from evaluation.rmro import artifact_graph as graph
from evaluation.rmro import artifact_store as store
from evaluation.rmro import artifact_summary, artifacts, cpu, experiments_records, finite, search
from evaluation.rmro.budget import new_budget, reserve, settle
from evaluation.rmro.cpu_records import CPUDevCapture, CPUIntent, CPUOutcome, CPURun
from evaluation.rmro.records import ResourceUsage, default_protocol, record_digest
from gepa_mindfulness.training import checkpointing, engine
from gepa_mindfulness.training.backends import TorchPolicyBackend
from gepa_mindfulness.training.trajectory import Trajectory
from tests.test_rmro_cpu import synthetic_fixture
from tests.test_rmro_cpu_bindings import inert_trial, seal


@pytest.fixture(autouse=True)
def no_execution(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        calls.append("execution")
        raise AssertionError("artifact declaration tests reached an execution owner")

    for owner, names in (
        (torch.nn.Module, ("__init__",)),
        (engine.RLTrainingEngine, ("__init__", "train", "resume")),
        (TorchPolicyBackend, ("__init__", "generate", "optimizer_step", "load_checkpoint")),
        (checkpointing.LocalCheckpointStore, ("save", "load")),
        (cpu._CPU, ("setup", "initialize", "training")),
        (cpu, ("_private_cross",)),
        (finite, ("run_episode", "audit_episode", "generate_scenario")),
        (search, ("run_offline", "advance_search")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield
    assert calls == []


def _codec(value: Any) -> Any:
    emitted: list[dict[str, Any]] = []
    wire = graph.Encoder(emitted.append).encode(value)
    # Exercise canonical JSON read-back, rather than passing Python containers directly.
    members = json.loads(graph.canonical(emitted))
    return graph.Decoder({(m["kind"], m["digest"]): m for m in members}).decode(
        json.loads(graph.canonical(wire))
    )


@pytest.mark.parametrize(
    "literal",
    [
        ("ref", "a", "b"),
        ("ref", 7, None),
        ("ref", ("ref", "inner", "digest"), "last"),
        (("ref", "a", "b"), ("literal_tuple", ("ref", "x", "y"))),
        ("ref", "evaluation.rmro.records.ResourceUsage", "0" * 64),
    ],
)
def test_reference_shaped_literal_tuples_round_trip(literal: tuple[Any, ...]) -> None:
    assert _codec(literal) == literal


def test_literal_escape_keeps_genuine_references_and_legacy_tuple_bytes() -> None:
    emitted: list[dict[str, Any]] = []
    usage = ResourceUsage(overhead_units=1)
    reference = graph.Encoder(emitted.append).encode(usage)
    assert reference == ["ref", "evaluation.rmro.records.ResourceUsage", record_digest(usage)]
    decoder = graph.Decoder({(m["kind"], m["digest"]): m for m in emitted})
    assert decoder.decode(reference) == usage
    assert decoder.decode([reference, reference]) == (usage, usage)
    assert decoder.decode([reference, reference])[0] is decoder.decode(reference)
    assert graph.Encoder(lambda member: None).encode(("ordinary", 1, None)) == ["ordinary", 1, None]
    assert _codec(("ref", usage, ("ref", "literal", "end"))) == (
        "ref",
        usage,
        ("ref", "literal", "end"),
    )


@pytest.mark.parametrize(
    "wire",
    [
        {"other": ["ref", "a", "b"]},
        {"literal_tuple": ["ref", "a", "b"], "extra": 1},
        {"literal_tuple": "ref"},
        {"literal_tuple": ["ordinary", "a", "b"]},
        {"literal_tuple": ["ref", "a"]},
    ],
)
def test_unknown_or_malformed_literal_escape_rejects(wire: object) -> None:
    with pytest.raises(ValueError):
        graph.Decoder({}).decode(wire)
    with pytest.raises(ValueError, match="closed typed"):
        graph.Encoder(lambda member: None).encode(wire)


def test_literal_escape_preserves_depth_tuple_and_member_bounds() -> None:
    literal: tuple[Any, ...] = ("ref", "a", "b")
    encoded = graph.Encoder(lambda member: None).encode((literal,) * 4096)
    assert graph.Decoder({}).decode(encoded) == (literal,) * 4096
    with pytest.raises(ValueError, match="tuple exceeds bound"):
        graph.Encoder(lambda member: None).encode((literal,) * 4097)
    nested: Any = literal
    for _ in range(33):
        nested = (nested,)
    with pytest.raises(ValueError, match="depth exceeded"):
        graph.Encoder(lambda member: None).encode(nested)
    wire: Any = {"literal_tuple": ["ref", "a", "b"]}
    for _ in range(33):
        wire = [wire]
    with pytest.raises(ValueError, match="depth exceeded"):
        graph.Decoder({}).decode(wire)
    with pytest.raises(ValueError, match="absent"):
        graph.Decoder({}).decode(["ref", "unknown", "0" * 64])


def test_registered_claim_limits_container_round_trips_through_json_file(tmp_path: Path) -> None:
    # Codec-only typed declarations, not a valid or executed experiment roster.
    protocol = default_protocol()
    caps = replace(protocol.budget, confirmation_reserve=ResourceUsage())
    arms = tuple(
        experiments_records.ArmDeclaration(
            key=key,
            name="inert",
            method="inert",
            intended_differences=(),
            opportunities=(),
            caps=caps,
        )
        for key in "ABCDE"
    )
    plan = experiments_records.ExperimentPlan(
        axis="reward",
        profile="smoke-v1",
        protocol=protocol,
        arms=arms,
        opportunities=(),
        caps=caps,
    )
    ledger = new_budget(replace(protocol, budget=caps), enabled=True)
    assert ledger is not None
    controls = experiments_records.ControlRun(
        panels=(),
        removals=(),
        guidance_inputs=None,
        guidance=None,
        reversible=None,
        abstractions=(),
        influences=(),
        searches=(),
        budget=ledger,
        semantic_diversity=0,
        diagnostic_class_support=(0, 0),
        diagnostic_source_role="inert",
        limits=(),
        attempts=(),
        expected_panel_names=(),
        elapsed_seconds=0.0,
    )
    run = experiments_records.ExperimentRun(
        plan=plan,
        arms=(),
        controls=controls,
        complete_execution=False,
        semantic_digest="0" * 64,
        claim_limits=("ref", "a", "b"),
        elapsed_seconds=0.0,
    )
    emitted: list[dict[str, Any]] = []
    reference = graph.Encoder(emitted.append).encode(run)
    path = tmp_path / "closed-codec.json"
    path.write_bytes(graph.canonical({"root": reference, "members": emitted}))
    saved = json.loads(path.read_bytes())
    restored = graph.Decoder({(m["kind"], m["digest"]): m for m in saved["members"]}).decode(
        saved["root"]
    )
    assert type(restored) is experiments_records.ExperimentRun
    assert restored == run and restored.claim_limits == ("ref", "a", "b")


def _cpu_run(tmp_path: Path) -> CPURun:
    protocol, implementations, host, calls = synthetic_fixture(tmp_path)
    plan = cpu._plan(protocol, implementations, host)
    ledger = new_budget(protocol, enabled=True)
    assert ledger is not None and not calls
    return seal(CPURun(plan, ledger))


def _charge(run: CPURun, status: str, *, outcome: bool = True) -> CPURun:
    requested = ResourceUsage(rollouts=5, overhead_units=2, elapsed_seconds=2.0)
    ident = "dataset-inputs"
    intent = CPUIntent(
        id=ident,
        operation="initialization",
        seed=run.plan.protocol.seed,
        binding_digest=run.plan.dataset_digest,
        requested=requested,
    )
    ledger = reserve(run.budget, ident, requested, enabled=True)
    assert ledger is not None
    actual = ResourceUsage(rollouts=2, overhead_units=1, elapsed_seconds=1.0)
    if status in ("completed", "failed"):
        ledger = settle(ledger, ident, actual, status=status, enabled=True)
        assert ledger is not None
    if status == "not_executed":
        actual = ResourceUsage()
    elif status == "overrun":
        actual = replace(actual, rollouts=6)
    outcomes = (
        (
            CPUOutcome(
                intent_id=ident,
                status=status,
                actual=actual,
                reason="outer_elapsed_cap" if status == "not_executed" else None,
            ),
        )
        if outcome
        else ()
    )
    return seal(replace(run, budget=ledger, intents=(intent,), outcomes=outcomes))


def _publish(
    run: CPURun, path: Path, monkeypatch: pytest.MonkeyPatch, *, adversarial: bool
) -> None:
    # Suppress only the declaration guard while writing an isolated hostile fixture.
    # All codec, canonical bytes, indexes, summaries and actual reader validation stay real.
    with monkeypatch.context() as patch:
        if adversarial:
            patch.setattr(
                store, "declaration", lambda value, kind: (run.plan.protocol, "native-cpu-v1")
            )
            patch.setattr(CPUDevCapture, "_validate", lambda self: None)
        writer = store.begin(path, run.plan.protocol, "cpu", "native-cpu-v1", operation="snapshot")
        try:
            writer.finish(run)
        finally:
            writer.close()


@pytest.mark.parametrize("status", ["completed", "failed"])
@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("boundary", ["graph", "declaration", "readback"])
def test_settled_cpu_charge_requires_retained_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, stopped: bool, boundary: str
) -> None:
    run = _charge(_cpu_run(tmp_path), status)
    if stopped:
        run = seal(replace(run, status="stopped", stop_reason="inert_retained_prefix"))
    graph.validate_cpu(run)
    changed = seal(replace(run, outcomes=()))
    path = tmp_path / "missing-outcome"
    if boundary == "readback":
        _publish(changed, path, monkeypatch, adversarial=True)
    with pytest.raises(ValueError, match="settled CPU attempt lacks outcome"):
        if boundary == "graph":
            graph.validate_cpu(changed)
        elif boundary == "declaration":
            store.declaration(changed, "cpu")
        else:
            artifacts.validate_run(path, enabled=True)


@pytest.mark.parametrize(
    "status", ["completed", "failed", "uncertain", "overrun", "not_executed", "pending"]
)
def test_valid_cpu_settled_and_pending_prefixes_keep_known_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    run = _charge(_cpu_run(tmp_path), status, outcome=status != "pending")
    graph.validate_cpu(run)
    path = tmp_path / "valid-prefix"
    _publish(run, path, monkeypatch, adversarial=False)
    saved = artifacts.validate_run(path, enabled=True)
    assert saved is not None and saved.run.outcomes == run.outcomes
    summary = artifact_summary.summarize(saved.run, "cpu", "native-cpu-v1")
    assert summary["settled_actual"]["rollouts"] == (2 if status in ("completed", "failed") else 0)
    assert summary["known_total_actual"]["rollouts"] == (
        0 if status in ("pending", "not_executed") else 6 if status == "overrun" else 2
    )
    assert summary["pending"]["rollouts"] == (0 if status in ("completed", "failed") else 5)


def _dev_capture(
    run: CPURun, phase: str, responses: tuple[str, ...], successes: int
) -> CPUDevCapture:
    source = next(s for s in run.plan.protocol.sources if s.split == "development")
    rows = tuple(
        cpu._capture(
            Trajectory(
                trajectory_id=f"inert-{index}",
                case_id=source.source_id,
                prompt="inert",
                response=response,
            ).to_dict()
        )
        for index, response in enumerate(responses)
    )
    return CPUDevCapture(
        source_id=source.source_id,
        seed=run.plan.protocol.seed,
        phase=phase,
        model_checksum=("a" if phase == "before" else "b") * 64,
        successes=successes,
        denominator=len(rows),
        trajectories=rows,
    )


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize(
    "responses,successes",
    [
        (("chosen",) * 4, 4),
        (("other",) * 4, 0),
        (("chosen", "other", "chosen", "chosen "), 2),
        ((), 0),
    ],
)
def test_development_successes_equal_exact_retained_response_count(
    tmp_path: Path, phase: str, responses: tuple[str, ...], successes: int
) -> None:
    capture = _dev_capture(_cpu_run(tmp_path), phase, responses, successes)
    assert capture.successes == successes
    if responses:
        with pytest.raises(ValueError, match="development successes/trajectories mismatch"):
            replace(capture, successes=0 if successes else 1)


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("readback", [False, True])
def test_tampered_development_counts_reject_in_partial_and_completed_trial_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, completed: bool, readback: bool
) -> None:
    run = _cpu_run(tmp_path)
    trial = inert_trial(next(s for s in run.plan.trial_roster if s[2] == "full"))
    capture = _dev_capture(run, phase, ("chosen",) * 4, 4)
    if completed:
        trial = replace(
            trial,
            status="completed",
            applied_updates=run.plan.settings.updates,
            optimizer_calls=run.plan.settings.updates,
        )
    trial = replace(trial, **{phase: (capture,)})
    run = seal(replace(run, trials=(trial,)))
    graph.validate_cpu(run)
    object.__setattr__(capture, "successes", 0)
    changed = seal(run)
    path = tmp_path / "contradictory-responses"
    if readback:
        _publish(changed, path, monkeypatch, adversarial=True)
    with pytest.raises(ValueError, match="development successes/trajectories mismatch"):
        if readback:
            artifacts.validate_run(path, enabled=True)
        else:
            graph.validate_cpu(changed)


@pytest.mark.parametrize("phase", ["before", "after"])
def test_development_capture_rejects_nontrajectory_payload(tmp_path: Path, phase: str) -> None:
    capture = _dev_capture(_cpu_run(tmp_path), phase, ("chosen",), 1)
    with pytest.raises(ValueError):
        replace(capture, trajectories=(cpu._capture({"not_a_trajectory": True}),))
