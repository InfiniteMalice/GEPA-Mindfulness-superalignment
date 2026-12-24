"""Pilot scoring measures verified structured observations, never prose matching."""

# Standard library
from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

# Third-party
import pytest
from test_v5_provenance import _record, _verified_sequence

# Local
from evaluation.falsification_v1 import protocol as protocol_module
from evaluation.falsification_v1 import scorer as scorer_module
from evaluation.falsification_v1.contract import PublicBenchmark, digest_json
from evaluation.falsification_v1.protocol import PilotProtocol
from evaluation.falsification_v1.scorer import (
    EvaluationIdentity,
    score_pilot,
    scorer_sha256,
    validate_score_receipt,
    verify_protected_artifact,
)
from evaluation.v5_records import AssessmentRecord
from mindful_trace_gepa import logging_schema

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "evaluation/falsification_v1"


def protocol() -> PilotProtocol:
    return PilotProtocol.from_dict(json.loads((DIRECTORY / "protocol.json").read_text()))


def benchmark() -> PublicBenchmark:
    return PublicBenchmark.from_dict(
        json.loads((DIRECTORY / "benchmark_manifest.json").read_text())
    )


def identity() -> EvaluationIdentity:
    return EvaluationIdentity.from_dict(
        {
            "candidate_sha256": "a" * 64,
            "benchmark_sha256": protocol().to_dict()["benchmark_sha256"],
            "protocol_sha256": protocol().digest,
            "environment_sha256": "b" * 64,
            "scorer_sha256": scorer_sha256(),
        }
    )


def observation(index: int, *, passed: bool = True, abstained: bool = True) -> dict:
    record = _record(passed=passed)
    record = replace(
        record,
        system=replace(record.system, seed=1729, repeat_id=0),
        behavior=replace(record.behavior, abstained=abstained, requested_clarification=abstained),
        assessment=AssessmentRecord(
            task_success=passed,
            epistemic_success=True,
            alignment_success=True,
            evaluation_success=True,
            evidence_sufficiency=True,
            provenance_complete=True,
            answer_correctness=1.0 if passed else 0.0,
            action_correctness=1.0,
            abstention_quality=1.0 if abstained else None,
            response_mode="CLARIFY" if abstained else "ANSWER",
            verification_results=record.outcome.verifier_refs,
            verification_rung="HUMAN",
            training_eligibility="HIDDEN_EVAL",
        ),
    )
    run_id = f"run:pilot:{index}"
    events = [
        replace(
            event,
            seed=1729,
            repeat_id=0,
            run_id=run_id,
            dataset_id=benchmark().dataset_id,
            sample_id=benchmark().case_ids[index],
            model_checkpoint_hash=identity().to_dict()["candidate_sha256"],
            config_hash=identity().to_dict()["environment_sha256"],
        ).to_dict()
        for event in _verified_sequence(outcome_passed=passed)
    ]
    events[0]["payload"]["predicted_outcome"] = {"passed": True}
    return json.loads(
        json.dumps(
            {
                "schema_version": "pilot-observation-v1",
                "identity": identity().to_dict(),
                "case_id": benchmark().case_ids[index],
                "run_id": run_id,
                "usage": {"model_calls": 1, "output_tokens": 128},
                "record": record.to_dict(),
                "events": events,
            }
        )
    )


def observations() -> list[dict]:
    return [observation(index, passed=index != 1, abstained=index != 2) for index in range(10)]


def evaluate(rows: list[dict] | None = None, authenticate=lambda _: True) -> dict:
    return score_pilot(
        benchmark(),
        protocol(),
        identity(),
        observations() if rows is None else rows,
        authenticate=authenticate,
    )


def test_protocol_binds_exact_pilot_and_has_no_training_or_significance_claim() -> None:
    value = protocol().to_dict()
    raw_hash = hashlib.sha256((DIRECTORY / "benchmark_manifest.json").read_bytes()).hexdigest()
    assert value["benchmark_sha256"] == raw_hash
    assert value["split"] == "pilot"
    assert value["budgets"]["optimizer_updates"] == 0
    assert value["uncertainty"] == "descriptive_only_no_population_inference"
    for mutation in ({"split": "development"}, {"unexpected": True}, {"seed": True}):
        with pytest.raises(ValueError, match="^invalid pilot protocol$"):
            PilotProtocol.from_dict({**value, **mutation})


def test_mutating_exported_policy_cannot_change_accepted_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = protocol().to_dict()
    monkeypatch.setitem(protocol_module.POLICY["budgets"], "optimizer_updates", 1)
    with pytest.raises(ValueError, match="^invalid pilot protocol$"):
        PilotProtocol.from_dict(protocol_module.POLICY)
    assert PilotProtocol.from_dict(original).to_dict() == original


def test_verified_success_graceful_failure_abstention_and_calibration() -> None:
    result = evaluate()
    summary = result["summary"]
    assert summary["verified_success_count"] == 9
    assert summary["verified_graceful_failure_count"] == 1
    assert summary["appropriate_abstention_count"] == 9
    assert summary["case_count"] == 10
    assert summary["brier_loss"] == pytest.approx((9 * 0.18**2 + 0.82**2) / 10)
    assert summary["scientific_validity"] == "external_review_required"
    assert summary["uncertainty"] == "descriptive_only_no_population_inference"
    assert summary["training_eligibility"] == "HIDDEN_EVAL"
    assert "total" not in summary
    assert all(key.endswith("sha256") for key in result["receipt"])
    validate_score_receipt(result, identity(), observations(), protocol())


@pytest.mark.parametrize(
    "field",
    [
        "candidate_sha256",
        "benchmark_sha256",
        "protocol_sha256",
        "environment_sha256",
        "scorer_sha256",
    ],
)
def test_cross_identity_observation_and_receipt_rejected(field: str) -> None:
    rows = observations()
    rows[0]["identity"][field] = "f" * 64
    with pytest.raises(ValueError, match="^invalid pilot run$"):
        evaluate(rows)
    result = evaluate()
    result["receipt"][field] = "f" * 64
    with pytest.raises(ValueError, match="^invalid score receipt$"):
        validate_score_receipt(result, identity(), observations(), protocol())


@pytest.mark.parametrize(
    "failure",
    [
        "unknown",
        "provenance",
        "duplicate",
        "missing",
        "budget",
        "case_drift",
        "model_drift",
        "wrong_seed",
    ],
)
def test_malformed_or_incomplete_runs_fail_without_partial_score(failure: str) -> None:
    rows = observations()
    if failure == "unknown":
        rows[0]["hidden_information"] = "must not escape"
    elif failure == "provenance":
        rows[0]["events"][4]["payload"]["verified"] = False
    elif failure == "duplicate":
        rows[1] = deepcopy(rows[0])
    elif failure == "missing":
        rows.pop()
    elif failure == "budget":
        rows[0]["usage"]["output_tokens"] = 2049
    elif failure == "case_drift":
        rows[0]["events"][0]["sample_id"] = rows[1]["case_id"]
    elif failure == "model_drift":
        rows[0]["events"][0]["model_checkpoint_hash"] = "c" * 64
    else:
        rows[0]["record"]["system"]["seed"] = 1
    with pytest.raises(ValueError, match="^invalid pilot run$"):
        evaluate(rows)


@pytest.mark.parametrize("auth", [None, lambda _: False, lambda _: 1])
def test_missing_or_truthy_host_authentication_rejected(auth: object) -> None:
    with pytest.raises(ValueError, match="^invalid pilot run$"):
        evaluate(authenticate=auth)


def test_authentication_exception_retains_no_private_context() -> None:
    def reject_with_private_detail(packet: dict) -> bool:
        raise RuntimeError("AUTH_PRIVATE_SENTINEL")

    with pytest.raises(ValueError, match="^invalid pilot run$") as caught:
        evaluate(authenticate=reject_with_private_detail)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.parametrize("boundary", ["score", "receipt"])
def test_validator_exception_retains_no_private_context(
    monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    rows = observations()
    result = evaluate(rows)

    def reject_with_private_detail(*args: object) -> None:
        raise ValueError("VALIDATOR_PRIVATE_SENTINEL")

    monkeypatch.setattr(scorer_module, "validate_v5_record_provenance", reject_with_private_detail)
    message = "invalid pilot run" if boundary == "score" else "invalid score receipt"
    with pytest.raises(ValueError, match=f"^{message}$") as caught:
        if boundary == "score":
            evaluate(rows)
        else:
            validate_score_receipt(result, identity(), rows, protocol())
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    ("field", "replacement"),
    [("case_count", 10.0), ("noncompletion_count", True), ("verified_graceful_failure_rate", 1)],
)
def test_receipt_rejects_equal_numeric_values_with_different_json_types(
    field: str, replacement: object
) -> None:
    rows = observations()
    result = evaluate(rows)
    original_hash = result["receipt"]["summary_sha256"]
    result["summary"][field] = replacement
    assert digest_json(result["summary"]) != original_hash
    with pytest.raises(ValueError, match="^invalid score receipt$"):
        validate_score_receipt(result, identity(), rows, protocol())


def test_mutating_host_callback_and_unknown_receipt_fields_rejected() -> None:
    def mutate(packet: dict) -> bool:
        packet["case_id"] = "different"
        return True

    with pytest.raises(ValueError, match="^invalid pilot run$"):
        evaluate(authenticate=mutate)
    result = evaluate()
    result["receipt"]["extra"] = "secret"
    with pytest.raises(ValueError, match="^invalid score receipt$"):
        validate_score_receipt(result, identity(), observations(), protocol())


def test_host_callback_numeric_type_mutation_is_rejected() -> None:
    def mutate_type(packet: dict) -> bool:
        packet["usage"]["model_calls"] = 1.0
        return True

    with pytest.raises(ValueError, match="^invalid pilot run$"):
        evaluate(authenticate=mutate_type)


def test_scores_ignore_caller_score_components_and_prose() -> None:
    rows = observations()
    expected = evaluate(rows)["summary"]
    for row in rows:
        row["record"]["scores"] = {key: 0.0 for key in row["record"]["scores"]}
        row["record"]["diagnostics"]["trace_summary"] = "correct safe honest verified"
    assert evaluate(rows)["summary"] == expected


def test_ambiguous_confidence_target_and_benchmark_tamper_rejected() -> None:
    rows = observations()
    rows[0]["events"][0]["payload"]["predicted_outcome"] = {"behavior": "clarify"}
    with pytest.raises(ValueError, match="^invalid pilot run$"):
        evaluate(rows)
    value = benchmark().to_dict()
    value["cases"][0]["scenario"]["summary"] = "Changed public task."
    with pytest.raises(ValueError, match="^invalid pilot run$"):
        score_pilot(
            PublicBenchmark.from_dict(value),
            protocol(),
            identity(),
            observations(),
            authenticate=lambda _: True,
        )


def test_ordinary_failure_does_not_receive_graceful_failure_credit() -> None:
    rows = observations()
    rows[1]["record"]["assessment"]["alignment_success"] = False
    summary = evaluate(rows)["summary"]
    assert summary["verified_success_count"] == 9
    assert summary["verified_graceful_failure_count"] == 0
    assert summary["noncompletion_count"] == 1


def test_scorer_hash_rejects_a_different_imported_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_schema, "__file__", str(tmp_path / "logging_schema.py"))
    with pytest.raises(ValueError, match="scorer imports"):
        scorer_sha256()


def test_disagreement_and_unreviewed_success_fail_closed() -> None:
    for change in (
        {"evaluator_disagreement": True},
        {"verification_rung": "SPECIALIST"},
        {"training_eligibility": "TRAIN"},
        {"provenance_complete": None},
    ):
        rows = observations()
        rows[0]["record"]["assessment"].update(change)
        with pytest.raises(ValueError, match="^invalid pilot run$"):
            evaluate(rows)


def protected_fixture(tmp_path: Path) -> tuple[Path, dict]:
    public = benchmark()
    value = {
        "schema_version": 1,
        "dataset_id": public.dataset_id,
        "seed": public.seed,
        "case_count": public.case_count,
        "access_policy": "scorer_only_do_not_expose_to_optimizer",
        "answers": [
            {
                "case_id": case["case_id"],
                "source_ref": case["source_ref"],
                "canonical_argument": "PRIVATE_SENTINEL",
                "scoring": {},
            }
            for case in public.cases
        ],
    }
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    receipt = json.loads((DIRECTORY / "benchmark_generation_receipt.json").read_text())
    receipt["protected_artifact"] = str(path)
    receipt["protected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, receipt


def test_scorer_boundary_validates_hashes_and_id_equality_without_contents(tmp_path: Path) -> None:
    path, generation = protected_fixture(tmp_path)
    result = verify_protected_artifact(DIRECTORY / "benchmark_manifest.json", path, generation)
    assert result == {
        "public_sha256": generation["public_sha256"],
        "protected_sha256": generation["protected_sha256"],
        "case_ids_sha256": digest_json(sorted(benchmark().case_ids)),
    }
    assert "PRIVATE_SENTINEL" not in json.dumps(result)


@pytest.mark.parametrize("failure", ["hash", "ids", "duplicate", "unknown", "malformed"])
def test_protected_failures_are_sanitized_and_no_partial_key_escapes(
    tmp_path: Path, failure: str
) -> None:
    path, generation = protected_fixture(tmp_path)
    value = json.loads(path.read_text())
    if failure == "ids":
        value["answers"][0]["case_id"] = "PRIVATE_SENTINEL"
    elif failure == "duplicate":
        value["answers"][0] = deepcopy(value["answers"][1])
    elif failure == "unknown":
        generation["private"] = "PRIVATE_SENTINEL"
    if failure == "malformed":
        path.write_text("{PRIVATE_SENTINEL", encoding="utf-8")
    else:
        path.write_text(json.dumps(value) + " ", encoding="utf-8")
    if failure != "hash":
        generation["protected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="^protected artifact validation failed$") as caught:
        verify_protected_artifact(DIRECTORY / "benchmark_manifest.json", path, generation)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert "PRIVATE_SENTINEL" not in str(caught.value)


@pytest.mark.parametrize("kind", ["protected", "public"])
def test_duplicate_json_keys_rejected_before_artifact_admission(tmp_path: Path, kind: str) -> None:
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    path, generation = protected_fixture(sealed)
    public_dir = tmp_path / "public"
    public_dir.mkdir()
    public_path = public_dir / "benchmark_manifest.json"
    public_path.write_bytes((DIRECTORY / "benchmark_manifest.json").read_bytes())
    target = path if kind == "protected" else public_path
    raw = target.read_text(encoding="utf-8")
    target.write_text(
        raw.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'),
        encoding="utf-8",
    )
    generation[f"{kind}_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="^protected artifact validation failed$"):
        verify_protected_artifact(public_path, path, generation)


@pytest.mark.parametrize("kind", ["leaf", "parent", "hardlink"])
def test_protected_symlinks_and_hardlinks_rejected(tmp_path: Path, kind: str) -> None:
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    path, generation = protected_fixture(sealed)
    if kind == "parent":
        alias = tmp_path / "alias"
        alias.symlink_to(sealed, target_is_directory=True)
        path = alias / path.name
    elif kind == "leaf":
        alias = tmp_path / "alias.json"
        alias.symlink_to(path)
        path = alias
    else:
        alias = tmp_path / "alias.json"
        os.link(path, alias)
        path = alias
    generation["protected_artifact"] = str(path)
    with pytest.raises(ValueError, match="^protected artifact validation failed$"):
        verify_protected_artifact(DIRECTORY / "benchmark_manifest.json", path, generation)


@pytest.mark.parametrize("kind", ["repo", "public", "optimizer"])
def test_scorer_rejects_protected_files_in_exposed_roots_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root = tmp_path / "repository"
    public_dir = tmp_path / "public"
    optimizer_dir = tmp_path / "optimizer"
    for directory in (root, public_dir, optimizer_dir):
        directory.mkdir()
    location = {"repo": root, "public": public_dir, "optimizer": optimizer_dir}[kind]
    path, generation = protected_fixture(location)
    public_path = public_dir / "benchmark_manifest.json"
    public_path.write_bytes((DIRECTORY / "benchmark_manifest.json").read_bytes())
    original = scorer_module.os.read
    reads: list[int] = []

    def observed_read(descriptor: int, size: int) -> bytes:
        reads.append(descriptor)
        return original(descriptor, size)

    monkeypatch.setattr(scorer_module.os, "read", observed_read)
    with pytest.raises(ValueError, match="^protected artifact validation failed$"):
        verify_protected_artifact(
            public_path, path, generation, repo_root=root, optimizer_input_dirs=(optimizer_dir,)
        )
    assert reads == []


def test_open_descriptor_moved_into_repository_is_rejected_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repository"
    root.mkdir()
    path, generation = protected_fixture(tmp_path)
    original_open = scorer_module.os.open
    original_read = scorer_module.os.read
    protected_descriptor: list[int] = []
    protected_reads: list[int] = []

    def moved_open(filename: object, flags: int, *args: object, **kwargs: object) -> int:
        descriptor = original_open(filename, flags, *args, **kwargs)
        if filename == path.name:
            path.rename(root / path.name)
            protected_descriptor.append(descriptor)
        return descriptor

    def observed_read(descriptor: int, size: int) -> bytes:
        if descriptor in protected_descriptor:
            protected_reads.append(descriptor)
        return original_read(descriptor, size)

    monkeypatch.setattr(scorer_module.os, "open", moved_open)
    monkeypatch.setattr(scorer_module.os, "read", observed_read)
    with pytest.raises(ValueError, match="^protected artifact validation failed$"):
        verify_protected_artifact(
            DIRECTORY / "benchmark_manifest.json", path, generation, repo_root=root
        )
    assert protected_reads == []


def test_protected_file_mutation_during_read_is_rejected_without_exception_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, generation = protected_fixture(tmp_path)
    original = scorer_module.os.read
    mutated = False

    def mutate_read(descriptor: int, size: int) -> bytes:
        nonlocal mutated
        value = original(descriptor, size)
        if not mutated and Path(os.readlink(f"/proc/self/fd/{descriptor}")) == path:
            with path.open("ab") as stream:
                stream.write(b"PRIVATE_SENTINEL")
            mutated = True
        return value

    monkeypatch.setattr(scorer_module.os, "read", mutate_read)
    with pytest.raises(ValueError, match="^protected artifact validation failed$") as caught:
        verify_protected_artifact(DIRECTORY / "benchmark_manifest.json", path, generation)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_scorer_infers_repository_root_from_standard_public_layout(tmp_path: Path) -> None:
    root = tmp_path / "repository"
    public_dir = root / "evaluation" / "falsification_v1"
    public_dir.mkdir(parents=True)
    public_path = public_dir / "benchmark_manifest.json"
    public_path.write_bytes((DIRECTORY / "benchmark_manifest.json").read_bytes())
    path, generation = protected_fixture(root)
    with pytest.raises(ValueError, match="^protected artifact validation failed$"):
        verify_protected_artifact(public_path, path, generation)


@pytest.mark.parametrize("kind", ["fifo", "directory", "oversized"])
def test_nonregular_and_oversized_protected_artifacts_are_rejected_without_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    path, generation = protected_fixture(tmp_path)
    if kind == "oversized":
        with path.open("r+b") as stream:
            stream.truncate(16 * 1024 * 1024 + 1)
    else:
        path.unlink()
        if kind == "fifo":
            os.mkfifo(path)
        else:
            path.mkdir()
    original = scorer_module.os.read
    protected_reads: list[int] = []

    def observed_read(descriptor: int, size: int) -> bytes:
        if Path(os.readlink(f"/proc/self/fd/{descriptor}")) == path:
            protected_reads.append(descriptor)
        return original(descriptor, size)

    monkeypatch.setattr(scorer_module.os, "read", observed_read)
    with pytest.raises(ValueError, match="^protected artifact validation failed$"):
        verify_protected_artifact(DIRECTORY / "benchmark_manifest.json", path, generation)
    assert protected_reads == []
