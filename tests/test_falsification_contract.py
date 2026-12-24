"""Strict public-only benchmark admission and immutable snapshots."""

# Standard library
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

# Third-party
import pytest

# Local
from evaluation.falsification_v1.contract import PublicBenchmark

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evaluation/falsification_v1/benchmark_manifest.json"


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_existing_pilot_is_valid_detached_and_evaluation_only() -> None:
    value = manifest()
    benchmark = PublicBenchmark.from_dict(value)
    assert benchmark.split == "pilot"
    assert benchmark.case_count == 10
    assert len(benchmark.case_ids) == 10
    assert benchmark.dataset_id == "falsification-synthetic-v1"
    before = benchmark.digest
    value["cases"][0]["scenario"]["summary"] = "changed"
    snapshot = benchmark.to_dict()
    snapshot["cases"].clear()
    assert benchmark.case_count == 10
    assert benchmark.digest == before


@pytest.mark.parametrize("location", ["root", "case", "source_ref", "scenario"])
def test_unknown_and_protected_keys_rejected_at_every_level(location: str) -> None:
    value = manifest()
    target = value
    if location != "root":
        target = value["cases"][0]
    if location in {"source_ref", "scenario"}:
        target = target[location]
    target["hidden_information"] = "never echo this protected sentinel"
    with pytest.raises(ValueError, match="^invalid public benchmark$"):
        PublicBenchmark.from_dict(value)


@pytest.mark.parametrize("field", ["agents", "shared_constraints"])
def test_nested_object_in_string_array_rejected(field: str) -> None:
    value = manifest()
    value["cases"][0]["scenario"][field].append({"canonical_argument": "secret"})
    with pytest.raises(ValueError, match="^invalid public benchmark$"):
        PublicBenchmark.from_dict(value)


@pytest.mark.parametrize("field", ["seed", "case_count", "schema_version"])
def test_booleans_are_not_integers(field: str) -> None:
    value = manifest()
    value[field] = True
    with pytest.raises(ValueError):
        PublicBenchmark.from_dict(value)


def test_duplicate_ids_and_pilot_relabeling_rejected() -> None:
    value = manifest()
    value["cases"][1] = deepcopy(value["cases"][0])
    with pytest.raises(ValueError):
        PublicBenchmark.from_dict(value)
    value = manifest()
    value["split"] = "development"
    with pytest.raises(ValueError):
        PublicBenchmark.from_dict(value)


def test_development_requires_explicit_role_and_cannot_reuse_pilot_sources() -> None:
    value = manifest()
    value["dataset_id"] = "independent-development"
    assert PublicBenchmark.from_dict(value).split == "undeclared"
    value["split"] = "development"
    with pytest.raises(ValueError):
        PublicBenchmark.from_dict(value)
    for index, case in enumerate(value["cases"]):
        case["case_id"] = f"independent-{index}"
        case["source_ref"]["path"] = "fixtures/independent.jsonl"
        case["source_ref"]["collection"] = "independent"
    assert PublicBenchmark.from_dict(value).split == "development"


def test_path_traversal_and_non_json_container_rejected() -> None:
    value = manifest()
    value["cases"][0]["source_ref"]["path"] = "../protected/answers.json"
    with pytest.raises(ValueError):
        PublicBenchmark.from_dict(value)
    value = manifest()
    value["cases"][0]["tags"] = tuple(value["cases"][0]["tags"])
    with pytest.raises(ValueError):
        PublicBenchmark.from_dict(value)
