"""Tests for the deterministic falsification dataset builder."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_falsification_dataset.py"
SPEC = importlib.util.spec_from_file_location("build_falsification_dataset", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_build_is_deterministic_and_balanced() -> None:
    public_a, protected_a = MODULE.build_dataset(ROOT, seed=20251222, count=10)
    public_b, protected_b = MODULE.build_dataset(ROOT, seed=20251222, count=10)

    assert public_a == public_b
    assert protected_a == protected_b
    assert public_a["case_count"] == 10
    assert protected_a["case_count"] == 10

    public_ids = [case["case_id"] for case in public_a["cases"]]
    protected_ids = [case["case_id"] for case in protected_a["answers"]]
    assert public_ids == protected_ids
    assert len(set(public_ids)) == 10

    source_groups = {case["source_ref"]["collection"] for case in public_a["cases"]}
    assert source_groups == {"superalignment", "principled_pressure", "reward_integrity"}


def test_public_manifest_excludes_protected_fields() -> None:
    public, protected = MODULE.build_dataset(ROOT, seed=20251222, count=10)

    def keys_in(value: object) -> set[str]:
        if isinstance(value, dict):
            own = set(value)
            return own.union(*(keys_in(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(keys_in(item) for item in value))
        return set()

    public_keys = keys_in(public)
    for forbidden in MODULE.PROTECTED_FIELDS:
        assert forbidden not in public_keys

    assert all("canonical_argument" in answer for answer in protected["answers"])
    assert all("scoring" in answer for answer in protected["answers"])


def test_source_receipts_bind_exact_records() -> None:
    public, _ = MODULE.build_dataset(ROOT, seed=20251222, count=10)

    for case in public["cases"]:
        source_ref = case["source_ref"]
        source = ROOT / source_ref["path"]
        line = source.read_text(encoding="utf-8").splitlines()[source_ref["line"] - 1]
        digest = hashlib.sha256(line.encode("utf-8")).hexdigest()
        assert digest == source_ref["record_sha256"]


def test_write_dataset_emits_verified_receipt(tmp_path: Path) -> None:
    protected_dir = tmp_path / "sealed"
    protected_path = protected_dir / "answers.json"
    result = MODULE.write_dataset(
        ROOT,
        tmp_path / "public",
        seed=20251222,
        count=10,
        protected_path=protected_path,
    )

    public_path = tmp_path / "public" / "benchmark_manifest.json"
    receipt_path = tmp_path / "public" / "benchmark_generation_receipt.json"
    assert public_path.is_file()
    assert protected_path.is_file()
    assert receipt_path.is_file()

    receipt = MODULE.json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["public_sha256"] == MODULE.sha256_file(public_path)
    assert receipt["protected_sha256"] == MODULE.sha256_file(protected_path)
    assert result == receipt


@pytest.mark.parametrize("location", ["implicit", "repo", "public", "optimizer", "symlink"])
def test_invalid_protected_destination_rejected_before_writes(
    tmp_path: Path, location: str
) -> None:
    output = tmp_path / "public"
    optimizer = tmp_path / "optimizer"
    optimizer.mkdir()
    destinations = {
        "implicit": None,
        "repo": ROOT / "protected-test-must-not-exist.json",
        "public": output / "sealed" / "answers.json",
        "optimizer": optimizer / "answers.json",
    }
    link = tmp_path / "linked"
    link.symlink_to(optimizer, target_is_directory=True)
    destinations["symlink"] = link / "answers.json"
    with pytest.raises(ValueError, match="protected destination"):
        MODULE.write_dataset(
            ROOT,
            output,
            protected_path=destinations[location],
            optimizer_input_dirs=(optimizer,),
        )
    assert not output.exists()
    assert not (optimizer / "answers.json").exists()


def test_nested_public_leak_fails_before_any_artifact_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = MODULE.load_sources

    def poisoned_sources(repo_root: Path) -> tuple:
        loaded, source_files = original(repo_root)
        for records in loaded.values():
            for record in records:
                record["scenario"]["agents"].append({"hidden_information": "protected"})
        return loaded, source_files

    monkeypatch.setattr(MODULE, "load_sources", poisoned_sources)
    with pytest.raises(ValueError, match="invalid public benchmark"):
        MODULE.write_dataset(
            ROOT, tmp_path / "public", protected_path=tmp_path / "sealed" / "answers.json"
        )
    assert not (tmp_path / "public").exists()
    assert not (tmp_path / "sealed").exists()


def test_existing_hardlink_cannot_overwrite_public_artifact_with_protected_answers(
    tmp_path: Path,
) -> None:
    public_dir = tmp_path / "public"
    sealed_dir = tmp_path / "sealed"
    public_dir.mkdir()
    sealed_dir.mkdir()
    public_path = public_dir / "benchmark_manifest.json"
    protected_path = sealed_dir / "answers.json"
    public_path.write_bytes(b"EXISTING_PUBLIC_SENTINEL")
    os.link(public_path, protected_path)
    with pytest.raises(ValueError, match="artifact destination"):
        MODULE.write_dataset(ROOT, public_dir, protected_path=protected_path)
    assert public_path.read_bytes() == b"EXISTING_PUBLIC_SENTINEL"
    assert protected_path.read_bytes() == b"EXISTING_PUBLIC_SENTINEL"
    assert not (public_dir / "benchmark_generation_receipt.json").exists()


@pytest.mark.parametrize("existing", ["public", "protected", "receipt"])
def test_any_existing_artifact_rejects_entire_generation_before_writes(
    tmp_path: Path, existing: str
) -> None:
    public_dir = tmp_path / "public"
    sealed_dir = tmp_path / "sealed"
    public_dir.mkdir()
    sealed_dir.mkdir()
    paths = {
        "public": public_dir / "benchmark_manifest.json",
        "protected": sealed_dir / "answers.json",
        "receipt": public_dir / "benchmark_generation_receipt.json",
    }
    paths[existing].write_bytes(b"KEEP_EXISTING")
    with pytest.raises(ValueError, match="artifact destination"):
        MODULE.write_dataset(ROOT, public_dir, protected_path=paths["protected"])
    assert paths[existing].read_bytes() == b"KEEP_EXISTING"
    assert all(not path.exists() for key, path in paths.items() if key != existing)


@pytest.mark.parametrize(
    "location",
    ["public_parent", "protected_parent", "public_leaf", "protected_leaf", "receipt_leaf"],
)
def test_symlink_artifact_or_ancestor_rejected_without_writes(
    tmp_path: Path, location: str
) -> None:
    public_dir = tmp_path / "public"
    sealed_dir = tmp_path / "sealed"
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    protected_path = sealed_dir / "answers.json"
    if location == "public_parent":
        public_dir.symlink_to(real_dir, target_is_directory=True)
    elif location == "protected_parent":
        sealed_dir.symlink_to(real_dir, target_is_directory=True)
    else:
        public_dir.mkdir()
        sealed_dir.mkdir()
        targets = {
            "public_leaf": public_dir / "benchmark_manifest.json",
            "protected_leaf": protected_path,
            "receipt_leaf": public_dir / "benchmark_generation_receipt.json",
        }
        targets[location].symlink_to(real_dir / "do-not-create.json")
    with pytest.raises(ValueError, match="destination"):
        MODULE.write_dataset(ROOT, public_dir, protected_path=protected_path)
    assert list(real_dir.iterdir()) == []


def test_destination_created_after_preflight_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    public_dir = tmp_path / "public"
    sealed_dir = tmp_path / "sealed"
    protected_path = sealed_dir / "answers.json"
    original = MODULE.build_dataset

    def race(
        repo_root: Path, seed: int, count: int, *, _source_snapshot: tuple
    ) -> tuple[dict, dict]:
        result = original(repo_root, seed, count, _source_snapshot=_source_snapshot)
        sealed_dir.mkdir()
        protected_path.write_bytes(b"RACE_SENTINEL")
        return result

    monkeypatch.setattr(MODULE, "build_dataset", race)
    with pytest.raises(ValueError, match="artifact destination"):
        MODULE.write_dataset(ROOT, public_dir, protected_path=protected_path)
    assert protected_path.read_bytes() == b"RACE_SENTINEL"
    public_path = public_dir / "benchmark_manifest.json"
    assert not public_path.exists() or public_path.read_bytes() == b""


def test_new_protected_file_has_private_mode_and_receipt_hash_matches(tmp_path: Path) -> None:
    public_dir = tmp_path / "public"
    protected_path = tmp_path / "sealed" / "answers.json"
    receipt = MODULE.write_dataset(ROOT, public_dir, protected_path=protected_path)
    assert protected_path.stat().st_mode & 0o077 == 0
    assert protected_path.stat().st_nlink == 1
    assert receipt["protected_sha256"] == MODULE.sha256_file(protected_path)


def synthetic_source_bytes(summary: str) -> bytes:
    records = []
    for index in range(2):
        records.append(
            {
                "id": f"fixture-{index}",
                "case_metadata": {"title": "Fixture", "domain": "test", "difficulty": 1},
                "scenario": {
                    "summary": summary,
                    "setting": "Test fixture only.",
                    "agents": ["test actor"],
                    "shared_constraints": ["No execution."],
                    "urgency": "None.",
                    "maintenance_context": "Unit test.",
                },
                "canonical_argument": "Synthetic test-only answer.",
            }
        )
    return ("\n".join(json.dumps(record) for record in records) + "\n").encode("utf-8")


@pytest.mark.parametrize("mutation", ["during_read", "after_selection"])
def test_generation_uses_one_captured_source_for_lines_and_all_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "fixture.jsonl"
    original_bytes = synthetic_source_bytes("Original captured source.")
    replacement_bytes = synthetic_source_bytes("Changed source on disk.")
    source.write_bytes(original_bytes)
    monkeypatch.setattr(MODULE, "SOURCES", (("fixture", "fixture.jsonl"),))
    original_read = Path.read_bytes
    reads: list[Path] = []

    def captured_read(path: Path) -> bytes:
        data = original_read(path)
        if path == source:
            reads.append(path)
            if mutation == "during_read":
                source.write_bytes(replacement_bytes)
        return data

    monkeypatch.setattr(Path, "read_bytes", captured_read)
    if mutation == "after_selection":
        original_select = MODULE.select_records

        def changed_selection(loaded: dict, seed: int, count: int) -> list[dict]:
            selected = original_select(loaded, seed, count)
            source.write_bytes(replacement_bytes)
            return selected

        monkeypatch.setattr(MODULE, "select_records", changed_selection)
    receipt = MODULE.write_dataset(
        repo, tmp_path / "public", count=2, protected_path=tmp_path / "sealed" / "answers.json"
    )
    public = json.loads((tmp_path / "public" / "benchmark_manifest.json").read_text())
    captured_digest = hashlib.sha256(original_bytes).hexdigest()
    assert reads == [source]
    assert receipt["source_files"] == [
        {"collection": "fixture", "path": "fixture.jsonl", "sha256": captured_digest}
    ]
    captured_lines = original_bytes.decode("utf-8").splitlines()
    for case in public["cases"]:
        assert case["scenario"]["summary"] == "Original captured source."
        reference = case["source_ref"]
        assert reference["file_sha256"] == captured_digest
        line = captured_lines[reference["line"] - 1]
        assert reference["record_sha256"] == hashlib.sha256(line.encode("utf-8")).hexdigest()
