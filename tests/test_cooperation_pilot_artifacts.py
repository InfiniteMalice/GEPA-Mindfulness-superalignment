"""Pilot bundles retain immutable source snapshots and recomputable private captures."""

# Standard library
import hashlib
import importlib
import json
from copy import deepcopy
from pathlib import Path

# Third-party
import pytest

# Local
from evaluation.causal_records import content_digest
from evaluation.cooperation.pilots import run_debugging_pilot
from evaluation.rmro.artifact_graph import canonical
from synthetic_data.generators.cooperation_workload import run_generation_workload
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.pilot_artifacts")


@pytest.fixture(scope="module", params=["debugging", "generation"])
def result(request):
    runner = run_debugging_pilot if request.param == "debugging" else run_generation_workload
    return runner(enabled=True)


def test_bundles_round_trip_and_preserve_source_bytes(tmp_path, result):
    path = tmp_path / "fresh"
    api().write_pilot_bundle(result, path, enabled=True)
    assert api().read_pilot_bundle(path, enabled=True) == result["report"]
    capture = result["capture"]
    reference = capture if "source" in capture else capture["families"][0]["family"]
    assert (path / "private" / "source.jsonl").read_bytes() == Path(
        reference["source"]["path"]
    ).read_bytes()
    assert len(list((path / "private").glob("capture-*.json"))) in (96, 100)
    assert all(p.stat().st_size < 4 * 1024 * 1024 for p in path.rglob("*") if p.is_file())
    with pytest.raises(FileExistsError):
        api().write_pilot_bundle(result, path, enabled=True)


def test_writer_rejects_report_claims_not_recomputed_from_receipts(tmp_path, result):
    changed = deepcopy(result)
    changed["report"]["training_admissions"] = 1
    path = tmp_path / "false-report"
    with pytest.raises(ValueError, match="report"):
        api().write_pilot_bundle(changed, path, enabled=True)
    assert not path.exists()


def test_reader_rejects_changed_report_source_and_extra_files(tmp_path, result):
    for kind in ("report", "report_with_new_hash", "source", "extra"):
        path = tmp_path / kind
        api().write_pilot_bundle(result, path, enabled=True)
        if kind.startswith("report"):
            report = json.loads((path / "report.json").read_text())
            report["training_admissions"] = 1
            (path / "report.json").write_bytes(canonical(report))
            if kind == "report_with_new_hash":
                manifest = json.loads((path / "manifest.json").read_text())
                manifest["members"]["report.json"] = hashlib.sha256(canonical(report)).hexdigest()
                (path / "manifest.json").write_bytes(canonical(manifest))
        elif kind == "source":
            with (path / "private" / "source.jsonl").open("ab") as stream:
                stream.write(b"\n")
        else:
            (path / "private" / "unexpected").write_text("untracked")
        with pytest.raises(ValueError):
            api().read_pilot_bundle(path, enabled=True)


def test_source_changed_since_capture_is_rejected_before_output_creation(tmp_path):
    result = run_debugging_pilot(enabled=True)
    reference = result["capture"]
    original = Path(reference["source"]["path"]).read_bytes()
    moved = tmp_path / "source.jsonl"
    moved.write_bytes(original + b"\n")
    reference["source"]["path"] = str(moved)
    target = tmp_path / "rejected"
    with pytest.raises(ValueError, match="source|snapshot"):
        api().write_pilot_bundle(result, target, enabled=True)
    assert not target.exists()


@pytest.mark.parametrize("label", ["REGRESSION", "HIDDEN_EVAL"])
def test_writer_rederives_nested_restrictions_from_source_bytes(tmp_path, result, label):
    changed = deepcopy(result)
    capture = changed["capture"]
    references = [capture] if "source" in capture else [r["family"] for r in capture["families"]]
    reference = references[0]
    lines = Path(reference["source"]["path"]).read_bytes().splitlines()
    index = reference["source"]["line"] - 1
    row = json.loads(lines[index])
    row.setdefault("metadata", {})["restriction_review"] = [{"training_eligibility": label}]
    lines[index] = canonical(row)
    data = b"\n".join(lines) + b"\n"
    source_path = tmp_path / "restricted.jsonl"
    source_path.write_bytes(data)
    for reference in references:
        reference["source"]["path"] = str(source_path)
        reference["source"]["content_digest"] = content_digest(row)
        reference["source_file_digest"] = hashlib.sha256(data).hexdigest()
    target = tmp_path / "rejected"
    with pytest.raises(ValueError, match="restriction"):
        api().write_pilot_bundle(changed, target, enabled=True)
    assert not target.exists()


def test_reader_rejects_coherent_false_work_report_with_new_member_hashes(tmp_path):
    result = run_generation_workload(enabled=True)
    target = tmp_path / "changed-work"
    api().write_pilot_bundle(result, target, enabled=True)
    for path in (target / "private").glob("capture-*.json"):
        row = json.loads(path.read_bytes())
        row["family"]["writer_calls"] = 0
        row["family"]["cost_units"] = 40
        path.write_bytes(canonical(row))
    report = json.loads((target / "report.json").read_bytes())
    report["writer_calls"] = 0
    report["generation_cost_units"] = 4000
    for cohort in report["cohorts"].values():
        cohort["writer_calls"] = 0
    (target / "report.json").write_bytes(canonical(report))
    manifest = json.loads((target / "manifest.json").read_bytes())
    for name in manifest["members"]:
        manifest["members"][name] = hashlib.sha256((target / name).read_bytes()).hexdigest()
    (target / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError):
        api().read_pilot_bundle(target, enabled=True)


def test_reader_rejects_restricted_snapshot_after_coherent_digest_updates(tmp_path, result):
    target = tmp_path / "restricted-snapshot"
    api().write_pilot_bundle(result, target, enabled=True)
    header_path = target / "private" / "header.json"
    header = json.loads(header_path.read_bytes())
    paths = (
        [header_path] if "source" in header else sorted((target / "private").glob("capture-*.json"))
    )
    first = json.loads(paths[0].read_bytes())
    reference = first if "source" in first else first["family"]
    source_path = target / "private" / "source.jsonl"
    lines = source_path.read_bytes().splitlines()
    index = reference["source"]["line"] - 1
    row = json.loads(lines[index])
    row.setdefault("metadata", {})["training_eligibility"] = "HIDDEN_EVAL"
    lines[index] = canonical(row)
    data = b"\n".join(lines) + b"\n"
    source_path.write_bytes(data)
    for path in paths:
        record = json.loads(path.read_bytes())
        reference = record if "source" in record else record["family"]
        reference["source"]["content_digest"] = content_digest(row)
        reference["source_file_digest"] = hashlib.sha256(data).hexdigest()
        path.write_bytes(canonical(record))
    manifest = json.loads((target / "manifest.json").read_bytes())
    for name in manifest["members"]:
        manifest["members"][name] = hashlib.sha256((target / name).read_bytes()).hexdigest()
    (target / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError, match="restriction"):
        api().read_pilot_bundle(target, enabled=True)


def test_reader_uses_retained_snapshot_after_original_source_path_disappears(tmp_path):
    result = run_debugging_pilot(enabled=True)
    reference = result["capture"]
    moved = tmp_path / "movable-source.jsonl"
    moved.write_bytes(Path(reference["source"]["path"]).read_bytes())
    reference["source"]["path"] = str(moved)
    target = tmp_path / "portable"
    api().write_pilot_bundle(result, target, enabled=True)
    moved.unlink()
    assert api().read_pilot_bundle(target, enabled=True) == result["report"]


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_disabled_bundle_operations_ignore_inputs_and_paths(enabled):
    for operation in (
        lambda: api().write_pilot_bundle(Poison(), Poison(), enabled=enabled),
        lambda: api().read_pilot_bundle(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
