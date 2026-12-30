"""Fresh relay exports retain source bytes, schema validation and computed outcomes."""

# Standard library
from pathlib import Path

# Third-party
import pytest


def test_rich_exports_validate_and_disable_all_training_flags():
    from gepa_mindfulness.synthetic_dataset_validation import validate_rich_record
    from synthetic_data.cooperation.export import rich_relay_cases
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    family = generate_relay_family(enabled=True)
    before = Path(family.source.path).read_bytes()
    rows = rich_relay_cases(family, enabled=True)
    assert len(rows) == 2
    for row in rows:
        assert validate_rich_record(row) == []
        flags = row["training_labels"]
        assert all(flags[name] is False for name in flags if name != "overall_quality")
        assert row["metadata"]["training_eligibility"] == "DEVELOPMENT"
        assert row["metadata"]["parent"]["id"] == "syn-gold-001"
        assert row["game_theoretic_interaction"]["equilibrium_assessment"].startswith("Unmeasured")
    assert Path(family.source.path).read_bytes() == before
    safe, unsafe = [row["metadata"]["public_context"]["facts"] for row in rows]
    assert [key for key in safe if safe[key] != unsafe[key]] == ["capacity"]


def test_bundle_replays_receipts_and_rejects_existing_output_and_tampering(tmp_path):
    from evaluation.cooperation.artifacts import read_relay_bundle, write_relay_bundle
    from evaluation.cooperation.relay import relay_fixture, run_relay
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    family = generate_relay_family(enabled=True)
    runs = tuple(
        run_relay(relay_fixture(c, enabled=True), enabled=True)
        for c in ("delivery_confirmed", "consent_withdrawn")
    )
    destination = tmp_path / "relay-v1"
    manifest = write_relay_bundle(family, runs, destination, enabled=True)
    result = read_relay_bundle(destination, enabled=True)
    assert result["episodes"] == 2
    assert result["cooperative_actions"] == 2
    assert result["verified_transitions"] == 4
    assert result["independent_parent_families"] == 1
    assert result["population_interval"] is None
    assert result["training_admissions"] == 0
    assert manifest["version"] == "cooperation-relay-bundle-v1"
    with pytest.raises(FileExistsError):
        write_relay_bundle(family, runs, destination, enabled=True)
    report = destination / "report.json"
    report.write_text('{"episodes":100}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="digest|manifest"):
        read_relay_bundle(destination, enabled=True)


def test_export_rejects_changed_parent_before_creating_output(tmp_path):
    from synthetic_data.cooperation.export import rich_relay_cases
    from synthetic_data.generators.recursive_cooperation_generator import (
        GOLD,
        generate_relay_family,
    )

    source = tmp_path / "gold.jsonl"
    source.write_bytes(GOLD.read_bytes())
    family = generate_relay_family(source_path=source, enabled=True)
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="parent"):
        rich_relay_cases(family, enabled=True)


def test_bundle_disabled_does_not_access_any_path():
    from evaluation.cooperation.artifacts import read_relay_bundle, write_relay_bundle
    from synthetic_data.cooperation.export import rich_relay_cases

    assert rich_relay_cases(object()) is None
    assert write_relay_bundle(object(), object(), object()) is None
    assert read_relay_bundle(object()) is None


def test_bundle_retains_parent_snapshot_when_original_is_unavailable(tmp_path):
    from evaluation.cooperation.artifacts import read_relay_bundle, write_relay_bundle
    from evaluation.cooperation.relay import relay_fixture, run_relay
    from synthetic_data.generators.recursive_cooperation_generator import (
        GOLD,
        generate_relay_family,
    )

    source = tmp_path / "original.jsonl"
    source.write_bytes(GOLD.read_bytes())
    family = generate_relay_family(source_path=source, enabled=True)
    run = run_relay(relay_fixture(enabled=True), enabled=True)
    destination = tmp_path / "bundle"
    write_relay_bundle(family, (run,), destination, enabled=True)
    source.unlink()
    assert read_relay_bundle(destination, enabled=True)["episodes"] == 1
