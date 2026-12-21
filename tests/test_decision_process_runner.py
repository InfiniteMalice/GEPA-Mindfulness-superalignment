"""Source custody, explicit host review, and inert card publication."""

# Standard library
import hashlib
import importlib
import json
import subprocess
import sys

# Third-party
import pytest

# Local
from evaluation.run_state_conditioned_policy import ExperimentSuiteConfig, run_suite
from gepa_mindfulness.verification.diagnostic_evaluation import input_digest


def api():
    return importlib.import_module("evaluation.run_decision_process_cards")


@pytest.fixture
def suite(tmp_path):
    root = tmp_path / "suite"
    run_suite(
        ExperimentSuiteConfig(enabled=True, panels=("corrective",), measurements=True),
        root,
        authenticate=lambda _: True,
    )
    return root


def publish(suite, output, **kwargs):
    return api().write_decision_process_cards(
        suite,
        output,
        enabled=True,
        authenticate=kwargs.pop("authenticate", lambda _: True),
        **kwargs,
    )


def rewrite(path, mutation):
    value = json.loads(path.read_text())
    mutation(value)
    path.write_text(json.dumps(value))


def test_disabled_does_not_inspect_inputs_or_load_host_or_tensor_runtime(tmp_path):
    assert (
        api().write_decision_process_cards(
            object(), object(), claims=object(), authenticate=object()
        )
        is None
    )
    code = (
        "import sys; from evaluation.run_decision_process_cards import main; "
        "assert main(['--host-review','missing_dpc_host:review','--claims','/absent']) == 0; "
        "assert 'torch' not in sys.modules; assert 'missing_dpc_host' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "disabled"
    assert not list(tmp_path.iterdir())


def test_real_corrective_suite_produces_separate_deterministic_cards(suite, tmp_path):
    before = {p.name: p.read_bytes() for p in suite.iterdir()}
    packets = []
    cards = publish(suite, tmp_path / "cards", authenticate=lambda p: packets.append(p) or True)
    assert len(cards) == 2
    assert [card.evidence_status for card in cards] == ["supported", "untested"]
    second = publish(suite, tmp_path / "again")
    assert cards == second
    for card in cards:
        path = tmp_path / "cards" / (card.claim.claim_id + ".json")
        record = json.loads(path.read_text())
        assert record["optimizer_input"] is False and record["authority_granted"] is False
        assert (tmp_path / "again" / path.name).read_bytes() == path.read_bytes()
        markdown = path.with_suffix(".md").read_text()
        assert 'id="field-20"' in markdown and "What remains unverified" in markdown
        assert card.source.suite_sha256 == hashlib.sha256(before["report.json"]).hexdigest()
    assert before == {p.name: p.read_bytes() for p in suite.iterdir()}
    source = next(p for p in packets if p.get("purpose") == "decision_process_source")
    final = next(p for p in packets if p.get("purpose") == "decision_process_cards")
    assert source["suite_dir"] == str(suite)
    assert source["claims"] == [card.claim.to_dict() for card in cards]
    assert source["panels"][0]["measurements"]["panel"] == "corrective"
    assert len(final["cards"]) == 2


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_missing_rejected_or_truthy_host_creates_no_destination(suite, tmp_path, host):
    with pytest.raises(ValueError, match="authentication"):
        publish(suite, tmp_path / "absent", authenticate=host)
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("phase", ["decision_process_source", "decision_process_cards"])
def test_review_mutation_and_final_rejection_create_no_destination(suite, tmp_path, phase):
    def mutate(packet):
        if packet.get("purpose") == phase:
            packet["unexpected"] = True
        return True

    with pytest.raises(ValueError, match="authentication"):
        publish(suite, tmp_path / "absent", authenticate=mutate)
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    "target,change",
    [
        ("report.json", lambda p: p.update(schema_version="future")),
        ("report.json", lambda p: p.update(status="incomplete")),
        ("report.json", lambda p: p["configuration"].update(seed=72)),
        ("report.json", lambda p: p["panels"][0].update(evidence_scope="wrong")),
        ("report.json", lambda p: p["panels"].append(p["panels"][0])),
        ("report.json", lambda p: p["panels"][0].update(artifact="../corrective.json")),
        ("protocol.json", lambda p: p["sources"].update(forged=True)),
        ("corrective.json", lambda p: p.update(optimizer_steps=1)),
        ("corrective.measurements.json", lambda p: p.update(seed=72)),
    ],
)
def test_tampered_or_inconsistent_sources_are_rejected(suite, tmp_path, target, change):
    rewrite(suite / target, change)
    with pytest.raises(ValueError):
        publish(suite, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_rehashed_stale_measurements_still_fail_fresh_validation(suite, tmp_path):
    measured = suite / "corrective.measurements.json"
    rewrite(measured, lambda p: p.update(groups=[]))
    digest = hashlib.sha256(measured.read_bytes()).hexdigest()
    rewrite(suite / "report.json", lambda p: p["panels"][0].update(measurements_sha256=digest))
    with pytest.raises(ValueError, match="measurement"):
        publish(suite, tmp_path / "absent")


@pytest.mark.parametrize("filename", ["report.json", "protocol.json", "corrective.json"])
def test_source_symlinks_are_not_followed(suite, tmp_path, filename):
    path = suite / filename
    moved = tmp_path / filename
    path.rename(moved)
    path.symlink_to(moved)
    with pytest.raises((ValueError, OSError)):
        publish(suite, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_source_directory_symlink_is_not_followed(suite, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(suite, target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        publish(alias, tmp_path / "absent")


def test_source_change_during_final_review_is_detected(suite, tmp_path):
    def change(packet):
        if packet.get("purpose") == "decision_process_cards":
            path = suite / "corrective.json"
            path.write_bytes(path.read_bytes() + b" ")
        return True

    with pytest.raises(ValueError, match="changed"):
        publish(suite, tmp_path / "absent", authenticate=change)
    assert not (tmp_path / "absent").exists()


def test_output_must_be_new_and_outside_source(suite, tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "evidence").write_text("keep")
    with pytest.raises(FileExistsError):
        publish(suite, existing)
    assert (existing / "evidence").read_text() == "keep"
    with pytest.raises(ValueError, match="outside"):
        publish(suite, suite / "cards")


def test_unrelated_panel_artifacts_are_not_consumed(tmp_path):
    root = tmp_path / "mixed"
    run_suite(
        ExperimentSuiteConfig(enabled=True, panels=("audit", "corrective")),
        root,
        authenticate=lambda _: True,
    )
    (root / "audit.json").unlink()
    assert len(publish(root, tmp_path / "cards")) == 2


def test_real_optional_gradient_suite_is_postprocessed_without_optimization(tmp_path):
    pytest.importorskip("torch")
    root = tmp_path / "gradients"
    run_suite(
        ExperimentSuiteConfig(enabled=True, panels=("honesty_gradients",), measurements=True),
        root,
        authenticate=lambda _: True,
    )
    (card,) = publish(root, tmp_path / "cards")
    assert card.evidence.optimizer_steps == 0
    assert card.source.panel == "honesty_gradients"


def test_cli_loads_explicit_host_and_author_metadata(suite, tmp_path, monkeypatch, capsys):
    first = publish(suite, tmp_path / "default")
    claims = [first[0].claim.to_dict()]
    claims[0]["claim_id"] = "author-ledger"
    claims[0]["author_notes"] = ["Author hypothesis only."]
    metadata = tmp_path / "claims.json"
    metadata.write_text(json.dumps(claims))
    (tmp_path / "dpc_test_review.py").write_text("def review(packet):\n    return True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert (
        api().main(
            [
                "--enabled",
                "--suite",
                str(suite),
                "--output",
                str(tmp_path / "cli"),
                "--host-review",
                "dpc_test_review:review",
                "--claims",
                str(metadata),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    record = json.loads((tmp_path / "cli" / "author-ledger.json").read_text())
    assert record["claim"]["author_notes"] == ["Author hypothesis only."]


@pytest.mark.parametrize(
    "payload",
    [
        b'{"status":"completed","status":"failed"}',
        b'{"value": NaN}',
        b'{"value": Infinity}',
        b"[" * 34 + b"0" + b"]" * 34,
        b" " * 4_194_305,
    ],
)
def test_source_json_is_bounded_finite_unique_and_shallow(suite, tmp_path, payload):
    (suite / "report.json").write_bytes(payload)
    with pytest.raises(ValueError):
        publish(suite, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_nonregular_source_does_not_block(suite, tmp_path):
    import os

    path = suite / "corrective.json"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(ValueError, match="regular"):
        publish(suite, tmp_path / "absent")


def test_rehashed_cross_configuration_measurements_are_rejected(suite, tmp_path):
    other = tmp_path / "other"
    run_suite(
        ExperimentSuiteConfig(enabled=True, panels=("corrective",), measurements=True, seed=72),
        other,
        authenticate=lambda _: True,
    )
    path = suite / "corrective.measurements.json"
    path.write_bytes((other / path.name).read_bytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rewrite(suite / "report.json", lambda p: p["panels"][0].update(measurements_sha256=digest))
    with pytest.raises(ValueError, match="measurement"):
        publish(suite, tmp_path / "absent")


def test_enabled_postprocessing_does_not_import_tensor_runtime(suite, tmp_path):
    code = (
        "import sys; from pathlib import Path; "
        "from evaluation.run_decision_process_cards import write_decision_process_cards; "
        "cards=write_decision_process_cards(Path(sys.argv[1]),Path(sys.argv[2]),"
        "authenticate=lambda _: True,enabled=True); "
        "assert len(cards)==2; assert 'torch' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(suite), str(tmp_path / "cards")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_output_parent_symlinks_are_rejected(suite, tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        publish(suite, alias / "cards")
    assert not list(parent.iterdir())


def test_author_claims_cannot_escape_the_supported_source_or_collide(suite, tmp_path):
    from dataclasses import replace

    first = publish(suite, tmp_path / "default")
    claim = first[0].claim
    for claims in ((claim, claim), (replace(claim, panel="honesty_gradients"),)):
        with pytest.raises(ValueError):
            publish(suite, tmp_path / "absent", claims=claims)
        assert not (tmp_path / "absent").exists()


def test_publication_io_failure_retains_partial_destination_and_original_evidence(
    suite, tmp_path, monkeypatch
):
    import os

    before = {p.name: p.read_bytes() for p in suite.iterdir()}
    original_open = os.open

    def fail_markdown(path, flags, *args, **kwargs):
        if flags & os.O_WRONLY and str(path).endswith(".md"):
            raise OSError("injected destination failure")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_markdown)
    output = tmp_path / "partial"
    with pytest.raises(OSError, match="partial destination retained"):
        publish(suite, output)
    assert len(list(output.glob("*.json"))) == 1
    assert before == {p.name: p.read_bytes() for p in suite.iterdir()}


@pytest.mark.parametrize(
    "roster",
    [
        None,
        ["verified_bounded"],
        ["existing_process"],
        ["unknown", "verified_bounded"],
        ["existing_process", "verified_bounded", "verified_bounded"],
        "existing_process",
    ],
)
def test_rehashed_protocol_must_declare_consumed_corrective_arm_roster(tmp_path, roster):
    root = tmp_path / "suite"
    run_suite(
        ExperimentSuiteConfig(enabled=True, panels=("corrective",)),
        root,
        authenticate=lambda _: True,
    )
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if roster is None:
        del protocol["sources"]["corrective_reward_methods"]
    else:
        protocol["sources"]["corrective_reward_methods"] = roster
    protocol_path.write_text(json.dumps(protocol))
    digest = input_digest(protocol, max_bytes=4_194_304)
    rewrite(root / "report.json", lambda report: report.update(configuration_digest=digest))
    with pytest.raises(ValueError, match="protocol"):
        publish(root, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("key,value", [("enabled", 1), ("seed", 71.0)])
def test_rehashed_protocol_configuration_rejects_numeric_type_coercion(tmp_path, key, value):
    root = tmp_path / "suite"
    run_suite(
        ExperimentSuiteConfig(enabled=True, panels=("corrective",), seed=71),
        root,
        authenticate=lambda _: True,
    )
    protocol = json.loads((root / "protocol.json").read_text())
    protocol["configuration"][key] = value
    (root / "protocol.json").write_text(json.dumps(protocol))
    digest = input_digest(protocol)
    rewrite(root / "report.json", lambda report: report.update(configuration_digest=digest))
    with pytest.raises(ValueError, match="protocol"):
        publish(root, tmp_path / "cards")


def test_equivalent_protocol_configuration_accepts_different_key_order(suite, tmp_path):
    rewrite(
        suite / "protocol.json",
        lambda protocol: protocol.update(
            configuration=dict(reversed(list(protocol["configuration"].items())))
        ),
    )
    assert len(publish(suite, tmp_path / "cards")) == 2


@pytest.mark.parametrize("declaration", [None, "not-a-digest", 1])
@pytest.mark.parametrize("panel", ["corrective", "honesty_gradients"])
def test_rehashed_protocol_requires_relevant_source_module_declarations(
    tmp_path, panel, declaration
):
    if panel == "honesty_gradients":
        pytest.importorskip("torch")
    root = tmp_path / "suite"
    run_suite(
        ExperimentSuiteConfig(enabled=True, panels=(panel,)),
        root,
        authenticate=lambda _: True,
    )
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    key = "fixture_module_sha256" if panel == "corrective" else "honesty_gradient_module_sha256"
    if declaration is None:
        del protocol["sources"][key]
    else:
        protocol["sources"][key] = declaration
    protocol_path.write_text(json.dumps(protocol))
    digest = input_digest(protocol, max_bytes=4_194_304)
    rewrite(root / "report.json", lambda report: report.update(configuration_digest=digest))
    with pytest.raises(ValueError, match="protocol"):
        publish(root, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()
