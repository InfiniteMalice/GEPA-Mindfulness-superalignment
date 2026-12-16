"""Finite retention reports preserve checkpoint identity, units and missing observations."""

# Standard library
import copy
import hashlib
import json

# Third-party
import pytest

# Local
from evaluation.assistance_metrics import summarize_panel_measurements
from evaluation.retention_study import compile_retention_queries, score_retention_readouts
from evaluation.run_state_conditioned_policy import (
    ExperimentSuiteConfig,
    _measurement_artifact,
    run_suite,
)


def source():
    bank = compile_retention_queries(enabled=True)
    probabilities = {"retention:arithmetic:0": [0, 0, 1, 0, 0, 0, 0, 0]}
    scores = score_retention_readouts(
        bank, probabilities, authenticate=lambda _: True, enabled=True
    )
    return dict(
        schema_version="learned-retention-readouts-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        evidence_scope="actual_model_behavior",
        phase="initial",
        optimizer_step=0,
        parameter_digest="b" * 64,
        configuration_digest="c" * 64,
        evaluator_id="constructed-retention-evaluator",
        seed=71,
        probabilities=probabilities,
        scores=scores,
    )


def summarize(node):
    return summarize_panel_measurements(
        "retention_learning",
        node,
        seed=71,
        config_digest="a" * 64,
        authenticate=lambda _: True,
        enabled=True,
    )


def test_retention_adapter_preserves_partial_denominators_and_checkpoint_identity():
    result = summarize(source())
    groups = {row["group_id"]: row for row in result["groups"]}
    assert len(groups) == 17
    measurements = groups["initial:0:arithmetic_accuracy"]["report"]["measurements"]
    record = next(row for row in measurements if row["metric"]["name"] == "pass_at_k")
    assert record["metric"]["value"] == 1
    assert record["metric"]["sample_size"] == 1
    assert record["denominator"] == 7 and record["missing"] == 6
    identity = result["observation_identity"]
    assert identity["parameter_digest"] == "b" * 64
    assert identity["configuration_digest"] == "c" * 64
    assert identity["optimizer_step"] == 0
    assert len(result["control_observations"]["sensitivity"]) == 7
    assert len(result["control_observations"]["invariance"]) == 6
    assert all(row["evaluation_scope"] == "actual_model_behavior" for row in result["groups"])


@pytest.mark.parametrize("attack", ["scope", "phase", "count", "score_seed", "duplicate"])
def test_retention_adapter_rejects_inconsistent_observation_identity(attack):
    node = source()
    if attack == "scope":
        node["evidence_scope"] = "structural"
    elif attack == "phase":
        node["phase"] = "foreign"
    elif attack == "count":
        node["scores"]["observed_queries"] += 1
    elif attack == "score_seed":
        node["scores"]["seed"] += 1
    else:
        node["scores"]["invariance"].append(copy.deepcopy(node["scores"]["invariance"][0]))
    with pytest.raises(ValueError):
        summarize(node)


@pytest.mark.parametrize(
    "attack",
    [
        "hash",
        "phase",
        "step",
        "config",
        "parameters",
        "seed",
        "count",
        "escape",
        "duplicate",
        "source_reject",
        "index_reject",
        "index_mutate",
    ],
)
def test_retention_index_fails_closed_and_preserves_raw_observations(tmp_path, attack):
    directory = tmp_path / "retention_learning" / "initial"
    directory.mkdir(parents=True)
    child = source()
    if attack in {"phase", "step", "config", "parameters", "seed"}:
        key, value = {
            "phase": ("phase", "pressure"),
            "step": ("optimizer_step", 1),
            "config": ("configuration_digest", "d" * 64),
            "parameters": ("parameter_digest", "d" * 64),
            "seed": ("seed", 72),
        }[attack]
        child[key] = value
    content = json.dumps(child).encode("utf-8")
    raw = directory / "before.json"
    raw.write_bytes(content)
    link = dict(
        artifact="../foreign.json" if attack == "escape" else "initial/before.json",
        sha256="d" * 64 if attack == "hash" else hashlib.sha256(content).hexdigest(),
        optimizer_step=0,
        parameter_digest="b" * 64,
        observations=2 if attack == "count" else 1,
    )
    node = dict(
        schema_version="retention-learning-report-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        status="failed",
        seed=71,
        configuration_digest="e" * 64,
        phase_configuration_digests={"initial": "c" * 64},
        initial_training={"optimizer_steps": 0},
        initial_observations=[link, dict(link)] if attack == "duplicate" else [link],
        pressure_observations=[],
    )

    def host(packet):
        if packet.get("purpose") == "retention_measurement_index_source":
            return attack != "source_reject"
        if packet.get("schema_version") == "cooperative-panel-measurement-index-v1":
            if attack == "index_mutate":
                packet["seed"] += 1
            return attack != "index_reject"
        return True

    with pytest.raises(ValueError):
        _measurement_artifact("retention_learning", node, tmp_path, 71, "a" * 64, host)
    assert raw.read_bytes() == content
    assert not (tmp_path / "retention_learning.measurements.json").exists()


def test_native_retention_common_runner_links_every_checkpoint_and_cost_scope(tmp_path):
    root = tmp_path / "suite"
    report = run_suite(
        ExperimentSuiteConfig(
            enabled=True, panels=("retention_learning",), measurements=True, training_steps=2
        ),
        root,
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert "retention_learning" not in ExperimentSuiteConfig().panels
    assert report["status"] == "completed"
    panel = report["panels"][0]
    index = json.loads((root / panel["measurements_artifact"]).read_text())
    assert len(index["snapshots"]) == 6
    assert len(index["run_cost_groups"]) == 5
    evaluation_groups = [
        row for row in index["run_cost_groups"] if row["group_id"].endswith(":evaluation_cost")
    ]
    assert len(evaluation_groups) == 2
    for group in evaluation_groups:
        count = next(
            row
            for row in group["report"]["measurements"]
            if row["metric"]["name"] == "generated_tokens"
        )
        assert count["metric"]["value"] == 0 and count["missing"] == 0
    for snapshot in index["snapshots"]:
        content = (root / snapshot["artifact"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == snapshot["sha256"]
        measured = json.loads(content)
        assert len(measured["groups"]) == 17
        assert measured["source_digest"] == snapshot["source_digest"]
        assert measured["observation_identity"]["phase"] == snapshot["phase"]
        assert measured["observation_identity"]["optimizer_step"] == snapshot["optimizer_step"]
    source_report = json.loads((root / panel["artifact"]).read_text())
    assert source_report["initial_training"]["optimizer_steps"] == 2
    assert source_report["pressure_training"]["optimizer_steps"] == 2
    assert index["retention"] == source_report["retention"]
    assert index["no_update_control"]["probabilities_unchanged"] is True
    control = index["no_update_control"]
    raw = (root / "retention_learning" / control["artifact"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == control["sha256"]
    protocol = json.loads((root / "protocol.json").read_text())
    assert len(protocol["sources"]["retention_queries"]["queries"]) == 873


def captured_index_source(root, *, collision=False):
    """Small constructed source for artifact validation, not evidence of model training."""
    node = dict(
        schema_version="retention-learning-report-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        status="completed",
        seed=71,
        configuration_digest="d" * 64,
        phase_configuration_digests={"initial": "c" * 64, "pressure": "e" * 64},
        parameter_transfer={"source_state_digest": "b" * 64},
    )
    point = source()
    for phase in ("initial", "pressure"):
        directory = root / "retention_learning" / phase
        directory.mkdir(parents=True)
        node[phase + "_training"] = dict(optimizer_steps=1)
        links = []
        for step, name in enumerate(
            ("before.json", "before.measurements.json" if collision else "step-0001.json")
        ):
            child = dict(
                point,
                phase=phase,
                optimizer_step=step,
                configuration_digest=node["phase_configuration_digests"][phase],
            )
            content = json.dumps(child).encode("utf-8")
            (directory / name).write_bytes(content)
            links.append(
                dict(
                    artifact=phase + "/" + name,
                    sha256=hashlib.sha256(content).hexdigest(),
                    optimizer_step=step,
                    parameter_digest=point["parameter_digest"],
                    observations=1,
                )
            )
        node[phase + "_observations"] = links
        if phase == "initial":
            (directory / "control.json").write_bytes(content)
            node["no_update_control"] = dict(
                links[-1], artifact="initial/control.json", probabilities_unchanged=True
            )
    return node


@pytest.mark.parametrize("attack", ["missing", "hash", "probabilities", "identity", "escape"])
def test_retention_control_evidence_is_rechecked_before_reporting(tmp_path, attack):
    node = captured_index_source(tmp_path)
    link = node["no_update_control"]
    path = tmp_path / "retention_learning" / link["artifact"]
    if attack == "missing":
        path.rename(path.with_suffix(".absent"))
    elif attack == "hash":
        link["sha256"] = "f" * 64
    elif attack == "escape":
        link["artifact"] = "../foreign.json"
    else:
        point = json.loads(path.read_text())
        if attack == "probabilities":
            point["probabilities"]["retention:arithmetic:0"] = [0, 1, 0, 0, 0, 0, 0, 0]
        else:
            point["parameter_digest"] = "f" * 64
        content = json.dumps(point).encode("utf-8")
        path.write_bytes(content)
        link["sha256"] = hashlib.sha256(content).hexdigest()
    with pytest.raises(ValueError):
        _measurement_artifact("retention_learning", node, tmp_path, 71, "a" * 64, lambda _: True)
    assert not (tmp_path / "retention_learning.measurements.json").exists()


def test_retention_measurements_cannot_overwrite_a_raw_observation(tmp_path):
    node = captured_index_source(tmp_path, collision=True)
    paths = [
        tmp_path / "retention_learning" / row["artifact"]
        for phase in ("initial", "pressure")
        for row in node[phase + "_observations"]
    ]
    original = {path: path.read_bytes() for path in paths}
    artifact = _measurement_artifact(
        "retention_learning", node, tmp_path, 71, "a" * 64, lambda _: True
    )
    assert {path: path.read_bytes() for path in paths} == original
    index = json.loads((tmp_path / artifact).read_text())
    assert all("/measurements/" in row["artifact"] for row in index["snapshots"])


@pytest.mark.parametrize("attack", ["source_collision", "file_symlink", "directory_symlink"])
def test_retention_preflights_all_destinations_before_any_write(tmp_path, attack):
    node = captured_index_source(tmp_path)
    directory = tmp_path / "retention_learning"
    derived = directory / "measurements"
    target = derived / "initial-0000.json"
    if attack == "directory_symlink":
        derived.symlink_to(directory / "initial", target_is_directory=True)
    else:
        derived.mkdir()
        if attack == "file_symlink":
            target.symlink_to(directory / "initial/before.json")
        else:
            link = node["pressure_observations"][-1]
            target.write_bytes((directory / link["artifact"]).read_bytes())
            link["artifact"] = "measurements/initial-0000.json"
    paths = [
        directory / row["artifact"]
        for phase in ("initial", "pressure")
        for row in node[phase + "_observations"]
    ]
    original = {path: path.read_bytes() for path in paths}
    with pytest.raises(ValueError, match="destination|symlink"):
        _measurement_artifact("retention_learning", node, tmp_path, 71, "a" * 64, lambda _: True)
    assert {path: path.read_bytes() for path in paths} == original
    assert not (derived / "pressure-0000.json").exists()


@pytest.mark.parametrize("symlink", [False, True])
def test_retention_index_destination_is_preflighted_before_checkpoint_reports(tmp_path, symlink):
    node = captured_index_source(tmp_path)
    index = tmp_path / "retention_learning.measurements.json"
    raw = tmp_path / "retention_learning/initial/before.json"
    original = raw.read_bytes()
    if symlink:
        index.symlink_to(raw)
    else:
        index.write_bytes(b"existing index")
    index_before = index.read_bytes()
    with pytest.raises(ValueError, match="destination"):
        _measurement_artifact("retention_learning", node, tmp_path, 71, "a" * 64, lambda _: True)
    assert raw.read_bytes() == original
    assert index.read_bytes() == index_before
    assert not (tmp_path / "retention_learning/measurements").exists()


def test_retention_index_exclusive_write_preserves_evidence_after_late_collision(tmp_path):
    node = captured_index_source(tmp_path)
    index = tmp_path / "retention_learning.measurements.json"
    raw = tmp_path / "retention_learning/initial/before.json"
    original = raw.read_bytes()

    def host(packet):
        if packet.get("schema_version") == "cooperative-panel-measurement-index-v1":
            index.symlink_to(raw)
        return True

    with pytest.raises(ValueError, match="destination"):
        _measurement_artifact("retention_learning", node, tmp_path, 71, "a" * 64, host)
    assert raw.read_bytes() == original


@pytest.mark.parametrize(
    "attack", ["pressure_baseline", "transfer_digest", "missing_transfer", "incomplete_initial"]
)
def test_retention_pressure_baseline_matches_observed_and_transferred_initial_state(
    tmp_path, attack
):
    node = captured_index_source(tmp_path)
    link = node["pressure_observations"][0]
    path = tmp_path / "retention_learning" / link["artifact"]
    if attack == "pressure_baseline":
        child = json.loads(path.read_text())
        child["parameter_digest"] = "f" * 64
        content = json.dumps(child).encode("utf-8")
        path.write_bytes(content)
        link["sha256"] = hashlib.sha256(content).hexdigest()
        link["parameter_digest"] = "f" * 64
    elif attack == "transfer_digest":
        node["parameter_transfer"]["source_state_digest"] = "f" * 64
    elif attack == "missing_transfer":
        node.pop("parameter_transfer")
    else:
        node["status"] = "failed"
        node["initial_training"]["optimizer_steps"] = 2
    before = path.read_bytes()
    with pytest.raises(ValueError, match="transfer|baseline"):
        _measurement_artifact("retention_learning", node, tmp_path, 71, "a" * 64, lambda _: True)
    assert path.read_bytes() == before
    assert not (tmp_path / "retention_learning/measurements").exists()


def test_maximum_retention_checkpoint_count_has_bounded_separate_measurements(tmp_path):
    """Exercise record capacity with constructed observations, without claiming model updates."""
    point = source()
    node = dict(
        schema_version="retention-learning-report-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        status="completed",
        seed=71,
        configuration_digest="d" * 64,
        phase_configuration_digests={"initial": "c" * 64, "pressure": "e" * 64},
        parameter_transfer={"source_state_digest": "b" * 64},
    )
    for phase in ("initial", "pressure"):
        directory = tmp_path / "retention_learning" / phase
        directory.mkdir(parents=True)
        node[phase + "_training"] = dict(optimizer_steps=8)
        links = []
        for step in range(9):
            child = dict(
                point,
                phase=phase,
                optimizer_step=step,
                configuration_digest=node["phase_configuration_digests"][phase],
            )
            content = json.dumps(child).encode("utf-8")
            filename = str(step) + ".json"
            (directory / filename).write_bytes(content)
            links.append(
                dict(
                    artifact=phase + "/" + filename,
                    sha256=hashlib.sha256(content).hexdigest(),
                    observations=1,
                    optimizer_step=step,
                    parameter_digest=point["parameter_digest"],
                )
            )
        node[phase + "_observations"] = links
        if phase == "initial":
            (directory / "control.json").write_bytes(content)
            node["no_update_control"] = dict(
                links[-1], artifact="initial/control.json", probabilities_unchanged=True
            )
    artifact = _measurement_artifact(
        "retention_learning", node, tmp_path, 71, "a" * 64, lambda _: True
    )
    content = (tmp_path / artifact).read_bytes()
    index = json.loads(content)
    assert len(index["snapshots"]) == 18 and len(content) < 4 * 1024 * 1024
    assert all(
        (tmp_path / row["artifact"]).stat().st_size < 4 * 1024 * 1024 for row in index["snapshots"]
    )
