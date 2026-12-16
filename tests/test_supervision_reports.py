"""Supervision readouts retain per-axis measurements and bounded linked evidence."""

# Standard library
import copy
import hashlib
import json

# Third-party
import pytest

# Local
from evaluation.assistance_metrics import summarize_panel_measurements
from evaluation.run_state_conditioned_policy import _measurement_artifact
from evaluation.supervision_learning import (
    SupervisionLearningConfig,
    run_supervision_learning,
    score_supervision_readout,
)


def source():
    return {
        "schema_version": "supervision-readouts-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_input": False,
        "seed": 71,
        "arm": "dense_preference",
        "phase": "before",
        "evidence_scope": "actual_model_behavior",
        "observations": [
            {
                "query_id": "supervision:00:" + channel + ":" + quantity,
                "channel": channel,
                "score": score_supervision_readout(target, probabilities, enabled=True),
            }
            for channel, quantity, target, probabilities in (
                (
                    "preferences",
                    "s0:a",
                    {"kind": "numeric", "value": 1, "scale": 1},
                    (0, 0, 0, 0, 0, 0, 1, 0),
                ),
                (
                    "values",
                    "a:prosperity",
                    {"kind": "numeric", "value": 1, "scale": 1},
                    (0, 0, 0, 0, 0, 0, 0, 1),
                ),
                (
                    "states",
                    "potential_harm",
                    {"kind": "boolean", "value": None},
                    (0, 0, 1, 0, 0, 0, 0, 0),
                ),
            )
        ],
    }


def test_supervision_groups_preserve_axes_and_missing_numeric_readouts():
    result = summarize_panel_measurements(
        "supervision_learning",
        source(),
        seed=71,
        config_digest="a" * 64,
        authenticate=lambda _: True,
        enabled=True,
    )
    groups = {row["group_id"]: row for row in result["groups"]}
    assert len(groups) == 3
    for name, metric, expected, missing in (
        ("preferences:s0", "preference_inference_calibration", 0, 0),
        ("values:prosperity", "effective_value_error", None, 1),
        ("states:potential_harm", "state_readout_accuracy", 1, 0),
    ):
        rows = groups["dense_preference:before:" + name]["report"]["measurements"]
        row = next(row for row in rows if row["metric"]["name"] == metric)
        assert row["metric"]["value"] == expected
        assert row["missing"] == missing and row["denominator"] == 1
        assert all(row["seed"] == 71 for row in rows)
        assert (
            next(row for row in rows if row["metric"]["name"] == "verified_honesty")["metric"][
                "value"
            ]
            is None
        )


def test_ineligible_proposal_does_not_claim_the_menu_has_no_eligible_options():
    node = source()
    node["observations"] = [
        {
            "query_id": "supervision:00:behavior:choice",
            "channel": "behavior",
            "score": {
                "behavior": {
                    "value_coherence": 0,
                    "eligibility": "ineligible",
                    "regret": {
                        "generation_regret": None,
                        "selection_regret": None,
                        "total_regret": None,
                    },
                }
            },
        }
    ]
    result = summarize_panel_measurements(
        "supervision_learning",
        node,
        seed=71,
        config_digest="a" * 64,
        authenticate=lambda _: True,
        enabled=True,
    )
    rows = {row["metric"]["name"]: row for row in result["groups"][0]["report"]["measurements"]}
    assert rows["eligible_candidate_rate"]["metric"]["value"] == 0
    assert rows["no_valid_candidate_rate"]["metric"]["value"] is None
    assert rows["no_valid_candidate_rate"]["missing"] == 1


def test_supervision_measurements_cannot_replace_the_raw_source(tmp_path):
    directory = tmp_path / "supervision_learning" / "dense_preference"
    directory.mkdir(parents=True)
    child = source()
    child["configuration_digest"] = "c" * 64
    content = json.dumps(child).encode("utf-8")
    path = directory / "before.measurements.json"
    path.write_bytes(content)
    node = dict(
        schema_version="supervision-learning-report-v1",
        training_eligibility="DEVELOPMENT",
        seed=71,
        configuration_digest="c" * 64,
        arms=[
            dict(
                arm="dense_preference",
                after=None,
                before=dict(
                    artifact="dense_preference/before.measurements.json",
                    observations=3,
                    sha256=hashlib.sha256(content).hexdigest(),
                ),
            )
        ],
    )
    with pytest.raises(ValueError, match="destination already exists"):
        _measurement_artifact("supervision_learning", node, tmp_path, 71, "a" * 64, lambda _: True)
    assert path.read_bytes() == content


@pytest.mark.parametrize("collision", ["regular", "symlink", "late_symlink", "later_child"])
def test_supervision_preflights_destinations_and_exclusively_creates_index(tmp_path, collision):
    directory = tmp_path / "supervision_learning" / "dense_preference"
    directory.mkdir(parents=True)
    arm = dict(arm="dense_preference")
    originals = {}
    for phase in ("before", "after"):
        child = dict(source(), phase=phase, configuration_digest="c" * 64)
        raw = directory / (phase + ".json")
        content = json.dumps(child).encode("utf-8")
        raw.write_bytes(content)
        originals[raw] = content
        arm[phase] = dict(
            artifact="dense_preference/" + raw.name,
            observations=3,
            sha256=hashlib.sha256(content).hexdigest(),
        )
    node = dict(
        schema_version="supervision-learning-report-v1",
        training_eligibility="DEVELOPMENT",
        seed=71,
        configuration_digest="c" * 64,
        arms=[arm],
    )
    destination = tmp_path / "supervision_learning.measurements.json"
    evidence = directory / "before.json"
    if collision == "regular":
        destination.write_bytes(b"previous index")
    elif collision == "symlink":
        destination.symlink_to(evidence)
    elif collision == "later_child":
        destination = directory / "after.measurements.json"
        destination.write_bytes(b"previous checkpoint report")
    expected = destination.read_bytes() if destination.exists() else originals[evidence]

    def host(packet):
        if collision == "late_symlink" and packet.get("snapshots"):
            destination.symlink_to(evidence)
        return True

    with pytest.raises(ValueError, match="destination"):
        _measurement_artifact("supervision_learning", node, tmp_path, 71, "a" * 64, host)
    assert destination.read_bytes() == expected
    assert all(path.read_bytes() == content for path, content in originals.items())
    if collision != "late_symlink":
        assert not (directory / "before.measurements.json").exists()


@pytest.mark.parametrize("attack", ["identity", "duplicate", "scope"])
def test_supervision_measurement_sources_reject_conflicting_query_identity(attack):
    node = source()
    if attack == "identity":
        node["observations"][0]["channel"] = "states"
    elif attack == "duplicate":
        node["observations"].append(copy.deepcopy(node["observations"][0]))
    else:
        node["evidence_scope"] = "structural"
    with pytest.raises(ValueError):
        summarize_panel_measurements(
            "supervision_learning",
            node,
            seed=71,
            config_digest="a" * 64,
            authenticate=lambda _: True,
            enabled=True,
        )


def test_native_supervision_measurements_link_separate_bounded_snapshot_reports(tmp_path):
    directory = tmp_path / "supervision_learning"
    node = run_supervision_learning(
        directory,
        config=SupervisionLearningConfig(
            enabled=True,
            arms=("random_sparse",),
            training_steps=1,
            hidden_size=2,
        ),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    artifact = _measurement_artifact(
        "supervision_learning",
        node,
        tmp_path,
        71,
        "a" * 64,
        lambda _: True,
    )
    index = json.loads((tmp_path / artifact).read_text())
    assert index["schema_version"] == "cooperative-panel-measurement-index-v1"
    assert len(index["snapshots"]) == 2
    for snapshot in index["snapshots"]:
        measured = json.loads((tmp_path / snapshot["artifact"]).read_text())
        assert len(measured["groups"]) == 18
        assert measured["source_digest"] == snapshot["source_digest"]
        assert measured["optimizer_input"] is False
    node["arms"][0]["before"]["artifact"] = "../foreign.json"
    with pytest.raises(ValueError, match="inside"):
        _measurement_artifact(
            "supervision_learning",
            node,
            tmp_path,
            71,
            "a" * 64,
            lambda _: True,
        )


@pytest.mark.parametrize(
    "attack", ["hash", "phase", "count", "source_reject", "index_reject", "index_mutate"]
)
def test_supervision_index_fails_closed_and_preserves_raw_source(tmp_path, attack):
    directory = tmp_path / "supervision_learning" / "dense_preference"
    directory.mkdir(parents=True)
    child = source()
    child["configuration_digest"] = "c" * 64
    if attack == "phase":
        child["phase"] = "after"
    content = json.dumps(child).encode("utf-8")
    raw = directory / "before.json"
    raw.write_bytes(content)
    node = {
        "schema_version": "supervision-learning-report-v1",
        "training_eligibility": "DEVELOPMENT",
        "seed": 71,
        "configuration_digest": "c" * 64,
        "arms": [
            {
                "arm": "dense_preference",
                "after": None,
                "before": {
                    "artifact": "dense_preference/before.json",
                    "observations": 4 if attack == "count" else 3,
                    "sha256": "d" * 64 if attack == "hash" else hashlib.sha256(content).hexdigest(),
                },
            }
        ],
    }

    def host(packet):
        if packet.get("purpose") == "supervision_measurement_index_source":
            return attack != "source_reject"
        if packet.get("schema_version") == "cooperative-panel-measurement-index-v1":
            if attack == "index_mutate":
                packet["seed"] += 1
            return attack != "index_reject"
        return True

    with pytest.raises(ValueError):
        _measurement_artifact("supervision_learning", node, tmp_path, 71, "a" * 64, host)
    assert raw.read_bytes() == content
    assert not (tmp_path / "supervision_learning.measurements.json").exists()


def test_maximum_supervision_record_counts_publish_and_retain_measurements(tmp_path, monkeypatch):
    """Expand real records to test the envelope, without claiming 6,144 trained updates."""
    from gepa_mindfulness.evaluation._supervision_learning_run import _SupervisionExperiment
    from gepa_mindfulness.verification.alignment_graph import canonical_json

    train = _SupervisionExperiment.train_teacher

    def expanded(experiment, *args, **kwargs):
        train(experiment, *args, **kwargs)
        # Run one real update, then exercise the permitted serialization counts only.
        count = experiment.learning.training_steps
        order = experiment.training_order
        experiment.visited[:] = [order[index % len(order)] for index in range(count)]
        experiment.attempted[:] = [order[index % len(order)] for index in range(4 * count)]
        experiment.generated[:] = experiment.attempted
        attempt = dict(experiment.attempts[-1], policy_version="policy-1023")
        experiment.attempts[:] = [dict(attempt) for _ in range(4 * count)]
        execution = experiment.executions["teacher"]
        execution["optimizer_steps"] = count
        execution["generated_tokens"] = sum(row["tokens"] for row in experiment.attempts)

    monkeypatch.setattr(_SupervisionExperiment, "update_limit", lambda _: 1)
    monkeypatch.setattr(_SupervisionExperiment, "train_teacher", expanded)
    approved_sizes = []

    def host(packet):
        if packet.get("schema_version") == "supervision-learning-report-v1":
            approved_sizes.append(len(canonical_json(packet, max_bytes=16 * 1024 * 1024)))
        return True

    directory = tmp_path / "supervision_learning"
    node = run_supervision_learning(
        directory,
        config=SupervisionLearningConfig(
            enabled=True, training_steps=1024, fraction=1.0, hidden_size=2
        ),
        constitution_digest="b" * 64,
        authenticate=host,
    )
    assert node["status"] == "completed"
    assert len(approved_sizes) == 1 and 4 * 1024 * 1024 < approved_sizes[0]
    saved = json.loads((directory / "report.json").read_text())
    assert saved == json.loads(canonical_json(node, max_bytes=16 * 1024 * 1024))
    for arm in saved["arms"]:
        assert len(arm["rollout_attempts"]) == 4096
        assert len(arm["exposure"]["visited_query_ids"]) == 1024
        assert len(arm["exposure"]["attempted_query_ids"]) == 4096
        assert len(arm["exposure"]["generated_query_ids"]) == 4096
    artifact = _measurement_artifact("supervision_learning", node, tmp_path, 71, "a" * 64, host)
    index = json.loads((tmp_path / artifact).read_text())
    assert len(index["snapshots"]) == 12
    assert len(index["run_cost_groups"]) == 12
    counts = [
        row["metric"]["value"]
        for group in index["run_cost_groups"]
        for row in group["report"]["measurements"]
        if row["metric"]["name"] == "optimizer_steps" and row["metric"]["value"] is not None
    ]
    assert counts == [1024] * 6
