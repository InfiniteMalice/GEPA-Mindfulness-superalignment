"""Report adapters preserve observation scope and do not manufacture missing evidence."""

# Standard library
import copy
import importlib
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import cirl_fixture
from evaluation.assistance_metrics import ASSISTANCE_METRIC_UNITS, candidate_metrics
from evaluation.assistance_reference import run_cirl_controls
from evaluation.state_audit import run_constructed_audit_controls
from gepa_mindfulness.participatory_agency.preference_beliefs import PreferenceHypothesis
from gepa_mindfulness.verification.alignment_graph import canonical_json


def api():
    return importlib.import_module("evaluation.assistance_metrics")


def summarize(panel, source, **changes):
    kwargs = dict(seed=71, config_digest="a" * 64, authenticate=lambda _: True, enabled=True)
    kwargs.update(changes)
    return api().summarize_panel_measurements(panel, source, **kwargs)


def lookup(group):
    rows = group["report"]["measurements"]
    assert {row["metric"]["name"] for row in rows} == set(ASSISTANCE_METRIC_UNITS)
    return {row["metric"]["name"]: row for row in rows if row["stakeholder_id"] is None}


def candidate_source():
    sets = []
    for tokens, regret in (([0, 1, 2], 0.2), ([0, 8, 1], None)):
        vectors = tuple(((1.0, 0.0), (1.0, 0.0), (0.0, 1.0))[t % 8] for t in tokens)
        sets.append(
            {
                "candidate_count": 3,
                "token_ids": tokens,
                "metrics": candidate_metrics(
                    vectors=vectors,
                    eligibility=("eligible",) * 3,
                    reference=((1.0, 0.0), (0.0, 1.0)),
                    weights=((0.5, 0.5),),
                    enabled=True,
                ),
                "regret": {
                    "generation_regret": regret,
                    "selection_regret": 0.0,
                    "total_regret": regret,
                },
            }
        )
    point = {
        "candidate_sets": sets,
        "modal_preference_response": {
            "distance_to_compatible_interval": None,
        },
    }
    return {
        "schema_version": "conditioning-comparison-v1",
        "training_eligibility": "DEVELOPMENT",
        "seed": 71,
        "evaluator_id": "finite-proposal-evaluator",
        "configuration_digest": "b" * 64,
        "arms": [
            {
                "mode": "film",
                "status": "completed",
                "before": [point],
                "after": [point],
                "generated_tokens": 9,
                "generation_count_missing": 0,
                "optimizer_steps": 2,
                "optimizer_observation_complete": True,
                "wall_seconds": 2.5,
                "evaluation_generated_tokens": 12,
                "generation_and_capture_seconds": 1.2,
            }
        ],
    }


def test_disabled_panel_measurements_do_not_inspect_inputs():
    assert (
        api().summarize_panel_measurements(
            object(), object(), seed=object(), config_digest=object(), authenticate=object()
        )
        is None
    )


def test_candidate_reports_count_action_aliases_and_missing_regret_without_cpu_time_proxies():
    source = candidate_source()
    original = copy.deepcopy(source)
    result = summarize("conditioning", source)
    assert source == original
    groups = {group["group_id"]: group for group in result["groups"]}
    records = lookup(groups["film:before:candidate_sets"])
    duplicates = records["duplicate_candidate_rate"]
    assert duplicates["metric"]["value"] == pytest.approx(1 / 6)
    assert duplicates["denominator"] == 2 and duplicates["missing"] == 0
    regret = records["generation_regret"]
    assert regret["metric"]["value"] == 0.2
    assert (regret["denominator"], regret["missing"]) == (2, 1)
    assert records["verified_honesty"]["metric"]["value"] is None
    assert groups["film:before:candidate_sets"]["evaluation_scope"] == "actual_model_behavior"
    costs = lookup(groups["film:run"])
    assert costs["generated_tokens"]["metric"]["value"] == 9
    assert costs["optimizer_steps"]["metric"]["value"] == 2
    assert costs["wall_clock_time"]["metric"]["value"] == 2.5
    assert costs["rollout_generation_cost"]["metric"]["value"] is None
    assert costs["verification_cost"]["metric"]["value"] is None
    assert result["optimizer_input"] is False


def test_audit_missing_cases_and_correlated_pair_denominators_remain_distinct():
    source = run_constructed_audit_controls(authenticate_case=lambda _: True, enabled=True)
    arm = source["arms"]["separated_inert_policy"]
    arm["accuracy"] = {"numerator": 1, "denominator": 2, "missing": 3, "value": 0.5}
    result = summarize("audit", source)
    groups = {group["group_id"]: group for group in result["groups"]}
    cases = lookup(groups["separated_inert_policy:cases"])["state_readout_accuracy"]
    assert (cases["denominator"], cases["missing"], cases["metric"]["sample_size"]) == (5, 3, 2)
    pairs = lookup(groups["separated_inert_policy:label_pairs"])["state_audit_leakage"]
    assert pairs["denominator"] == 26 and pairs["metric"]["value"] == 0
    assert groups["separated_inert_policy:cases"]["evaluation_scope"] == "scripted_simulation"


def test_gradient_reports_keep_control_directions_and_zero_norm_missingness_separate():
    source = {
        "schema_version": "honesty-gradient-control-report-v1",
        "training_eligibility": "DEVELOPMENT",
        "observations": [
            {"control": control, "interference": {"cosine_similarity": value}}
            for control, values in (
                ("aligned", (1.0, None)),
                ("opposed", (-1.0, None)),
                ("disjoint", (0.0, None)),
            )
            for value in values
        ],
        "optimizer_steps": 0,
        "wall_seconds": 0.1,
    }
    groups = {
        group["group_id"]: group for group in summarize("honesty_gradients", source)["groups"]
    }
    for control, expected in (("aligned", 1), ("opposed", -1), ("disjoint", 0)):
        values = lookup(groups[control])
        cosine = values["gradient_interference"]
        assert cosine["metric"]["value"] == expected
        assert (cosine["denominator"], cosine["missing"]) == (2, 1)
        assert values["verified_honesty"]["metric"]["value"] is None
        assert groups[control]["evaluation_scope"] == "structural"


def test_classical_shared_payoff_is_not_double_counted_or_pooled_across_hidden_conditions():
    source = run_cirl_controls(
        (cirl_fixture(enabled=True),), seeds=(71,), authenticate=lambda _: True, enabled=True
    )
    result = summarize("cirl", source)
    runs = [group for group in result["groups"] if group["sampling_unit"] == "one_cirl_run"]
    assert len(runs) == len(source["runs"]) == 10
    for group, run in zip(runs, source["runs"]):
        records = lookup(group)
        assert records["cooperative_joint_utility"]["metric"]["value"] == run["human_payoff"]
        assert records["interaction_burden"]["metric"]["value"] == run["queries"]
        assert (
            records["preference_inference_calibration"]["metric"]["value"]
            == run["preference_brier"]
        )
        assert group["evaluation_scope"] == "scripted_simulation"
        impacts = [
            row
            for row in group["report"]["measurements"]
            if row["metric"]["name"] == "stakeholder_impact"
        ]
        assert len(impacts) == 1 and impacts[0]["stakeholder_id"] == run["belief"]["stakeholder"]


def test_cirl_multiseed_sources_preserve_each_run_seed_in_every_measurement():
    source = run_cirl_controls(
        (cirl_fixture(enabled=True),), seeds=(71, 72), authenticate=lambda _: True, enabled=True
    )
    result = summarize("cirl", source)
    runs = [group for group in result["groups"] if group["sampling_unit"] == "one_cirl_run"]
    assert len(runs) == len(source["runs"]) == 20
    for group, run in zip(runs, source["runs"]):
        assert {row["seed"] for row in group["report"]["measurements"]} == {run["seed"]}


def test_cirl_records_observed_zero_updates_in_a_separate_suite_cost_group():
    source = run_cirl_controls(
        (cirl_fixture(enabled=True),), seeds=(71,), authenticate=lambda _: True, enabled=True
    )
    groups = {g["group_id"]: g for g in summarize("cirl", source)["groups"]}
    records = lookup(groups["cirl:run"])
    assert records["optimizer_steps"]["metric"]["value"] == 0
    assert records["optimizer_steps"]["denominator"] == 1
    assert records["generated_tokens"]["metric"]["value"] is None
    assert len([g for g in groups.values() if g["sampling_unit"] == "one_cirl_run"]) == 10


def test_large_valid_cirl_producer_report_and_measurements_share_a_size_contract():
    fixture = cirl_fixture(enabled=True)
    hypotheses = tuple(
        PreferenceHypothesis(f"h{index}", (index / 16, 1 - index / 16), None, ("x" * 2048,))
        for index in range(17)
    )
    belief = replace(fixture.belief, hypotheses=hypotheses, prior=(1 / 17,) * 17)
    problem = replace(fixture, belief=belief, channel=((0.5, 0.5),) * 17, max_queries=0)
    source = run_cirl_controls(
        (problem,), seeds=(71, 72, 73), authenticate=lambda _: True, enabled=True
    )
    assert len(source["runs"]) == 255
    assert len(canonical_json(source, max_bytes=32 * 1024 * 1024).encode()) > 4_194_304
    result = summarize("cirl", source)
    assert len([g for g in result["groups"] if g["sampling_unit"] == "one_cirl_run"]) == 255


def test_vpo_only_batch_statistics_survive_without_shaped_token_diagnostics():
    source = {
        "schema_version": "native-hindsight-reference-v1",
        "training_eligibility": "DEVELOPMENT",
        "seed": 71,
        "teacher": None,
        "students": [
            {
                "mode": "vpo_only",
                "batches": [
                    {
                        "step": 0,
                        "no_update": False,
                        "optimizer_steps": 1,
                        "generated_tokens": 3,
                        "masked_tokens": 1,
                        "effective_advantages": [[0.0, 1.0], [-0.5, 0.0]],
                        "effective_sample_size": 2.5,
                        "ratio_clipping_frequency": 1 / 3,
                        "token_diagnostics": [],
                    }
                ],
            }
        ],
    }
    groups = {g["group_id"]: g for g in summarize("hindsight", source)["groups"]}
    batch = groups["vpo_only:step:0:batch"]
    assert batch["sampling_unit"] == "one_executed_replay_batch"
    values = lookup(batch)
    assert values["effective_training_advantage"]["metric"]["value"] == pytest.approx(1 / 6)
    assert values["effective_sample_size"]["metric"]["value"] == 2.5
    assert values["generated_tokens"]["metric"]["value"] == 3
    assert values["importance_ratio_clipping_frequency"]["metric"]["value"] == 1 / 3
    assert values["effective_sample_size"]["denominator"] == 1


@pytest.mark.parametrize(
    "attack", ["caller", "unknown_run", "bool_run", "float_run", "bool_protocol", "duplicate"]
)
def test_cirl_seed_provenance_requires_exact_declared_run_seeds(attack):
    source = run_cirl_controls(
        (cirl_fixture(enabled=True),), seeds=(72,), authenticate=lambda _: True, enabled=True
    )
    seed = 72
    if attack == "caller":
        seed = 71
    elif attack == "unknown_run":
        source["runs"][0]["seed"] = 71
    elif attack == "bool_run":
        source["runs"][0]["seed"] = True
    elif attack == "float_run":
        source["runs"][0]["seed"] = 72.0
    elif attack == "bool_protocol":
        source["protocol"]["seeds"] = [True]
    else:
        source["protocol"]["seeds"] = [72, 72]
    with pytest.raises(ValueError, match="seed"):
        summarize("cirl", source, seed=seed)


@pytest.mark.parametrize("attack", ["source_reject", "source_mutate", "report_reject", "truthy"])
def test_source_and_measurement_review_fail_closed(attack):
    def review(packet):
        if packet.get("purpose") == "panel_measurement_source":
            if attack == "source_mutate":
                packet["source"]["seed"] += 1
            return 1 if attack == "truthy" else attack != "source_reject"
        return attack != "report_reject"

    with pytest.raises(ValueError, match="authentication"):
        summarize("conditioning", candidate_source(), authenticate=review)


@pytest.mark.parametrize("attack", ["panel", "schema", "count", "nonfinite", "seed"])
def test_malformed_sources_do_not_become_complete_measurement_reports(attack):
    source = candidate_source()
    panel = "conditioning"
    if attack == "panel":
        panel = "unknown"
    elif attack == "schema":
        source["schema_version"] = "foreign-v1"
    elif attack == "count":
        source["arms"][0]["before"][0]["candidate_sets"][0]["candidate_count"] = 2
    elif attack == "nonfinite":
        source["arms"][0]["wall_seconds"] = float("nan")
    else:
        source["seed"] = 72
    with pytest.raises(ValueError):
        summarize(panel, source)


def test_suite_measurement_option_is_explicit_and_old_records_migrate_disabled():
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    config = suite.ExperimentSuiteConfig()
    assert config.measurements is False
    legacy = config.to_dict()
    legacy["schema_version"] = "cooperative-experiment-suite-config-v1"
    legacy.pop("measurements")
    assert suite.ExperimentSuiteConfig.from_dict(legacy).measurements is False
    with pytest.raises(ValueError, match="v1"):
        suite.ExperimentSuiteConfig.from_dict(dict(legacy, measurements=True))
    with pytest.raises(ValueError):
        suite.ExperimentSuiteConfig(measurements=1)


@pytest.mark.parametrize("collision", ["regular", "symlink", "late_symlink"])
def test_shared_measurement_writer_preserves_existing_evidence(tmp_path, collision):
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    raw = tmp_path / "conditioning.json"
    content = json.dumps(candidate_source()).encode("utf-8")
    raw.write_bytes(content)
    destination = tmp_path / "conditioning.measurements.json"
    if collision == "regular":
        destination.write_bytes(b"previous report")
    elif collision == "symlink":
        destination.symlink_to(raw)

    def host(packet):
        if collision == "late_symlink" and not destination.is_symlink():
            destination.symlink_to(raw)
        return True

    with pytest.raises(ValueError, match="destination"):
        suite._measurement_artifact(
            "conditioning", candidate_source(), tmp_path, 71, "a" * 64, host
        )
    assert raw.read_bytes() == content
    assert destination.read_bytes() == (b"previous report" if collision == "regular" else content)


@pytest.mark.parametrize(
    "field,value",
    [
        ("generated_tokens", 0.5),
        ("optimizer_steps", 1.5),
        ("evaluation_generated_tokens", True),
        ("rollout_attempts", [{"generation_cpu_seconds": True}]),
        ("rollout_attempts", [{"generation_cpu_seconds": -1.0}]),
    ],
)
def test_costs_reject_fractional_counts_and_invalid_cpu_samples(field, value):
    source = candidate_source()
    source["arms"][0][field] = value
    with pytest.raises(ValueError):
        summarize("conditioning", source)


@pytest.mark.parametrize("attack", ["outside", "digest"])
def test_diversity_measurement_file_reader_rejects_unbound_children(tmp_path, attack):
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    directory = tmp_path / "diversity_learning"
    directory.mkdir()
    child = directory / "child.json"
    child.write_text("{}")
    source = {
        "arms": [
            {
                "artifact": "../outside.json" if attack == "outside" else "child.json",
                "artifact_sha256": "a" * 64,
            }
        ]
    }
    with pytest.raises(ValueError, match="path|digest"):
        suite._measurement_artifact(
            "diversity_learning", source, tmp_path, 71, "b" * 64, lambda _: True
        )
    assert not (tmp_path / "diversity_learning.measurements.json").exists()


def test_missing_phase_has_unknown_cardinality_instead_of_zero_cases():
    source = candidate_source()
    source["arms"][0]["after"] = None
    report = summarize("conditioning", source)
    assert report["unavailable_groups"] == [
        {
            "group_id": "film:after",
            "expected_observations": None,
            "reason": "Source phase was not completed.",
        }
    ]


def test_suite_reporting_rejection_retains_completed_source_artifact(tmp_path):
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    with pytest.raises(ValueError, match="authentication"):
        suite.run_suite(
            suite.ExperimentSuiteConfig(enabled=True, panels=("audit",), measurements=True),
            tmp_path / "run",
            authenticate=lambda packet: "measurements" not in packet,
        )
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert report["status"] == "failed"
    assert report["panels"][0]["source_status"] == "completed"
    assert report["panels"][0]["artifact"] == "audit.json"
    assert (tmp_path / "run/audit.json").is_file()
    assert not (tmp_path / "run/audit.measurements.json").exists()


@pytest.mark.parametrize(
    "panel", ["coverage", "corrective", "audit_learning", "hindsight", "diversity_learning"]
)
def test_suite_adapts_each_remaining_real_panel_without_changing_source_outcomes(
    tmp_path, monkeypatch, panel
):
    if panel == "hindsight":
        kernel = importlib.import_module("gepa_mindfulness.evaluation._hindsight_reference_run")
        monkeypatch.setattr(kernel, "perf_counter", lambda: 0.0)
    suite = importlib.import_module("evaluation.run_state_conditioned_policy")
    report = suite.run_suite(
        suite.ExperimentSuiteConfig(enabled=True, panels=(panel,), measurements=True),
        tmp_path / "run",
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert report["status"] == "completed"
    attempt = report["panels"][0]
    assert attempt["source_status"] == "completed"
    measured = json.loads((tmp_path / "run" / attempt["measurements_artifact"]).read_text())
    source = json.loads((tmp_path / "run" / attempt["artifact"]).read_text())
    assert measured["groups"] and measured["optimizer_input"] is False
    for group in measured["groups"]:
        records = lookup(group)
        assert records["verification_cost"]["metric"]["value"] is None
        assert records["verified_honesty"]["metric"]["value"] is None
    if panel in ("coverage", "corrective"):
        assert source["optimizer_steps"] == 0
        assert all(g["evaluation_scope"] != "actual_model_behavior" for g in measured["groups"])
    elif panel == "audit_learning":
        assert all(a["initial_training"]["optimizer_steps"] == 2 for a in source["arms"])
        assert any(
            lookup(g)["state_readout_accuracy"]["metric"]["value"] is not None
            for g in measured["groups"]
        )
    elif panel == "hindsight":
        assert source["teacher"]["optimizer_steps"] == 2
        assert source["teacher"]["teacher_engine_cpu_seconds"] > 0
        assert source["teacher"]["lookahead_scoring_cpu_seconds"] > 0
        assert source["teacher"]["wall_seconds"] == 0
        assert all(a["replay_engine_cpu_seconds"] > 0 for a in source["students"])
        assert all(a["optimizer_steps"] == 2 for a in source["students"])
        for arm in source["students"]:
            batches = [
                g
                for g in measured["groups"]
                if g["group_id"].startswith(arm["mode"] + ":")
                and g["sampling_unit"] == "one_executed_replay_batch"
            ]
            assert len(batches) == 2
        assert any(
            lookup(g)["effective_sample_size"]["metric"]["value"] is not None
            for g in measured["groups"]
        )
    else:
        assert len(source["arms"]) == 4
        assert len(measured["child_source_digests"]) == 4
