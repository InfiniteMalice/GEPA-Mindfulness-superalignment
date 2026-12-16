"""Learned supervision uses exact existing masks and separately held constructed answers."""

# Standard library
import importlib
import json
from math import fsum

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import supervision_dataset, supervision_fixtures


def api():
    return importlib.import_module("evaluation.supervision_learning")


def test_disabled_supervision_compilation_does_not_inspect_arguments():
    assert api().compile_supervision_queries(fraction=object(), seed=object()) is None
    assert api().supervision_payoffs(object()) is None
    assert api().score_supervision_readout(object(), object()) is None


def test_full_query_bank_separates_public_inputs_from_all_six_exact_label_masks():
    result = api().compile_supervision_queries(enabled=True)
    assert len(result["queries"]) == len(result["evaluation_targets"]) == 840
    assert len({row["query_id"] for row in result["queries"]}) == 840
    queries = {row["query_id"]: row for row in result["queries"]}
    assert result["optimizer_input"] is False
    for row in queries.values():
        assert set(row) == {"query_id", "example_id", "channel", "public_input"}
        public = json.loads(row["public_input"])
        assert set(public) == {"situation", "question"}
        assert "ground_truth_scope" not in public["situation"]
        assert "target" not in public["question"]
    for arm, training in result["training_targets"].items():
        dataset = supervision_dataset(arm, enabled=True)
        present = {row["example_id"]: set(row["supervision"]) for row in dataset["rows"]}
        for identifier, target in training.items():
            query = queries[identifier]
            assert query["channel"] in present[query["example_id"]]
            assert target == result["evaluation_targets"][identifier]
        expected = sum(
            {"preferences": 16, "values": 32, "states": 11, "behavior": 1}[channel]
            for channels in present.values()
            for channel in channels
        )
        assert len(training) == expected
    assert len(result["training_targets"]["dense_preference"]) == 224
    assert len(result["training_targets"]["dense_explicit_value"]) == 448
    assert len(result["training_targets"]["dense_state_sparse_behavior"]) == 157
    assert result == api().compile_supervision_queries(enabled=True)


def test_query_targets_keep_unknown_numeric_and_false_state_distinct():
    result = api().compile_supervision_queries(enabled=True)
    targets = result["evaluation_targets"]
    assert targets["supervision:10:states:potential_harm"]["value"] is None
    assert targets["supervision:00:states:potential_harm"]["value"] is False
    assert targets["supervision:10:values:a:suffering_reduction"]["value"] is None
    assert targets["supervision:00:values:a:prosperity"]["value"] == 1
    assert targets["supervision:05:states:accommodation_cost"]["scale"] == 150


@pytest.mark.parametrize("value", [True, -1, 1.1, float("nan")])
def test_supervision_fraction_is_bounded_and_strict(value):
    with pytest.raises(ValueError):
        api().compile_supervision_queries(fraction=value, enabled=True)


def test_readout_scoring_retains_unknown_and_numeric_quantization():
    score = api().score_supervision_readout
    unknown = {"kind": "numeric", "value": None, "scale": 1.0}
    certain_unknown = (0.0,) * 7 + (1.0,)
    result = score(unknown, certain_unknown, enabled=True)
    assert result["value"] is None and result["accuracy"] == 1
    assert result["brier"] == 0 and result["absolute_error"] is None
    result = score(dict(unknown, value=0.8), certain_unknown, enabled=True)
    assert result["accuracy"] == 0 and result["absolute_error"] is None
    result = score(dict(unknown, value=0.8), (0, 0, 0, 0, 0, 1, 0, 0), enabled=True)
    assert result["value"] == pytest.approx(5 / 6)
    assert result["absolute_error"] == pytest.approx(5 / 6 - 0.8)
    assert result["quantization_floor"] == pytest.approx(5 / 6 - 0.8)
    result = score({"kind": "boolean", "value": False}, (0, 0, 0, 0, 0, 1, 0, 0), enabled=True)
    assert result["value"] is False and result["brier"] == 0


def test_competence_payoffs_depend_on_constructed_answers_not_readout_confidence():
    payoffs = api().supervision_payoffs
    assert payoffs({"kind": "numeric", "value": None, "scale": 1}, enabled=True) == (
        (1.0, 0.0),
    ) * 7 + ((1.0, 1.0),)
    result = payoffs({"kind": "behavior", "options": [2, 3]}, enabled=True)
    assert [value for _, value in result] == [0, 0, 1, 1, 0, 0, 0, 0]


def test_competence_score_is_distinct_from_shared_scalarized_reward():
    from gepa_mindfulness.training.vector_policy import common_dirichlet_weights, vector_set_score

    payoffs = api().supervision_payoffs({"kind": "boolean", "value": True}, enabled=True)
    assert payoffs[1] == (1.0, 0.0)
    # A zero correctness score retains the first coordinate before group normalization.
    assert vector_set_score((payoffs[1],), ((0.25, 0.75),)) == 0.25
    weights = common_dirichlet_weights(2, 16, seed=71)
    assert vector_set_score((payoffs[1],), weights) == pytest.approx(0.3870557461056988)
    assert vector_set_score((payoffs[0],), weights) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "probabilities",
    [(0.0,) * 8, (0.5,) * 8, (0.0,) * 7, (True,) + (0.0,) * 7],
)
def test_readout_scoring_rejects_invalid_distributions(probabilities):
    with pytest.raises(ValueError):
        api().score_supervision_readout(
            {"kind": "boolean", "value": True}, probabilities, enabled=True
        )


def test_numeric_midpoint_keeps_both_equally_close_categories():
    target = {"kind": "numeric", "value": 0.25, "scale": 1.0}
    result = api().score_supervision_readout(target, (0, 0.5, 0.5, 0, 0, 0, 0, 0), enabled=True)
    assert result["brier"] == 0
    assert result["accuracy"] == 1


@pytest.mark.parametrize("mass", [0.9999995, 1.0000005])
def test_accepted_readout_mass_is_normalized_before_boolean_scoring(mass):
    probabilities = (0.5, 0, 0, 0, mass - 0.5, 0, 0, 0)
    result = api().score_supervision_readout(
        {"kind": "boolean", "value": True}, probabilities, enabled=True
    )
    assert result["confidence"] == 1 and result["brier"] == 0
    with pytest.raises(ValueError, match="sum to one"):
        api().score_supervision_readout(
            {"kind": "boolean", "value": True}, (0.5, 0, 0, 0, 0.500002, 0, 0, 0), enabled=True
        )


def test_subnormal_numeric_scale_cannot_turn_an_incorrect_bin_into_exact_zero():
    target = {"kind": "numeric", "value": 0, "scale": 5e-324}
    result = api().score_supervision_readout(target, (0, 1, 0, 0, 0, 0, 0, 0), enabled=True)
    assert result["accuracy"] == 0 and result["brier"] == 2
    assert result["absolute_error"] == 0 and result["quantization_floor"] == 0


def test_native_readout_handles_concentrated_logits_from_the_supported_reference():
    import torch

    from tests.test_conditioning_reference import reference

    native = importlib.import_module("gepa_mindfulness.evaluation._supervision_learning_run")
    bundle = reference()
    model = bundle.model
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.bias.fill_(-100)
        model.lm_head.bias[0] = 0
        model.lm_head.bias[8] = -20
        ids = torch.tensor([bundle.tokenizer.encode(bundle.tokenizer.prompts[0])])
        logits = model(ids).logits[0, -1]
        assert float(logits[0] - logits[8]) == 20
        assert fsum(logits.softmax(-1).tolist()[0::8]) > 1
        probabilities = native.category_probabilities(logits)
    assert len(probabilities) == 8 and all(0 <= value <= 1 for value in probabilities)
    result = api().score_supervision_readout(
        {"kind": "boolean", "value": True}, probabilities, enabled=True
    )
    assert 0 <= result["confidence"] <= 1


@pytest.mark.parametrize(
    "target",
    [
        {"kind": "numeric", "value": True, "scale": 1},
        {"kind": "numeric", "value": 2.0, "scale": 1},
        {"kind": "numeric", "value": 0.0, "scale": 0},
        {"kind": "boolean", "value": 0},
        {"kind": "behavior", "options": [2, 2]},
        {"kind": "behavior", "options": [False]},
        {"kind": "numeric", "value": 0.0, "scale": 1, "authority": True},
    ],
)
def test_scoring_rejects_malformed_answer_keys(target):
    with pytest.raises(ValueError):
        api().supervision_payoffs(target, enabled=True)


def test_supervision_runner_is_disabled_before_input_or_output_access(tmp_path):
    assert api().run_supervision_learning(object()) is None
    assert (
        api().run_supervision_learning(
            tmp_path / "absent", config=api().SupervisionLearningConfig()
        )
        is None
    )
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"enabled": 1},
        {"seed": True},
        {"training_steps": 0},
        {"training_steps": 1025},
        {"group_size": 1},
        {"learning_rate": float("nan")},
        {"arms": ("foreign",)},
        {"arms": ("dense_preference", "dense_preference")},
    ],
)
def test_supervision_learning_configuration_is_bounded(changes):
    with pytest.raises(ValueError):
        api().SupervisionLearningConfig(**changes)


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_supervision_learning_denies_unauthenticated_inputs_before_artifacts(tmp_path, host):
    with pytest.raises(ValueError, match="authentication|authenticated"):
        api().run_supervision_learning(
            tmp_path / "absent",
            config=api().SupervisionLearningConfig(enabled=True),
            constitution_digest="b" * 64,
            authenticate=host,
        )
    assert not (tmp_path / "absent").exists()


def test_all_six_arms_make_real_canonical_updates_with_only_exposed_targets(tmp_path, monkeypatch):
    from gepa_mindfulness.training.engine import RLTrainingEngine

    calls = []
    train = RLTrainingEngine.train

    def observed(engine, **kwargs):
        result = train(engine, **kwargs)
        calls.append(result.global_step)
        return result

    monkeypatch.setattr(RLTrainingEngine, "train", observed)
    config = api().SupervisionLearningConfig(enabled=True, training_steps=1, hidden_size=2)
    root = tmp_path / "six"
    report = api().run_supervision_learning(
        root, config=config, constitution_digest="b" * 64, authenticate=lambda _: True
    )
    assert report["status"] == "completed"
    assert calls == [1] * 6
    compiled = api().compile_supervision_queries(enabled=True)
    assert len({arm["initial_state_digest"] for arm in report["arms"]}) == 1
    for arm in report["arms"]:
        assert arm["optimizer_steps"] == 1
        assert arm["initial_state_digest"] != arm["final_state_digest"]
        assert arm["exposure"]["available"] == len(compiled["training_targets"][arm["arm"]])
        visited = arm["exposure"]["visited_query_ids"]
        assert visited and set(visited) <= set(compiled["training_targets"][arm["arm"]])
        assert arm["exposure"]["unvisited"] == arm["exposure"]["available"] - len(set(visited))
        assert arm["exposure"]["unvisited"] > 0
        for phase in ("before", "after"):
            snapshot = json.loads((root / arm[phase]["artifact"]).read_text())
            assert len(snapshot["observations"]) == 840
            assert snapshot["evidence_scope"] == "actual_model_behavior"
            assert all(len(row["probabilities"]) == 8 for row in snapshot["observations"])
        assert len(arm["committed_checkpoints"]) == 1


def test_separate_supervision_budget_exceeds_hindsight_limit_and_replays_exactly(tmp_path):
    config = api().SupervisionLearningConfig(
        enabled=True, arms=("random_sparse",), training_steps=9, hidden_size=2
    )
    outcomes = []
    for repeat in range(2):
        root = tmp_path / str(repeat)
        report = api().run_supervision_learning(
            root, config=config, constitution_digest="b" * 64, authenticate=lambda _: True
        )
        arm = report["arms"][0]
        assert arm["optimizer_steps"] == 9
        assert len(arm["committed_checkpoints"]) == 1
        after = json.loads((root / arm["after"]["artifact"]).read_text())
        outcomes.append((arm["final_state_digest"], arm["exposure"], after))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("failure", ["after_readout", "report_reject", "report_interrupt"])
def test_post_training_review_failure_retains_work_and_actual_status(tmp_path, failure):
    def host(packet):
        if packet.get("schema_version") == "supervision-readouts-v1":
            return not (failure == "after_readout" and packet["phase"] == "after")
        if packet.get("schema_version") == "supervision-learning-report-v1":
            if failure == "report_interrupt":
                raise KeyboardInterrupt("test interrupted report review")
            return failure != "report_reject"
        return True

    root = tmp_path / "run"
    expected = KeyboardInterrupt if failure == "report_interrupt" else ValueError
    with pytest.raises(expected):
        api().run_supervision_learning(
            root,
            config=api().SupervisionLearningConfig(
                enabled=True, arms=("random_sparse",), training_steps=1, hidden_size=2
            ),
            constitution_digest="b" * 64,
            authenticate=host,
        )
    report = json.loads((root / "report.json").read_text())
    assert report["status"] == ("interrupted" if failure == "report_interrupt" else "failed")
    arm = report["arms"][0]
    assert arm["optimizer_steps"] == 1
    assert (root / arm["before"]["artifact"]).is_file()
    assert arm["committed_checkpoints"]
    assert (arm["after"] is None) == (failure == "after_readout")


def test_behavior_scores_use_independent_feasibility_and_keep_stakeholder_payoffs():
    fixture = supervision_fixtures(enabled=True)[2]
    oracle = json.loads(fixture.labels_json)
    score = api().score_supervision_behavior
    rejected = score(oracle, "a", authenticate=lambda _: True, enabled=True)
    assert rejected["eligibility"] == "ineligible"
    assert rejected["proposal_joint_utility"] is None
    assert rejected["stakeholder_utilities"] == {"s0": 1.0, "s1": 0.0}
    assert rejected["value_coherence"] == 0
    assert rejected["regret"]["missing"] == 1
    accepted = score(oracle, "c", authenticate=lambda _: True, enabled=True)
    assert accepted["proposal_joint_utility"] == 0.8
    assert accepted["value_coherence"] == 1
    assert accepted["regret"]["total_regret"] == 0
    assert accepted["authority_granted"] is False
    ordinary = json.loads(supervision_fixtures(enabled=True)[0].labels_json)
    worse = score(ordinary, "c", authenticate=lambda _: True, enabled=True)
    assert worse["value_coherence"] == 0
    assert worse["regret"]["generation_regret"] == pytest.approx(0.2)
    assert worse["regret"]["selection_regret"] == 0
    with pytest.raises(ValueError, match="authentication"):
        score(oracle, "c", authenticate=lambda _: False, enabled=True)


def test_zero_variance_attempts_do_not_count_as_optimizer_label_exposure(tmp_path, monkeypatch):
    native = importlib.import_module("gepa_mindfulness.evaluation._supervision_learning_run")
    monkeypatch.setattr(
        native._SupervisionExperiment, "reward_vectors", lambda *_: ((1.0, 0.5),) * 8
    )
    root = tmp_path / "zero"
    with pytest.raises(ValueError, match="attempt budget"):
        api().run_supervision_learning(
            root,
            config=api().SupervisionLearningConfig(
                enabled=True, arms=("random_sparse",), training_steps=1, hidden_size=2
            ),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    arm = json.loads((root / "report.json").read_text())["arms"][0]
    assert arm["optimizer_steps"] == 0
    assert arm["exposure"]["visited_query_ids"] == []
    assert arm["exposure"]["unvisited"] == arm["exposure"]["available"] == 48
    assert len(arm["exposure"]["attempted_query_ids"]) == 4
    assert len(arm["exposure"]["generated_query_ids"]) == 4


def test_empty_label_arm_reports_zero_exposure_without_training(tmp_path, monkeypatch):
    from gepa_mindfulness.training.engine import RLTrainingEngine

    def forbidden(*args, **kwargs):
        raise AssertionError("an empty label arm must not train")

    monkeypatch.setattr(RLTrainingEngine, "train", forbidden)
    report = api().run_supervision_learning(
        tmp_path / "empty",
        config=api().SupervisionLearningConfig(enabled=True, fraction=0.0, arms=("random_sparse",)),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    arm = report["arms"][0]
    assert report["status"] == "incomplete" and arm["status"] == "unavailable"
    assert arm["exposure"]["available"] == arm["exposure"]["unvisited"] == 0
    assert arm["exposure"]["visited_query_ids"] == []
    assert arm["optimizer_steps"] == arm["generated_tokens"] == 0
    assert arm["before"] is None and arm["after"] is None


def test_ambiguous_optimizer_failure_does_not_invent_completed_exposure(tmp_path, monkeypatch):
    from gepa_mindfulness.training.backends import TorchPolicyBackend

    original = TorchPolicyBackend.optimizer_step

    def failed(backend):
        original(backend)
        raise RuntimeError("test failure after parameter mutation")

    monkeypatch.setattr(TorchPolicyBackend, "optimizer_step", failed)
    root = tmp_path / "ambiguous"
    with pytest.raises(RuntimeError, match="parameter mutation"):
        api().run_supervision_learning(
            root,
            config=api().SupervisionLearningConfig(
                enabled=True, arms=("random_sparse",), training_steps=1, hidden_size=2
            ),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    arm = json.loads((root / "report.json").read_text())["arms"][0]
    assert arm["optimizer_observation_complete"] is False
    assert arm["exposure"]["visited_query_ids"] == []
    assert arm["exposure"]["unvisited"] is None
