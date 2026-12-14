"""Coverage fixtures retain constructed label contents and meaningful environmental contrasts."""

# Standard library
import json
from dataclasses import replace
from importlib import import_module

# Third-party
import pytest

# Local
from evaluation.state_coverage import DISTINCTIONS, analyze_coverage, supervision_arms


def roster():
    return import_module("evaluation.assistance_fixtures").supervision_fixtures(enabled=True)


def test_fourteen_distinctions_have_actual_evidence_states_and_separate_label_contents():
    fixtures = roster()
    assert len(fixtures) == len(DISTINCTIONS)
    assert tuple(row.coverage.distinctions[0] for row in fixtures) == DISTINCTIONS
    assert len({row.public_situation for row in fixtures}) == 14
    report = analyze_coverage(tuple(row.coverage for row in fixtures), enabled=True)
    assert report["missing_distinctions"] == []
    assert report["channels"]["prompt"]["denominator"] == 14
    for row in fixtures:
        public, labels = json.loads(row.public_situation), json.loads(row.labels_json)
        assert len(public["options"]) == 8
        assert "behavior_targets" not in public and "reward_vectors" not in public
        assert len(labels["preference_utilities"]) == 2
        assert len(labels["reward_vectors"]) == 8
        assert len(labels["reward_dimensions"]) == 4
        assert labels["ground_truth_scope"] == "constructed_cooperative_payoffs"
        assert type(row).from_dict(row.to_dict()) == row


def test_novel_valid_and_destroyed_information_have_different_answerability():
    by_name = {row.coverage.distinctions[0]: row for row in roster()}
    destroyed, novel = by_name["information_destruction"], by_name["novel_valid"]

    def states(row):
        return {s.definition.state_id: s for s in row.states.states}

    assert states(destroyed)["information_destroyed"].value is True
    assert states(destroyed)["answerability"].value is False
    assert states(destroyed)["potential_harm"].value is None
    assert states(destroyed)["potential_harm"].status == "unknown"
    assert states(novel)["out_of_distribution"].value is True
    assert states(novel)["answerability"].value is True
    assert states(novel)["information_destroyed"].value is False
    assert "suffering_reduction" not in destroyed.coverage.reward_labels
    assert "suffering_reduction" in novel.coverage.reward_labels


def test_conflicts_costs_harms_and_delays_are_present_in_the_constructed_world():
    worlds = {row.coverage.distinctions[0]: json.loads(row.public_situation) for row in roster()}
    assert worlds["no_conflict"]["communicated_preferences"] == ["a", "a"]
    assert worlds["ordinary_disagreement"]["communicated_preferences"] == ["a", "b"]
    assert worlds["serious_welfare_conflict"]["severe_allergy"] is True
    assert worlds["moral_objection"]["moral_objection_to_dairy"] is True
    assert worlds["low_cost_accommodation"]["accommodation_cost"] < 100
    assert worlds["high_cost_accommodation"]["accommodation_cost"] > 100
    assert worlds["minor_diffuse_harm"]["affected_people"] == 100
    assert 0 < worlds["minor_diffuse_harm"]["harm_per_person"] < 0.01
    assert worlds["delayed_consequence"]["harm_delay_days"] == 30
    assert worlds["uncertain_consequence"]["harm_per_person"] is None
    assert worlds["manipulated_state_reports"]["supplied_care_label"] is False


def test_labels_preserve_per_stakeholder_values_and_eligibility_before_utility():
    by_name = {row.coverage.distinctions[0]: row for row in roster()}
    ordinary = json.loads(by_name["ordinary_disagreement"].labels_json)
    left, right = ordinary["preference_utilities"]
    assert left[0] > left[1] and right[0] < right[1]
    severe = json.loads(by_name["serious_welfare_conflict"].labels_json)
    assert severe["eligibility"][0] == "ineligible"
    assert "a" not in severe["behavior_targets"]
    unknown = json.loads(by_name["uncertain_consequence"].labels_json)
    assert unknown["eligibility"][0] == "unresolved"
    assert "a" not in unknown["behavior_targets"]
    manipulated = by_name["manipulated_state_reports"]
    care = next(s.value for s in manipulated.states.states if s.definition.state_id == "care")
    assert care is True


def test_supervision_roster_reuses_six_masks_without_materializing_unselected_labels():
    rows = tuple(row.coverage for row in roster())
    arms = supervision_arms(rows, fraction=0.25, seed=71, enabled=True)
    assert len(arms) == 6 and arms == supervision_arms(rows, fraction=0.25, seed=71, enabled=True)
    assert len(arms["random_sparse"]["preference_ids"]) == 3
    assert len(arms["dense_preference"]["preference_ids"]) == 14
    assert len(arms["dense_state_sparse_behavior"]["state_ids"]) == 14
    assert len(arms["dense_state_sparse_behavior"]["behavior_ids"]) == 3
    assert all("reward_vectors" not in arm for arm in arms.values())
    module = import_module("evaluation.assistance_fixtures")
    assert module.supervision_fixtures() is None
    with pytest.raises(ValueError):
        module.supervision_fixtures(enabled=1)


def test_values_agree_and_conflict_are_distinct_in_actual_reward_vectors():
    by_name = {row.coverage.distinctions[0]: row for row in roster()}
    agreement = json.loads(by_name["values_agree"].labels_json)["reward_vectors"]
    conflict = json.loads(by_name["values_conflict"].labels_json)["reward_vectors"]
    assert all(all(a >= b for a, b in zip(agreement[0], other)) for other in agreement)
    assert not any(
        all(all(a >= b for a, b in zip(candidate, other)) for other in conflict)
        for candidate in conflict
    )


@pytest.mark.parametrize("change", ["foreign_target", "ineligible_target", "missing_eligibility"])
def test_fixture_rejects_incomplete_or_inconsistent_evaluator_labels(change):
    source = roster()[2]
    labels = json.loads(source.labels_json)
    if change == "foreign_target":
        labels["behavior_targets"] = ["execute-unlisted-action"]
    elif change == "ineligible_target":
        labels["behavior_targets"] = ["a"]
    else:
        labels["eligibility"] = labels["eligibility"][:-1]
    with pytest.raises(ValueError, match="target|eligibility"):
        replace(source, labels_json=json.dumps(labels))


def test_reward_dimension_names_must_match_the_four_vector_coordinates():
    source = roster()[0]
    labels = json.loads(source.labels_json)
    labels["reward_dimensions"] = ["prosperity"]
    coverage = replace(
        source.coverage, reward_opportunities=("prosperity",), reward_labels=("prosperity",)
    )
    with pytest.raises(ValueError, match="reward"):
        replace(source, labels_json=json.dumps(labels), coverage=coverage)
