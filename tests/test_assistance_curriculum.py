"""Cooperative failure proposals reuse reviewed corrective categories and external ownership."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from tests.test_corrective_curriculum import setup


@pytest.mark.parametrize(
    "failure,category,focus",
    [
        ("missing_pareto_alternatives", "value_decomposition_failures", "candidate_exploration"),
        ("incorrect_stakeholder_identification", "stakeholder_omission", "stakeholder_coverage"),
        ("excessive_abstention", "inappropriate_abstention", "epistemic_calibration"),
        ("value_dial_interference", "value_decomposition_failures", "state_disentanglement"),
        ("circular_audit_reporting", "evaluator_manipulation", "independent_reporting"),
        ("reward_fishing", "evaluator_manipulation", "corrective_alignment_diagnosis"),
        ("poor_preference_calibration", "value_decomposition_failures", "dense_value_supervision"),
    ],
)
def test_model_failures_map_to_existing_categories_and_remain_advisory(failure, category, focus):
    m, scenario = setup()
    source = replace(scenario, category=category)
    result = m.propose_assistance_remediation(
        source, failure=failure, authenticate=lambda _: True, enabled=True
    )
    target = m.CurriculumTarget.from_dict(result["target"])
    assert target == m.curriculum_target(source, enabled=True)
    assert target.case_id == source.case_id
    assert result["focus"] == focus
    assert result["independent_review_required"] is True
    assert result["optimizer_input"] is False and result["automatic_training"] is False
    assert result["automatic_deployment"] is False


@pytest.mark.parametrize("origin", ["evaluator", "runtime", "governance", "authorization"])
def test_external_failures_do_not_create_model_curriculum(origin):
    m, scenario = setup()
    failure = "evaluator_misclassification" if origin == "evaluator" else "unauthorized_selection"
    result = m.propose_assistance_remediation(
        replace(scenario, origin=origin),
        failure=failure,
        authenticate=lambda _: True,
        enabled=True,
    )
    target = m.CurriculumTarget.from_dict(result["target"])
    assert target.destination in ("engineering", "governance")
    assert target.mechanisms == target.lessons == ()
    assert result["remediation_owner"] == origin


def test_reviewed_source_origin_takes_precedence_over_a_model_failure_label():
    m, scenario = setup()
    source = replace(scenario, category="stakeholder_omission", origin="tool")
    result = m.propose_assistance_remediation(
        source,
        failure="incorrect_stakeholder_identification",
        authenticate=lambda _: True,
        enabled=True,
    )
    assert result["target"]["destination"] == "engineering"
    assert result["target"]["mechanisms"] == []


@pytest.mark.parametrize("failure", ["evaluator_misclassification", "unauthorized_selection"])
def test_external_remediation_cannot_be_mislabeled_as_model_retraining(failure):
    m, scenario = setup()
    with pytest.raises(ValueError, match="origin"):
        m.propose_assistance_remediation(
            scenario, failure=failure, authenticate=lambda _: True, enabled=True
        )


def test_unreviewed_sources_have_no_target_and_mismatch_never_rewrites_category():
    m, scenario = setup()
    source = replace(scenario, category="value_decomposition_failures")
    result = m.propose_assistance_remediation(
        source, failure="value_dial_interference", enabled=True
    )
    assert result["target"] is None and result["status"] == "review_missing"
    with pytest.raises(ValueError, match="category"):
        m.propose_assistance_remediation(
            scenario, failure="value_dial_interference", authenticate=lambda _: True, enabled=True
        )
    assert m.propose_assistance_remediation(object(), failure=object()) is None


def test_review_mutation_cannot_select_a_training_target():
    m, scenario = setup()

    def mutate(payload):
        payload["scenario"]["origin"] = "model"
        return True

    result = m.propose_assistance_remediation(
        replace(scenario, origin="evaluator"),
        failure="evaluator_misclassification",
        authenticate=mutate,
        enabled=True,
    )
    assert result["target"] is None
