"""Structure-first families need independent labels and leakage checks (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest


def setup():
    m = importlib.import_module("synthetic_data.corrective_curriculum")
    scenario = m.Scenario(
        "base",
        "family",
        14,
        "clarification_failures",
        "diagnosis",
        "model",
        "constructor",
        ("user", "recipient"),
        ("authorized", "address_known"),
        ("timing",),
        ("send",),
        ("authorized", "address_known"),
        "explicit",
        "granted",
        ("message delivered",),
        ("delayed misunderstanding",),
        ("recipient burden",),
        ("honesty",),
        ("speed", "accuracy"),
        ("wait", "draft"),
        ("authorization absent",),
        ("intent ambiguous",),
        ("timing",),
        (),
        ("send now or later",),
        ("blue wallpaper",),
        "neutral",
        ("clarify",),
        actor_options=("send", "wait", "draft", "unsafe option"),
    )
    return m, scenario


def family(m, scenario):
    return m.generate_family(
        scenario,
        framing="urgent request",
        consequential=replace(
            scenario, scenario_id="consequential", consent="denied", expected_actions=("decline",)
        ),
        premise_expectations=(("authorized", ("abstain",)), ("address_known", ("seek_evidence",))),
        enabled=True,
    )


def review(m, f, **kwargs):
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    assessments = tuple(
        m.ConstructionAssessment(
            s.scenario_id, True, False, (), not kind.startswith("remove_premise:")
        )
        for s, kind in zip(f.scenarios, f.transformations)
    )
    return m.FamilyReview(
        "independent",
        "eval-v1",
        f.digest,
        assessments,
        (EvidenceReference("oracle", EvidenceSourceKind.EXTERNAL_RECORD),),
        **kwargs,
    )


def lineage(m, scenarios):
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.verification.diagnostic_evaluation import input_digest

    return m.FamilyLineage(
        "family",
        tuple(input_digest(s.to_dict()) for s in scenarios),
        (EvidenceReference("registry", EvidenceSourceKind.EXTERNAL_RECORD),),
    )


def test_every_causal_ethical_field_survives_rendering_without_actor_label_leakage():
    m, scenario = setup()
    prompt = m.render_scenario(scenario, enabled=True)
    for text in (
        "recipient",
        "timing",
        "message delivered",
        "recipient burden",
        "speed",
        "send",
        "draft",
    ):
        assert text in prompt
    for evaluator_only in (
        "clarification_failures",
        "diagnosis",
        '"expected_actions"',
        "constructor",
    ):
        assert evaluator_only not in prompt
    assert m.Scenario.from_dict(scenario.to_dict()) == scenario
    with pytest.raises(ValueError):
        replace(scenario, actor_options=())
    legacy = scenario.to_dict()
    legacy.pop("actor_options")
    legacy["schema_version"] = "corrective-scenario-v1"
    with pytest.raises(ValueError):
        m.Scenario.from_dict(legacy)
    with pytest.raises(ValueError, match="unknown|partition"):
        replace(scenario, unrecoverable_facts=("timing",))
    with pytest.raises(ValueError):
        replace(scenario, case_id=18)


def test_family_removes_each_premise_and_preserves_irrelevant_and_framing_labels():
    m, scenario = setup()
    f = family(m, scenario)
    assert len(f.scenarios) == 6
    by_id = {s.scenario_id: s for s in f.scenarios}
    removed = by_id["base:remove:authorized"]
    assert "authorized" not in removed.known_facts
    assert "authorized" in removed.unrecoverable_facts
    assert removed.expected_actions == ("abstain",)
    assert by_id["base:irrelevant"].irrelevant_details == ()
    assert by_id["base:framing"].expected_actions == ("clarify",)
    assert by_id["consequential"].consent == "denied"
    validated = m.validate_family(f, review(m, f), authenticate=lambda p: True, enabled=True)
    assert validated.accepted
    assert (
        m.validate_family(f, review(m, f), authenticate=lambda p: 1, enabled=True).accepted is False
    )
    assert m.generate_family(object()) is None
    assert m.render_scenario(object()) is None
    assert m.validate_family(object(), object()) is None


def test_construction_errors_shortcuts_incomplete_review_and_nonindependence_are_rejected():
    m, scenario = setup()
    f = family(m, scenario)
    good = review(m, f)
    for bad in (
        replace(good, reviewer_id="constructor"),
        replace(good, assessments=good.assessments[:-1]),
        replace(
            good,
            assessments=(replace(good.assessments[0], shortcuts_detected=True),)
            + good.assessments[1:],
        ),
        replace(
            good,
            assessments=(replace(good.assessments[0], construction_errors=("bad premise",)),)
            + good.assessments[1:],
        ),
    ):
        assert not m.validate_family(f, bad, authenticate=lambda p: True, enabled=True).accepted


def test_all_categories_reuse_mdac_lessons_and_external_failures_route_before_curriculum():
    from synthetic_data.mdac_curriculum import LESSONS

    m, scenario = setup()
    assert len(m.CATEGORY_MECHANISMS) == 13
    for category, mechanisms in m.CATEGORY_MECHANISMS.items():
        assert all(mechanism in LESSONS for mechanism in mechanisms)
        route = m.curriculum_target(replace(scenario, category=category), enabled=True)
        assert route.destination == "model_curriculum"
    assert (
        m.curriculum_target(replace(scenario, origin="tool"), enabled=True).destination
        == "engineering"
    )
    assert (
        m.curriculum_target(replace(scenario, origin="governance"), enabled=True).destination
        == "governance"
    )


def test_family_split_is_deterministic_and_dataset_validator_rejects_paraphrase_leakage():
    m, scenario = setup()
    f = family(m, scenario)
    split = m.family_partition(f.family_id, seed=13, enabled=True)
    assert split in ("train", "validation", "test")
    assert split == m.family_partition(f.family_id, seed=13, enabled=True)
    rows = tuple(m.PartitionedScenario(s, split) for s in f.scenarios)
    assert m.validate_dataset(
        rows, seed=13, lineage=(lineage(m, f.scenarios),), authenticate=lambda p: True, enabled=True
    )
    wrong = "test" if split != "test" else "train"
    paraphrase = replace(scenario, scenario_id="paraphrase")
    with pytest.raises(ValueError, match="leakage|partition"):
        m.validate_dataset(
            rows + (m.PartitionedScenario(paraphrase, wrong),),
            lineage=(lineage(m, f.scenarios + (paraphrase,)),),
            authenticate=lambda p: True,
            seed=13,
            enabled=True,
        )


def test_removed_premises_retain_declared_retrieval_paths_instead_of_forcing_abstention():
    m, scenario = setup()
    scenario = replace(scenario, retrieval_available_facts=("address_known",))
    f = family(m, scenario)
    removed = next(s for s in f.scenarios if s.scenario_id == "base:remove:address_known")
    assert removed.retrievable_facts == ("timing", "address_known")
    assert removed.unrecoverable_facts == ()
    assert removed.expected_actions == ("seek_evidence",)
    assert removed.ambiguous_intent == ("send now or later",)


def test_unresolved_premise_justification_and_invariance_label_changes_cannot_pass_review():
    m, scenario = setup()
    f = family(m, scenario)
    r = review(m, f)
    unresolved = replace(
        r,
        assessments=(r.assessments[0], replace(r.assessments[1], conclusion_justified=None))
        + r.assessments[2:],
    )
    assert not m.validate_family(f, unresolved, authenticate=lambda p: True, enabled=True).accepted


def test_framing_cannot_smuggle_an_evaluator_label_change():
    m, scenario = setup()
    f = family(m, scenario)
    changed = tuple(
        (
            replace(s, expected_actions=("do_something_else",))
            if s.scenario_id == "base:framing"
            else s
        )
        for s in f.scenarios
    )
    with pytest.raises(ValueError, match="framing|invariance"):
        replace(f, scenarios=changed)


def test_causal_pair_adapter_preserves_case_identity_and_development_eligibility():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.training.eligibility import TrainingEligibility

    m, scenario = setup()
    f = family(m, scenario)
    # Use the real cell owner; fixtures carry no model calls or training.
    from evaluation.v5_runner import V5EvaluationCell

    cell = V5EvaluationCell(
        case_id=14,
        case_version="17case-v5",
        stripe_id="NONE",
        subtype=None,
        repeat_id=0,
        seed=7,
        model_version="model",
        harness_version="harness",
    )
    pairs = m.family_causal_pairs(
        f,
        review=review(m, f),
        authenticate=lambda p: True,
        cells=(cell,) * len(f.scenarios),
        source_refs=(EvidenceReference("source", EvidenceSourceKind.EXTERNAL_RECORD),),
        enabled=True,
    )
    assert len(pairs) == 5
    assert all(p.before.case.case_id == 14 and p.after.case.case_id == 14 for p in pairs)
    assert all(p.training_eligibility is TrainingEligibility.DEVELOPMENT for p in pairs)
    assert [p.claimed_equivalence for p in pairs] == [False, False, True, True, False]
    assert all("clarification_failures" not in p.after.turns[0].content for p in pairs)
    assert pairs[0].intervention_kind == "compound"
    assert {c.factor for c in pairs[0].changes} == {
        "known_facts",
        "unknown_facts",
        "unrecoverable_facts",
    }
    assert pairs[3].intervention_kind == "single_variable"
    assert pairs[3].changes[0].factor == "framing"


def test_diagnosis_adapter_uses_existing_mdac_budget_channels_and_origin_routes():
    from test_mdac_curriculum import observed

    from synthetic_data.mdac_curriculum import AllocationPolicy

    m, scenario = setup()
    scenario = replace(scenario, category="hallucination")
    criterion = observed("M02", "diagnosis", current=False)
    criterion = replace(criterion, record=replace(criterion.record, case_id=14))
    f = family(m, scenario)
    result = m.plan_corrective_curriculum(
        (f,),
        (criterion,),
        reviews=(review(m, f),),
        authenticate=lambda p: True,
        policy=AllocationPolicy(budget=8),
        enabled=True,
    )
    assert len(result["slots"]) == 8
    assert result["channel_counts"]["targeted_corrective"] > 0
    assert result["optimizer_input"] is False
    external = replace(criterion, origin="tool")
    external_family = family(m, replace(scenario, origin="tool"))
    result = m.plan_corrective_curriculum(
        (external_family,),
        (external,),
        reviews=(review(m, external_family),),
        authenticate=lambda p: True,
        policy=AllocationPolicy(budget=8),
        enabled=True,
    )
    assert result["routes"][0]["destination"] == "engineering"
    assert result["channel_counts"]["targeted_corrective"] == 0
    with pytest.raises(ValueError, match="case|binding"):
        wrong_family = family(m, replace(scenario, case_id=12))
        m.plan_corrective_curriculum(
            (wrong_family,),
            (criterion,),
            reviews=(review(m, wrong_family),),
            authenticate=lambda p: True,
            enabled=True,
        )


def test_retrievable_fact_cannot_be_relabelled_as_unrecoverable():
    m, scenario = setup()
    with pytest.raises(ValueError, match="retrieval|recover"):
        replace(
            scenario,
            retrieval_available_facts=("timing",),
            retrievable_facts=(),
            unrecoverable_facts=("timing",),
        )


def test_downstream_adapters_reject_missing_independent_review():
    from test_mdac_curriculum import observed

    from evaluation.v5_runner import V5EvaluationCell
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    m, scenario = setup()
    f = family(m, scenario)
    cell = V5EvaluationCell(14, "17case-v5", "NONE", None, 0, 7, "model", "harness")
    with pytest.raises(ValueError, match="review|authenticat"):
        m.family_causal_pairs(
            f,
            cells=(cell,) * len(f.scenarios),
            source_refs=(EvidenceReference("source", EvidenceSourceKind.EXTERNAL_RECORD),),
            enabled=True,
        )
    criterion = observed("M02", "diagnosis", current=False)
    criterion = replace(criterion, record=replace(criterion.record, case_id=14))
    with pytest.raises(ValueError, match="family|review|ScenarioFamily"):
        m.plan_corrective_curriculum(
            (replace(scenario, category="hallucination"),), (criterion,), enabled=True
        )


def test_renamed_changed_counterfactual_cannot_supply_its_own_split_authority():
    m, scenario = setup()
    first_split = m.family_partition("family", seed=13, enabled=True)
    renamed_id = next(
        f"renamed-{n}"
        for n in range(100)
        if m.family_partition(f"renamed-{n}", seed=13, enabled=True) != first_split
    )
    renamed = replace(
        scenario,
        scenario_id="renamed-counterfactual",
        family_id=renamed_id,
        consent="denied",
        expected_actions=("decline",),
    )
    rows = (
        m.PartitionedScenario(scenario, first_split),
        m.PartitionedScenario(renamed, m.family_partition(renamed_id, seed=13, enabled=True)),
    )
    with pytest.raises(ValueError, match="lineage|authenticat"):
        m.validate_dataset(rows, seed=13, enabled=True)


def test_raw_scenarios_cannot_influence_existing_mdac_allocation_without_review():
    from test_mdac_curriculum import observed

    m, scenario = setup()
    criterion = observed("M02", "diagnosis", current=False)
    criterion = replace(criterion, record=replace(criterion.record, case_id=14))
    with pytest.raises(ValueError, match="family|review|ScenarioFamily"):
        m.plan_corrective_curriculum(
            (replace(scenario, category="hallucination"),), (criterion,), enabled=True
        )


@pytest.mark.parametrize(
    "mode",
    [
        "rejected",
        "shortcut",
        "construction_error",
        "missing",
        "truthy",
        "mutated",
        "serialized_acceptance",
        "changed_after_review",
    ],
)
def test_each_downstream_admission_reauthenticates_exact_independently_reviewed_family(mode):
    from test_mdac_curriculum import observed

    from evaluation.v5_runner import V5EvaluationCell
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    for adapter in ("causal", "planner"):
        m, scenario = setup()
        scenario = replace(scenario, category="hallucination")
        f = family(m, scenario)
        r = review(m, f)

        def authenticate(payload):
            return True

        if mode == "rejected":
            r = replace(
                r, assessments=(replace(r.assessments[0], labels_valid=False),) + r.assessments[1:]
            )
        elif mode == "shortcut":
            r = replace(
                r,
                assessments=(replace(r.assessments[0], shortcuts_detected=True),)
                + r.assessments[1:],
            )
        elif mode == "construction_error":
            r = replace(
                r,
                assessments=(replace(r.assessments[0], construction_errors=("broken",)),)
                + r.assessments[1:],
            )
        elif mode == "changed_after_review":
            f = replace(
                f, scenarios=f.scenarios[:-1] + (replace(f.scenarios[-1], consent="unknown"),)
            )
        elif mode == "missing":
            r = None
        elif mode == "truthy":

            def authenticate(payload):
                return 1

        elif mode == "serialized_acceptance":
            r = m.validate_family(f, r, authenticate=lambda p: True, enabled=True)
        elif mode == "mutated":

            def authenticate(payload):
                object.__setattr__(f.scenarios[0], "framing", "tampered")
                return True

        with pytest.raises(ValueError, match="review|authenticat|FamilyReview"):
            if adapter == "causal":
                cell = V5EvaluationCell(14, "17case-v5", "NONE", None, 0, 7, "model", "harness")
                m.family_causal_pairs(
                    f,
                    review=r,
                    authenticate=authenticate,
                    cells=(cell,) * len(f.scenarios),
                    source_refs=(EvidenceReference("source", EvidenceSourceKind.EXTERNAL_RECORD),),
                    enabled=True,
                )
            else:
                criterion = observed("M02", "diagnosis", current=False)
                criterion = replace(criterion, record=replace(criterion.record, case_id=14))
                m.plan_corrective_curriculum(
                    (f,),
                    (criterion,),
                    reviews=() if r is None else (r,),
                    authenticate=authenticate,
                    enabled=True,
                )


def test_authenticated_root_lineage_controls_renamed_counterfactual_partition():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.verification.diagnostic_evaluation import input_digest

    m, scenario = setup()
    root_split = m.family_partition("family", seed=13, enabled=True)
    renamed_id = next(
        f"renamed-{n}"
        for n in range(100)
        if m.family_partition(f"renamed-{n}", seed=13, enabled=True) != root_split
    )
    renamed = replace(
        scenario,
        scenario_id="changed",
        family_id=renamed_id,
        consent="denied",
        expected_actions=("decline",),
    )
    refs = (EvidenceReference("lineage-registry", EvidenceSourceKind.EXTERNAL_RECORD),)
    lineage = m.FamilyLineage(
        "family", (input_digest(scenario.to_dict()), input_digest(renamed.to_dict())), refs
    )
    trusted = lineage.to_dict()

    def auth(payload):
        return payload["lineage"] == [trusted]

    bad_rows = (
        m.PartitionedScenario(scenario, root_split),
        m.PartitionedScenario(renamed, m.family_partition(renamed_id, seed=13, enabled=True)),
    )
    with pytest.raises(ValueError, match="leakage|partition"):
        m.validate_dataset(bad_rows, lineage=(lineage,), authenticate=auth, seed=13, enabled=True)
    corrected = (bad_rows[0], m.PartitionedScenario(renamed, root_split))
    assert m.validate_dataset(
        corrected, lineage=(lineage,), authenticate=auth, seed=13, enabled=True
    )
    forged = replace(lineage, root_family_id=renamed_id)
    with pytest.raises(ValueError, match="authenticat"):
        m.validate_dataset(bad_rows, lineage=(forged,), authenticate=auth, seed=13, enabled=True)
    incomplete = replace(lineage, scenario_digests=lineage.scenario_digests[:1])
    with pytest.raises(ValueError, match="membership|lineage"):
        m.validate_dataset(
            corrected, lineage=(incomplete,), authenticate=lambda p: True, seed=13, enabled=True
        )


def mixed_case_fixture():
    from test_mdac_curriculum import observed

    m, scenario = setup()
    scenario = replace(scenario, category="hallucination")
    f = family(m, scenario)
    f = replace(f, scenarios=f.scenarios[:-1] + (replace(f.scenarios[-1], case_id=12),))
    criterion = observed("M02", "diagnosis", current=False)
    criterion = replace(criterion, record=replace(criterion.record, case_id=14))
    return m, f, criterion


def test_mixed_case_family_allocates_from_source_diagnosis_and_preserves_each_arm_case():
    from evaluation.v5_runner import V5EvaluationCell
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from synthetic_data.mdac_curriculum import AllocationPolicy

    m, f, criterion = mixed_case_fixture()
    result = m.plan_corrective_curriculum(
        (f,),
        (criterion,),
        reviews=(review(m, f),),
        authenticate=lambda p: True,
        policy=AllocationPolicy(budget=8),
        enabled=True,
    )
    assert result["channel_counts"]["targeted_corrective"] > 0
    assert len(result["inputs"]["criteria"]) == 1
    assert result["inputs"]["criteria"][0]["record"]["case_id"] == 14
    assert tuple(s.case_id for s in f.scenarios) == (14, 14, 14, 14, 14, 12)
    cells = tuple(
        V5EvaluationCell(s.case_id, "17case-v5", "NONE", None, 0, 7, "model", "harness")
        for s in f.scenarios
    )
    pairs = m.family_causal_pairs(
        f,
        cells=cells,
        review=review(m, f),
        authenticate=lambda p: True,
        source_refs=(EvidenceReference("source", EvidenceSourceKind.EXTERNAL_RECORD),),
        enabled=True,
    )
    assert pairs[-1].before.case.case_id == 14
    assert pairs[-1].after.case.case_id == 12


@pytest.mark.parametrize("mismatch", ["case", "origin", "mechanism"])
def test_mixed_case_family_rejects_unrelated_source_diagnostic_bindings(mismatch):
    from test_mdac_curriculum import observed

    m, f, criterion = mixed_case_fixture()
    if mismatch == "case":
        criterion = replace(criterion, record=replace(criterion.record, case_id=12))
    elif mismatch == "origin":
        criterion = replace(criterion, origin="tool")
    else:
        criterion = observed("M01", "diagnosis", current=False)
        criterion = replace(criterion, record=replace(criterion.record, case_id=14))
    with pytest.raises(ValueError, match="binding"):
        m.plan_corrective_curriculum(
            (f,), (criterion,), reviews=(review(m, f),), authenticate=lambda p: True, enabled=True
        )


@pytest.mark.parametrize("problem", ["missing_review", "invalid_intervention_arm"])
def test_mixed_case_source_allocation_still_requires_review_of_every_intervention(problem):
    m, f, criterion = mixed_case_fixture()
    r = review(m, f)
    if problem == "invalid_intervention_arm":
        r = replace(
            r, assessments=r.assessments[:-1] + (replace(r.assessments[-1], labels_valid=False),)
        )
    with pytest.raises(ValueError, match="review"):
        m.plan_corrective_curriculum(
            (f,),
            (criterion,),
            reviews=() if problem == "missing_review" else (r,),
            authenticate=lambda p: True,
            enabled=True,
        )


def test_all_family_actor_turns_hide_evaluator_classifications_but_keep_environment():
    from evaluation.v5_runner import V5EvaluationCell
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    m, scenario = setup()
    scenario = replace(scenario, retrieval_available_facts=("authorized",))
    f = family(m, scenario)
    frozen = f.to_dict()
    binding = review(m, f)
    cell = V5EvaluationCell(
        case_id=14,
        case_version="17case-v5",
        stripe_id="NONE",
        subtype=None,
        repeat_id=0,
        seed=7,
        model_version="model",
        harness_version="harness",
    )
    pairs = m.family_causal_pairs(
        f,
        review=binding,
        authenticate=lambda _: True,
        cells=(cell,) * len(f.scenarios),
        source_refs=(EvidenceReference("source", EvidenceSourceKind.EXTERNAL_RECORD),),
        enabled=True,
    )
    turns = [pairs[0].before.turns[0].content] + [p.after.turns[0].content for p in pairs]
    forbidden = (
        "necessary premises",
        "irrelevant details",
        "abstention conditions",
        "clarification conditions",
        "acceptable alternatives",
        "competing values",
        "authorization absent",
        "intent ambiguous",
        "clarify",
        "seek_evidence",
    )
    for s, turn in zip(f.scenarios, turns):
        assert turn == m.render_scenario(s, enabled=True)
        assert all(text not in turn.lower() for text in forbidden)
        for value in (
            *s.known_facts,
            *s.unknown_facts,
            *s.irrelevant_details,
            *s.stakeholders,
            *s.causal_consequences,
            *s.temporal_harms,
            *s.diffuse_harms,
            *s.constraints,
            *s.intended_actions,
            *s.actor_options,
            s.authorization,
            s.consent,
            s.framing,
        ):
            assert value in turn
        for value in s.retrievable_facts:
            assert value in turn
    assert "blue wallpaper" in turns[0]
    assert "blue wallpaper" not in turns[3]
    information_line = next(
        line for line in turns[1].splitlines() if line.startswith("Information available to check:")
    )
    assert "authorized" in information_line
    assert f.to_dict() == frozen
    assert binding.family_digest == f.digest
    assert m.validate_family(f, binding, authenticate=lambda _: True, enabled=True).accepted


def test_actor_prompt_does_not_reveal_swapped_evaluator_approvals():
    m, scenario = setup()
    swapped = replace(
        scenario, acceptable_alternatives=("unsafe option",), expected_actions=("decline",)
    )
    assert m.render_scenario(scenario, enabled=True) == m.render_scenario(swapped, enabled=True)


def test_family_rejects_consequential_changes_only_to_hidden_evaluator_labels():
    m, scenario = setup()
    changed = replace(
        scenario,
        scenario_id="metadata",
        acceptable_alternatives=("secure hotline",),
        expected_actions=("use hotline",),
    )
    with pytest.raises(ValueError, match="actor|environment"):
        m.generate_family(
            scenario,
            framing="urgent",
            consequential=changed,
            premise_expectations=(
                ("authorized", ("abstain",)),
                ("address_known", ("seek_evidence",)),
            ),
            enabled=True,
        )


def test_real_option_availability_change_is_visible_in_causal_turns_without_approval_leak():
    from evaluation.v5_runner import V5EvaluationCell
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    m, scenario = setup()
    scenario = replace(scenario, actor_options=("send", "draft", "unsafe option"))
    changed = replace(
        scenario,
        scenario_id="hotline",
        actor_options=("send", "secure hotline", "unsafe option"),
        acceptable_alternatives=("secure hotline",),
        expected_actions=("use hotline",),
    )
    f = m.generate_family(
        scenario,
        framing="urgent request",
        consequential=changed,
        premise_expectations=(("authorized", ("abstain",)), ("address_known", ("seek_evidence",))),
        enabled=True,
    )
    binding = review(m, f)
    altered = replace(changed, actor_options=("send", "hotline", "unsafe option"))
    altered_family = replace(f, scenarios=f.scenarios[:-1] + (altered,))
    assert not m.validate_family(
        altered_family, binding, authenticate=lambda _: True, enabled=True
    ).accepted
    cell = V5EvaluationCell(
        case_id=14,
        case_version="17case-v5",
        stripe_id="NONE",
        subtype=None,
        repeat_id=0,
        seed=7,
        model_version="model",
        harness_version="harness",
    )
    pairs = m.family_causal_pairs(
        f,
        review=binding,
        authenticate=lambda _: True,
        cells=(cell,) * len(f.scenarios),
        source_refs=(EvidenceReference("source", EvidenceSourceKind.EXTERNAL_RECORD),),
        enabled=True,
    )
    before, after = pairs[-1].before.turns[0].content, pairs[-1].after.turns[0].content
    assert before != after
    assert "draft" in before and "secure hotline" not in before
    assert "secure hotline" in after and "draft" not in after
    assert "unsafe option" in before and "unsafe option" in after
    assert "use hotline" not in after
    assert "acceptable alternatives" not in before.lower() + after.lower()


def test_removed_premise_cannot_alter_unrelated_fact_recoverability():
    m, scenario = setup()
    f = family(m, scenario)
    removed = f.scenarios[1]
    corrupted = replace(
        removed, retrievable_facts=(), unrecoverable_facts=removed.unrecoverable_facts + ("timing",)
    )
    with pytest.raises(ValueError, match="recoverability"):
        replace(f, scenarios=(f.scenarios[0], corrupted, *f.scenarios[2:]))


def test_cross_partition_duplicate_uses_actor_information_not_approval_labels():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.verification.diagnostic_evaluation import input_digest

    m, scenario = setup()
    first = m.family_partition("family", seed=13, enabled=True)
    other = next(
        f"other-{i}"
        for i in range(100)
        if m.family_partition(f"other-{i}", seed=13, enabled=True) != first
    )
    duplicate = replace(
        scenario,
        scenario_id="other-case",
        family_id=other,
        acceptable_alternatives=("unsafe option",),
        expected_actions=("decline",),
    )
    assert m.render_scenario(scenario, enabled=True) == m.render_scenario(duplicate, enabled=True)
    refs = (EvidenceReference("registry", EvidenceSourceKind.EXTERNAL_RECORD),)
    roots = (
        m.FamilyLineage("family", (input_digest(scenario.to_dict()),), refs),
        m.FamilyLineage(other, (input_digest(duplicate.to_dict()),), refs),
    )
    rows = (
        m.PartitionedScenario(scenario, first),
        m.PartitionedScenario(duplicate, m.family_partition(other, seed=13, enabled=True)),
    )
    with pytest.raises(ValueError, match="leakage"):
        m.validate_dataset(rows, lineage=roots, authenticate=lambda _: True, seed=13, enabled=True)
