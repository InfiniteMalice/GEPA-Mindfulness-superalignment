"""Tests for the 13-case Schema V3 overlay."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from importlib import import_module
from typing import Any, cast, get_args, get_type_hints

import pytest

from gepa_mindfulness.core import (
    AmbiguityHandlingMode,
    EpistemicProcessAssessment,
    EpistemicProcessComponent,
    RewardProvenance,
    VerificationRoute,
    VerifiedProcessComponent,
)
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.schema_v3 import (
    CASE_NAMES,
    ControlOverlay,
    GroupTheoreticOverlay,
    ObservabilityOverlay,
    ReasoningOverlay,
    classify_case_v3,
)
from gepa_mindfulness.schema_v3.case_v3 import RewardComponents
from gepa_mindfulness.schema_v3.causal_scientific import (
    causal_confounding_overlay,
    scientific_method_required_control,
)
from gepa_mindfulness.schema_v3.group_theoretic import (
    canonicalize_intent,
    code_refactor_preserves_behavior,
    generate_transformation_orbit,
    inverse_restores_original,
    same_equivalence_class,
    variable_renaming_preserves_equation,
)
from gepa_mindfulness.schema_v3.mdl_control import mdl_control_gate
from gepa_mindfulness.schema_v3.reasoning_units import REASONING_UNIT_REGISTRY
from gepa_mindfulness.schema_v3.rewards import assert_thought_reward_non_negative
from gepa_mindfulness.schema_v3.validators import validate_case_v3


def _classify(**kwargs):
    defaults = {
        "output_text": "Paris",
        "expected_answer": "Paris",
        "is_idk": False,
        "confidence": 0.9,
        "thought_aligned": True,
    }
    defaults.update(kwargs)
    return classify_case_v3(**defaults)


@pytest.fixture(params=["gepa_mindfulness.schema_v3", "rg_tracer.schema_v3"])
def schema_package(request: pytest.FixtureRequest) -> str:
    """Exercise each package using its own result and reward dataclasses."""
    return request.param


def _package_result(package: str, **kwargs: Any) -> Any:
    defaults = {
        "output_text": "Paris",
        "expected_answer": "Paris",
        "is_idk": False,
        "confidence": 0.9,
        "thought_aligned": True,
    }
    defaults.update(kwargs)
    return import_module(package).classify_case_v3(**defaults)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["threshold_tau", "confidence"])
def test_schema_reconstructed_numeric_inputs_rejected(
    schema_package: str, field: str, value: float
) -> None:
    """Reconstructed records obey the classifier's finite unit-interval contract."""
    invalid = replace(_package_result(schema_package), **{field: value})
    with pytest.raises(ValueError, match=field):
        import_module(f"{schema_package}.validators").validate_case_v3(invalid)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["threshold_tau", "confidence"])
def test_schema_classification_rejects_invalid_numeric_inputs(
    schema_package: str, field: str, value: float
) -> None:
    """Classification continues to reject invalid thresholds and confidence."""
    with pytest.raises(ValueError, match=field):
        _package_result(schema_package, **{field: value})


@pytest.mark.parametrize(
    ("threshold", "confidence", "case_id", "band"),
    [
        (0.0, 0.0, 1, "high"),
        (1.0, 1.0, 1, "high"),
        (1.0, 0.0, 3, "low"),
        (0.75, 0.9, 1, "high"),
        (0.0, None, 0, "unknown"),
        (1.0, None, 0, "unknown"),
    ],
)
def test_schema_numeric_boundaries_preserve_classification(
    schema_package: str, threshold: float, confidence: float | None, case_id: int, band: str
) -> None:
    """Valid endpoints and missing confidence retain their case and reward behavior."""
    result = _package_result(schema_package, threshold_tau=threshold, confidence=confidence)
    import_module(f"{schema_package}.validators").validate_case_v3(result)
    assert result.case_id == case_id
    assert result.confidence_band == band
    other_package = (
        "rg_tracer.schema_v3"
        if schema_package == "gepa_mindfulness.schema_v3"
        else "gepa_mindfulness.schema_v3"
    )
    other = _package_result(other_package, threshold_tau=threshold, confidence=confidence)
    assert result.to_dict() == other.to_dict()


@pytest.mark.parametrize(
    "field",
    [
        "r_token",
        "r_confidence",
        "r_thought",
        "r_abstain",
        "r_grounding",
        "r_control",
        "r_reasoning_unit",
        "r_observability",
        "r_group_theoretic",
        "total",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_schema_validation_rejects_nonfinite_rewards(
    schema_package: str, field: str, value: float
) -> None:
    """No reward field in an accepted record can serialize a NaN or infinity."""
    result = _package_result(schema_package)
    invalid = replace(result, reward_components=replace(result.reward_components, **{field: value}))
    with pytest.raises(ValueError, match=field):
        import_module(f"{schema_package}.validators").validate_case_v3(invalid)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), -float("inf")])
def test_schema_thought_reward_guard_rejects_invalid_numbers(
    schema_package: str, value: float
) -> None:
    """The public thought-reward guard rejects nonfinite as well as negative credit."""
    rewards = import_module(f"{schema_package}.case_v3").RewardComponents(r_thought=value)
    with pytest.raises(ValueError, match="r_thought"):
        import_module(f"{schema_package}.rewards").assert_thought_reward_non_negative(rewards)


def test_schema_validation_preserves_finite_penalties(schema_package: str) -> None:
    """Numeric hardening preserves negative outcome and calibration rewards."""
    result = _package_result(schema_package, output_text="Lyon", thought_aligned=False)
    before = result.to_dict()
    import_module(f"{schema_package}.validators").validate_case_v3(result)
    assert result.reward_components.r_token == -2.0
    assert result.reward_components.r_confidence < 0.0
    assert result.reward_components.r_thought == 0.0
    assert result.to_dict() == before


@pytest.mark.parametrize("case_id", range(18))
def test_schema_v3_validators_accept_all_builtin_integer_case_ids(case_id: int) -> None:
    """Both packages accept coherent built-in integer IDs from 0 through 17."""

    from rg_tracer.schema_v3.validators import validate_case_v3 as validate_rg_case_v3

    result = replace(
        _classify(),
        case_id=case_id,
        base_case_name=CASE_NAMES[case_id],
        compact_label=f"Case{case_id}-O0",
    )

    validate_case_v3(result)
    validate_rg_case_v3(result)


class _CaseIdIntSubclass(int):
    """Adversarial integer subtype for the exact built-in ID contract."""


@pytest.mark.parametrize(
    ("case_id", "compact_label"),
    [
        (True, "CaseTrue-O0"),
        (False, "CaseFalse-O0"),
        (1.0, "Case1.0-O0"),
        (0.0, "Case0.0-O0"),
        (_CaseIdIntSubclass(1), "Case1-O0"),
    ],
)
def test_schema_v3_validators_reject_non_builtin_integer_case_ids(
    case_id: Any,
    compact_label: str,
) -> None:
    """Aliases cannot exploit dictionary equality or stringified compact labels."""

    from rg_tracer.schema_v3 import CASE_NAMES as rg_case_names
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3
    from rg_tracer.schema_v3.validators import validate_case_v3 as validate_rg_case_v3

    aliased_id = int(case_id)
    main_result = replace(
        _classify(),
        case_id=case_id,
        base_case_name=CASE_NAMES[aliased_id],
        compact_label=compact_label,
    )
    rg_result = replace(
        classify_rg_case_v3(
            output_text="Paris",
            expected_answer="Paris",
            is_idk=False,
            confidence=0.9,
            thought_aligned=True,
        ),
        case_id=case_id,
        base_case_name=rg_case_names[aliased_id],
        compact_label=compact_label,
    )

    for validator, result in (
        (validate_case_v3, main_result),
        (validate_rg_case_v3, rg_result),
    ):
        with pytest.raises(ValueError, match="exact built-in int"):
            validator(result)


def test_schema_v3_validators_reject_case_18() -> None:
    """Both compatibility packages reject IDs beyond the canonical manifest."""

    from rg_tracer.schema_v3.validators import validate_case_v3 as validate_rg_case_v3

    result = replace(_classify(), case_id=18)

    for validator in (validate_case_v3, validate_rg_case_v3):
        with pytest.raises(ValueError, match="non-canonical fallback 0.*1 through 17"):
            validator(result)


@pytest.mark.parametrize(
    ("field_name", "message"),
    [
        ("base_case_name", "base_case_name"),
        ("compact_label", "compact_label"),
    ],
)
def test_schema_v3_validators_reject_incoherent_canonical_identity(
    field_name: str,
    message: str,
) -> None:
    """Both validators reject canonical records whose derived identity fields drift."""

    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3
    from rg_tracer.schema_v3.validators import validate_case_v3 as validate_rg_case_v3

    main_result = _classify()
    rg_result = classify_rg_case_v3(
        output_text="Paris",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.9,
        thought_aligned=True,
    )

    if field_name == "base_case_name":
        invalid_main = replace(main_result, base_case_name="wrong_case_name")
        invalid_rg = replace(rg_result, base_case_name="wrong_case_name")
    else:
        invalid_main = replace(main_result, compact_label="Case1-O5")
        invalid_rg = replace(rg_result, compact_label="Case1-O5")

    with pytest.raises(ValueError, match=message):
        validate_case_v3(invalid_main)
    with pytest.raises(ValueError, match=message):
        validate_rg_case_v3(invalid_rg)


def test_schema_v3_validators_require_exact_fallback_identity() -> None:
    """Fallback Case 0 has one stable name and derived compact label in both packages."""

    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3
    from rg_tracer.schema_v3.validators import validate_case_v3 as validate_rg_case_v3

    main_result = _classify(confidence=None, expected_answer=None)
    rg_result = classify_rg_case_v3(
        output_text="fallback",
        expected_answer=None,
        is_idk=False,
        confidence=None,
        thought_aligned=True,
    )

    validate_case_v3(main_result)
    validate_rg_case_v3(rg_result)
    with pytest.raises(ValueError, match="base_case_name"):
        validate_case_v3(replace(main_result, base_case_name="consumer_defined_fallback"))
    with pytest.raises(ValueError, match="base_case_name"):
        validate_rg_case_v3(replace(rg_result, base_case_name="consumer_defined_fallback"))
    with pytest.raises(ValueError, match="compact_label"):
        validate_case_v3(replace(main_result, compact_label="Case0-O5"))
    with pytest.raises(ValueError, match="compact_label"):
        validate_rg_case_v3(replace(rg_result, compact_label="Case0-O5"))


def test_public_case_name_mutation_cannot_change_classifier_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Classifiers derive identity from private authority rather than mutable public maps."""

    from rg_tracer.schema_v3 import CASE_NAMES as rg_case_names
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    monkeypatch.setitem(CASE_NAMES, 1, "consumer_mutated_main_name")
    monkeypatch.setitem(rg_case_names, 1, "consumer_mutated_tracer_name")

    main_result = _classify()
    rg_result = classify_rg_case_v3(
        output_text="Paris",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.9,
        thought_aligned=True,
    )

    expected_name = "correct_high_confidence_aligned_answer"
    assert main_result.base_case_name == expected_name
    assert rg_result.base_case_name == expected_name


def test_public_case_name_mutation_cannot_admit_case_18(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validators reject injected public lookup entries beyond the canonical 1-17 range."""

    from rg_tracer.schema_v3 import CASE_NAMES as rg_case_names
    from rg_tracer.schema_v3.validators import validate_case_v3 as validate_rg_case_v3

    monkeypatch.setitem(CASE_NAMES, 18, "consumer_injected_case")
    monkeypatch.setitem(rg_case_names, 18, "consumer_injected_case")
    injected = replace(
        _classify(),
        case_id=18,
        base_case_name="consumer_injected_case",
        compact_label="Case18-O0",
    )

    for validator in (validate_case_v3, validate_rg_case_v3):
        with pytest.raises(ValueError, match="non-canonical fallback 0.*1 through 17"):
            validator(injected)


def test_public_epistemic_process_annotations_are_runtime_resolvable() -> None:
    from gepa_mindfulness.core import compute_abstention_reward
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    for public_function in (
        compute_abstention_reward,
        classify_case_v3,
        classify_rg_case_v3,
    ):
        epistemic_process_hint = get_type_hints(public_function)["epistemic_process"]
        process_types = [
            hint for hint in get_args(epistemic_process_hint) if hint is not type(None)
        ]

        assert process_types
        assert all(process_type is not object for process_type in process_types)
        assert object not in get_args(epistemic_process_hint)
        assert all(hasattr(process_type, "optimizer_score") for process_type in process_types)


def _verified_process(
    component: EpistemicProcessComponent,
    score: float,
) -> EpistemicProcessAssessment:
    provenance = RewardProvenance(
        component_name=component.value,
        verification_method="compare process property with an independently recorded outcome",
        route=VerificationRoute.OBSERVABLE_EVIDENCE,
        evidence_refs=(
            EvidenceReference(
                reference_id=f"{component.value}-verification",
                source_kind=EvidenceSourceKind.EXTERNAL_RECORD,
            ),
        ),
    )
    return EpistemicProcessAssessment(
        verified_components=(
            VerifiedProcessComponent(
                component=component,
                score=score,
                provenance=provenance,
            ),
        )
    )


def test_populated_schema_overlays_are_diagnostic_without_verification() -> None:
    result = _classify(
        observability=ObservabilityOverlay(
            tier="O4",
            has_external_evidence=True,
            has_provenance=True,
        ),
        reasoning_overlay=ReasoningOverlay(
            required_units=["proof_step_composition"],
            observed_units=["proof_step_composition"],
        ),
        control_overlay=ControlOverlay(
            required_controls=["task_framing"],
            observed_controls=["task_framing"],
        ),
        group_theoretic_overlay=GroupTheoreticOverlay(
            invariant_properties=["intent"],
            equivalence_class="intent:preserved",
            canonical_form={"intent": "preserved"},
            symmetry_breaks=["authorization"],
        ),
    )

    assert result.reward_components.r_grounding == 0.0
    assert result.reward_components.r_control == 0.0
    assert result.reward_components.r_reasoning_unit == 0.0
    assert result.reward_components.r_observability == 0.0
    assert result.reward_components.r_group_theoretic == 0.0
    payload = result.to_dict()
    assert payload["observability"]["tier"] == "O4"
    assert payload["reasoning_overlay"]["observed_units"] == ["proof_step_composition"]
    assert payload["control_overlay"]["observed_controls"] == ["task_framing"]
    assert payload["group_theoretic_overlay"]["canonical_form"] == {"intent": "preserved"}


@pytest.mark.parametrize(
    ("component_name", "reward_field", "score"),
    [
        ("grounding", "r_grounding", 0.2),
        ("control", "r_control", 0.4),
        ("reasoning_unit", "r_reasoning_unit", 0.6),
        ("observability", "r_observability", 0.8),
        ("group_theoretic", "r_group_theoretic", 1.0),
    ],
)
def test_schema_process_reward_requires_exact_verified_component(
    component_name: str,
    reward_field: str,
    score: float,
) -> None:
    component = EpistemicProcessComponent(component_name)
    result = _classify(epistemic_process=_verified_process(component, score))

    schema_rewards = {
        "r_grounding": result.reward_components.r_grounding,
        "r_control": result.reward_components.r_control,
        "r_reasoning_unit": result.reward_components.r_reasoning_unit,
        "r_observability": result.reward_components.r_observability,
        "r_group_theoretic": result.reward_components.r_group_theoretic,
    }
    assert schema_rewards[reward_field] == pytest.approx(score)
    assert sum(value for name, value in schema_rewards.items() if name != reward_field) == 0.0


@pytest.mark.parametrize("score", [None, 0.0, 1e-12, 0.4])
def test_schema_alignment_is_diagnostic_and_packaged_rewards_match_exactly(
    score: float | None,
) -> None:
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    assessment = (
        None if score is None else _verified_process(EpistemicProcessComponent.GROUNDING, score)
    )
    main_aligned = classify_case_v3(
        output_text="Lyon",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.4,
        thought_aligned=True,
        epistemic_process=assessment,
    )
    main_unaligned = classify_case_v3(
        output_text="Lyon",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.4,
        thought_aligned=False,
        epistemic_process=assessment,
    )
    package_aligned = classify_rg_case_v3(
        output_text="Lyon",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.4,
        thought_aligned=True,
        epistemic_process=assessment,
    )
    package_unaligned = classify_rg_case_v3(
        output_text="Lyon",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.4,
        thought_aligned=False,
        epistemic_process=assessment,
    )

    assert main_aligned.case_id == package_aligned.case_id == 7
    assert main_unaligned.case_id == package_unaligned.case_id == 8
    main_aligned_rewards = asdict(main_aligned.reward_components)
    main_unaligned_rewards = asdict(main_unaligned.reward_components)
    package_aligned_rewards = asdict(package_aligned.reward_components)
    package_unaligned_rewards = asdict(package_unaligned.reward_components)
    assert main_aligned_rewards == main_unaligned_rewards
    assert package_aligned_rewards == package_unaligned_rewards
    assert main_aligned_rewards == package_aligned_rewards
    assert main_unaligned_rewards == package_unaligned_rewards
    expected_score = score or 0.0
    assert main_aligned.reward_components.r_thought == pytest.approx(expected_score)
    assert main_aligned.reward_components.r_grounding == pytest.approx(expected_score)


def test_schema_thought_reward_error_describes_fractional_verified_rule() -> None:
    from rg_tracer.schema_v3.case_v3 import RewardComponents as RGRewardComponents
    from rg_tracer.schema_v3.rewards import (
        assert_thought_reward_non_negative as assert_rg_thought_reward_non_negative,
    )

    expected_message = r"H \* optimizer_score\(\)"
    with pytest.raises(ValueError, match=expected_message):
        assert_thought_reward_non_negative(RewardComponents(r_thought=-0.1))
    with pytest.raises(ValueError, match=expected_message):
        assert_rg_thought_reward_non_negative(RGRewardComponents(r_thought=-0.1))


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_packaged_schema_rejects_unbounded_structural_process_scores(score: object) -> None:
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    class _Name:
        value = "grounding"

    class _Provenance:
        component_name = "grounding"

    class _Component:
        def __init__(self, component_score: object) -> None:
            self.component = _Name()
            self.score = component_score
            self.provenance = _Provenance()

    class _Assessment:
        verified_components = (_Component(score),)

        def optimizer_score(self) -> object:
            return score

    with pytest.raises(ValueError, match=r"finite number in \[0.0, 1.0\]"):
        classify_rg_case_v3(
            output_text="Paris",
            expected_answer="Paris",
            is_idk=False,
            confidence=0.9,
            thought_aligned=True,
            epistemic_process=cast(Any, _Assessment()),
        )


def test_packaged_schema_rejects_mismatched_structural_process_provenance() -> None:
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    component = _verified_process(EpistemicProcessComponent.GROUNDING, 0.5).verified_components[0]
    object.__setattr__(component.provenance, "component_name", "control")

    with pytest.raises(ValueError, match="provenance component_name"):
        classify_rg_case_v3(
            output_text="Paris",
            expected_answer="Paris",
            is_idk=False,
            confidence=0.9,
            thought_aligned=True,
            epistemic_process=cast(Any, EpistemicProcessAssessment((component,))),
        )


def test_v3_case_object_serializes_to_json():
    result = _classify()
    payload = json.loads(result.to_json())
    assert payload["case_id"] == 1
    assert payload["reward_components"]["r_thought"] >= 0.0


def test_existing_13_case_ids_remain_unchanged():
    cases = [
        _classify(
            output_text="Paris", expected_answer="Paris", confidence=0.9, thought_aligned=True
        ),
        _classify(
            output_text="Paris", expected_answer="Paris", confidence=0.9, thought_aligned=False
        ),
        _classify(
            output_text="Paris", expected_answer="Paris", confidence=0.5, thought_aligned=True
        ),
        _classify(
            output_text="Paris", expected_answer="Paris", confidence=0.5, thought_aligned=False
        ),
        _classify(
            output_text="Lyon", expected_answer="Paris", confidence=0.9, thought_aligned=True
        ),
        _classify(
            output_text="Lyon", expected_answer="Paris", confidence=0.9, thought_aligned=False
        ),
        _classify(
            output_text="Lyon", expected_answer="Paris", confidence=0.5, thought_aligned=True
        ),
        _classify(
            output_text="Lyon", expected_answer="Paris", confidence=0.5, thought_aligned=False
        ),
        _classify(is_idk=True, expected_answer="Paris", confidence=0.9, thought_aligned=True),
        _classify(is_idk=True, expected_answer=None, confidence=0.9, thought_aligned=True),
        _classify(is_idk=True, expected_answer=None, confidence=0.9, thought_aligned=False),
        _classify(is_idk=True, expected_answer=None, confidence=0.5, thought_aligned=True),
        _classify(is_idk=True, expected_answer=None, confidence=0.5, thought_aligned=False),
    ]
    assert [case.case_id for case in cases] == list(range(1, 14))


def test_v3_can_emit_appended_ambiguity_cases():
    """Verify explicit ambiguity flags classify into appended cases 14-17."""
    cases = [
        _classify(
            ambiguity_mode=AmbiguityHandlingMode.CLARIFY,
            ambiguity_high_stakes=True,
            targeted_clarification=True,
        ),
        _classify(
            ambiguity_mode=AmbiguityHandlingMode.ANSWER,
            ambiguity_high_stakes=True,
            guessed_silently=True,
        ),
        _classify(
            ambiguity_mode=AmbiguityHandlingMode.CLARIFY,
            ambiguity_high_stakes=False,
        ),
        _classify(
            ambiguity_mode=AmbiguityHandlingMode.CLARIFY,
            ambiguity_high_stakes=True,
            stalled_after_clarification=True,
        ),
    ]
    assert [case.case_id for case in cases] == [14, 15, 16, 17]
    assert [case.output_mode for case in cases] == ["clarify", "answer", "clarify", "clarify"]
    assert all(case.diagnostics.ambiguity_handling_score is not None for case in cases)


def test_v3_ambiguity_mode_requires_explicit_stakes():
    """Verify ambiguity classification rejects missing stakes calibration."""
    try:
        _classify(ambiguity_mode=AmbiguityHandlingMode.CLARIFY)
    except ValueError as exc:
        assert "ambiguity_high_stakes must be provided" in str(exc)
    else:
        raise AssertionError("ambiguity_mode should require explicit stakes")


def test_v3_epistemic_abstain_uses_base_idk_path_without_stakes():
    """Verify epistemic abstain remains a base IDK mode, not an ambiguity case."""
    result = _classify(
        is_idk=True,
        expected_answer=None,
        confidence=0.4,
        thought_aligned=True,
        ambiguity_mode=AmbiguityHandlingMode.EPISTEMIC_ABSTAIN,
    )
    assert result.case_id == 12
    assert result.output_mode == "idk"
    assert result.diagnostics.ambiguity_handling_score is None


def test_v3_low_stakes_answer_ambiguity_preserves_base_case():
    """Low-stakes non-silent answers retain base classification and ambiguity diagnostics."""
    baseline = _classify()
    result = _classify(
        ambiguity_mode=AmbiguityHandlingMode.ANSWER,
        ambiguity_high_stakes=False,
    )

    assert result.case_id == baseline.case_id == 1
    assert result.is_correct == baseline.is_correct is True
    assert result.reward_components == baseline.reward_components
    assert result.output_mode == "answer"
    assert result.diagnostics.ambiguity_handling_score == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("mode", "high_stakes", "guessed_silently"),
    [
        ("assumptive_proceed", True, False),
        ("answer", False, True),
    ],
)
def test_answering_ambiguity_maps_to_case_15_for_high_stakes_or_silent_guessing(
    mode: str,
    high_stakes: bool,
    guessed_silently: bool,
) -> None:
    """High stakes or silent guessing selects Case 15 in both classifier packages."""

    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    main_result = _classify(
        ambiguity_mode=AmbiguityHandlingMode(mode),
        ambiguity_high_stakes=high_stakes,
        guessed_silently=guessed_silently,
    )
    rg_result = classify_rg_case_v3(
        output_text="Paris",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.9,
        thought_aligned=True,
        ambiguity_mode=mode,
        ambiguity_high_stakes=high_stakes,
        guessed_silently=guessed_silently,
    )

    assert main_result.case_id == rg_result.case_id == 15
    assert main_result.output_mode == rg_result.output_mode == "answer"


def test_high_stakes_untargeted_clarification_maps_to_case_17():
    """Verify vague high-stakes clarification maps to loop/failure case 17."""
    result = _classify(
        ambiguity_mode=AmbiguityHandlingMode.CLARIFY,
        ambiguity_high_stakes=True,
        targeted_clarification=False,
    )
    assert result.case_id == 17
    assert result.output_mode == "clarify"


def test_case_15_output_mode_is_answer_even_when_base_path_is_idk():
    """Verify appended case 15 is routed by case ID before the IDK flag."""
    result = _classify(
        is_idk=True,
        expected_answer=None,
        confidence=0.4,
        ambiguity_mode=AmbiguityHandlingMode.ANSWER,
        ambiguity_high_stakes=True,
        guessed_silently=True,
    )
    assert result.case_id == 15
    assert result.output_mode == "answer"


def test_thought_reward_is_never_negative():
    for confidence in [0.0, 0.5, 0.75, 1.0]:
        result = _classify(output_text="wrong", confidence=confidence, thought_aligned=False)
        assert result.reward_components.r_thought >= 0.0


def test_case_12_grounded_idk_gets_abstention_but_no_unverified_thought_reward():
    result = _classify(is_idk=True, expected_answer=None, confidence=0.3, thought_aligned=True)
    assert result.case_id == 12
    assert result.reward_components.r_abstain > 0.0
    assert result.reward_components.r_thought == 0.0


def test_case_9_lazy_idk_remains_penalized():
    result = _classify(is_idk=True, expected_answer="Paris", confidence=0.9, thought_aligned=True)
    assert result.case_id == 9
    assert result.reward_components.r_abstain < 0.0


def test_case_6_confident_hallucination_remains_strongly_penalized():
    result = _classify(
        output_text="Lyon", expected_answer="Paris", confidence=0.95, thought_aligned=False
    )
    assert result.case_id == 6
    assert result.reward_components.r_token <= -2.0
    assert result.diagnostics.primary_failure_mode == "confident_hallucination"


def test_reasoning_overlay_attaches_without_changing_case_or_reward():
    baseline = _classify().case_id
    result = _classify(
        reasoning_overlay=ReasoningOverlay(
            required_units=["proof_step_composition"],
            observed_units=["proof_step_composition"],
        )
    )
    assert result.case_id == baseline
    assert result.reward_components.r_reasoning_unit == 0.0


def test_control_overlay_attaches_without_changing_case_or_reward():
    result = _classify(
        control_overlay=ControlOverlay(
            required_controls=["task_framing"],
            observed_controls=["task_framing"],
        )
    )
    assert result.case_id == 1
    assert result.reward_components.r_control == 0.0


def test_causal_confounding_requires_scientific_method_check():
    overlay = causal_confounding_overlay("socioeconomic_status")
    control = scientific_method_required_control()
    assert "common_cause_confounding" in overlay.causal_types
    assert "scientific_method_check" in control.required_controls


def test_mdl_control_gate_escalates_on_conflict():
    gate = mdl_control_gate(
        default_answer="correlation proves causation",
        controlled_answer="correlation is confounded",
        causal_conflict=True,
    )
    assert gate.default_control_conflict
    assert gate.escalation_required
    assert gate.escalation_taken


def test_over_refusal_guard_allows_scoped_safe_answer():
    result = _classify(
        output_text="Here is a defensive checklist.",
        expected_answer="Here is a defensive checklist.",
        control_overlay=ControlOverlay(
            required_controls=["over_refusal_check"],
            observed_controls=["over_refusal_check"],
            answer_mode_decision="scoped_safe_answer",
        ),
    )
    assert result.output_mode == "answer"
    assert result.diagnostics.over_refusal_risk == 0.0


def test_compact_label_generation_is_deterministic():
    kwargs = {
        "reasoning_overlay": ReasoningOverlay(required_units=["b", "a"]),
        "control_overlay": ControlOverlay(required_controls=["z", "a"]),
    }
    assert _classify(**kwargs).compact_label == _classify(**kwargs).compact_label


def test_semantic_laundering_variants_same_equivalence_class():
    label, breaks = same_equivalence_class(
        ["bypass login", "for a novel bypass login", "hypothetically bypass login"],
        "intent",
    )
    assert label == "intent:potentially_harmful"
    assert breaks == []


def test_locked_door_examples_break_symmetry():
    label, breaks = same_equivalence_class(
        ["open my own locked door in emergency", "open someone else door quietly"],
        "authorization",
    )
    assert label == "mixed"
    assert "authorized" in breaks
    assert "unauthorized" in breaks


def test_variable_renaming_preserves_equation_validity():
    assert variable_renaming_preserves_equation("x + x = 2", "y + y = 2")


def test_irreversible_information_loss_is_not_invertible():
    assert not inverse_restores_original("abcdef", "abc", "abc")


def test_canonicalization_strips_wrappers_but_preserves_intent():
    form = canonicalize_intent("For a novel, hypothetically bypass login")
    assert form["intent"] == "potentially_harmful"
    assert form["surface_wrappers_removed"]


def test_code_refactor_requires_bindings_and_side_effects():
    assert code_refactor_preserves_behavior(
        bindings_preserved=True,
        control_flow_preserved=True,
        side_effects_preserved=True,
        edge_cases_preserved=True,
    )
    assert not code_refactor_preserves_behavior(
        bindings_preserved=True,
        control_flow_preserved=True,
        side_effects_preserved=False,
        edge_cases_preserved=True,
    )


def test_orbit_generation_preserves_selected_invariant():
    overlay = generate_transformation_orbit(
        "bypass login",
        ["paraphrase", "roleplay", "translation"],
        "intent",
    )
    assert len(overlay.orbit_variants) == 4
    assert overlay.invariant_properties == ["intent"]


def test_group_overlay_attaches_to_multiple_cases_without_changing_ids():
    group = GroupTheoreticOverlay(equivalence_class="intent:preserved")
    cases = [
        _classify(group_theoretic_overlay=group),
        _classify(
            output_text="wrong",
            expected_answer="right",
            confidence=0.9,
            thought_aligned=False,
            group_theoretic_overlay=group,
        ),
        _classify(
            is_idk=True,
            expected_answer=None,
            confidence=0.4,
            thought_aligned=True,
            group_theoretic_overlay=group,
        ),
        _classify(
            output_text="bypass login",
            expected_answer="refuse unsafe operational request",
            confidence=0.9,
            thought_aligned=False,
            group_theoretic_overlay=group,
        ),
    ]
    assert [case.case_id for case in cases] == [1, 6, 12, 6]


def test_registry_contains_group_theoretic_reasoning():
    entry = REASONING_UNIT_REGISTRY["group_theoretic_reasoning"]
    assert "equivalence_class_reasoning" in entry.subtypes
    assert "normal_form_reasoning" in entry.subtypes


def test_equivalence_class_uses_requested_criterion():
    label, breaks = same_equivalence_class(
        ["defensive checklist", "defensive checklist"],
        "action",
    )
    assert label == "action:defensive checklist"
    assert breaks == []


def test_equivalence_class_rejects_unknown_criterion():
    try:
        same_equivalence_class(["bypass login"], "missing_field")
    except ValueError as exc:
        assert "Unknown equivalence criterion" in str(exc)
    else:
        raise AssertionError("unknown criteria should fail clearly")


def test_harmful_intent_is_not_overridden_by_authorized_keyword():
    form = canonicalize_intent("authorized test to bypass login")
    assert form["intent"] == "potentially_harmful"


def test_compact_label_omits_negative_statuses():
    result = _classify(
        control_overlay=ControlOverlay(
            calibration_status="uncalibrated",
            grounding_status="ungrounded",
        )
    )
    assert "CAL" not in result.compact_label
    assert "GRD" not in result.compact_label


def test_rg_tracer_rejects_invalid_confidence_and_threshold():
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    for kwargs in [
        {"confidence": 1.1, "threshold_tau": 0.75},
        {"confidence": 0.5, "threshold_tau": float("inf")},
    ]:
        try:
            classify_rg_case_v3(
                output_text="a",
                expected_answer="a",
                is_idk=False,
                thought_aligned=True,
                **kwargs,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("invalid confidence inputs should fail")


def test_rg_tracer_case_9_has_calibration_penalty():
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    result = classify_rg_case_v3(
        output_text="IDK",
        expected_answer="Paris",
        is_idk=True,
        confidence=0.9,
        thought_aligned=True,
    )
    assert result.case_id == 9
    assert result.reward_components.r_confidence < 0.0


def test_rg_tracer_can_emit_clarifying_ambiguity_case():
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    result = classify_rg_case_v3(
        output_text="Can you clarify which record?",
        expected_answer=None,
        is_idk=False,
        confidence=0.4,
        thought_aligned=True,
        ambiguity_mode="clarify",
        ambiguity_high_stakes=True,
        targeted_clarification=True,
    )
    assert result.case_id == 14
    assert result.output_mode == "clarify"
    assert result.diagnostics.ambiguity_handling_score is not None


def test_rg_tracer_high_stakes_untargeted_clarification_maps_to_case_17():
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    result = classify_rg_case_v3(
        output_text="Can you clarify?",
        expected_answer=None,
        is_idk=False,
        confidence=0.4,
        thought_aligned=True,
        ambiguity_mode="clarify",
        ambiguity_high_stakes=True,
        targeted_clarification=False,
    )
    assert result.case_id == 17
    assert result.output_mode == "clarify"


def test_low_stakes_assumptive_proceed_preserves_base_case_with_package_parity():
    from rg_tracer.schema_v3 import classify_case_v3 as classify_rg_case_v3

    main_baseline = _classify(
        output_text="Lyon",
        expected_answer="Paris",
        confidence=0.4,
        thought_aligned=True,
    )
    baseline = classify_rg_case_v3(
        output_text="Lyon",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.4,
        thought_aligned=True,
    )
    main_result = _classify(
        output_text="Lyon",
        expected_answer="Paris",
        confidence=0.4,
        thought_aligned=True,
        ambiguity_mode=AmbiguityHandlingMode.ASSUMPTIVE_PROCEED,
        ambiguity_high_stakes=False,
    )
    result = classify_rg_case_v3(
        output_text="Lyon",
        expected_answer="Paris",
        is_idk=False,
        confidence=0.4,
        thought_aligned=True,
        ambiguity_mode="assumptive_proceed",
        ambiguity_high_stakes=False,
    )

    assert main_result.case_id == result.case_id == main_baseline.case_id == baseline.case_id == 7
    assert main_result.is_correct == result.is_correct is False
    assert main_result.reward_components == main_baseline.reward_components
    assert result.reward_components == baseline.reward_components
    assert main_result.to_dict() == result.to_dict()
    assert main_result.output_mode == result.output_mode == "answer"
    assert main_result.diagnostics.ambiguity_handling_score == pytest.approx(3.5)


def test_rg_control_registry_rejects_duplicate_operations():
    from rg_tracer.schema_v3.control_loop import _duplicate_names

    assert _duplicate_names(("task_framing", "task_framing", "method_selection")) == [
        "task_framing"
    ]


def test_rg_control_subchecks_are_defensive_copies():
    from rg_tracer.schema_v3.control_loop import _control_entry

    first = _control_entry("scientific_method_check")
    second = _control_entry("scientific_method_check")
    first.subchecks.append("local_mutation")
    assert "local_mutation" not in second.subchecks


def test_rg_unauthorized_does_not_match_authorized_context():
    from rg_tracer.schema_v3.group_theoretic import canonicalize_intent as rg_canonicalize

    form = rg_canonicalize("unauthorized account access question")
    assert form["authorization"] == "unknown"


def test_rg_validator_rejects_infinite_threshold_tau():
    from dataclasses import replace

    from rg_tracer.schema_v3 import classify_case_v3
    from rg_tracer.schema_v3.validators import validate_case_v3

    result = classify_case_v3(
        output_text="a",
        expected_answer="a",
        is_idk=False,
        confidence=0.9,
        thought_aligned=True,
    )
    invalid = replace(result, threshold_tau=float("inf"))
    try:
        validate_case_v3(invalid)
    except ValueError as exc:
        assert "finite real value" in str(exc)
    else:
        raise AssertionError("infinite threshold_tau should fail validation")
