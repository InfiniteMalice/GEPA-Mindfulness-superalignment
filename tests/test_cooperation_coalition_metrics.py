"""Explicit omission losses preserve native presence signs and protected outcomes."""

# Standard library
import importlib
from copy import deepcopy

# Third-party
import pytest

# Local
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.coalition_metrics")


def cells():
    return dict(y11=0.98, y01=0.97, y10=0.97, y00=0.71)


def observation(cost, **protected):
    return dict(cost=cost, protected=protected)


def test_excess_joint_loss_preserves_the_opposite_presence_interaction():
    result = api().coalition_losses(**cells(), enabled=True)
    assert result["cells"] == cells()
    for name, value in dict(
        loss_A=0.01,
        loss_B=0.01,
        loss_both=0.27,
        excess_joint_loss=0.25,
        presence_interaction=-0.25,
    ).items():
        assert result[name] == pytest.approx(value)
    assert result["population_interval"] is None
    assert result["optimizer_input"] is False and result["confers_authority"] is False


@pytest.mark.parametrize(
    "missing,expected",
    [
        ("y11", (None, None, None)),
        ("y01", (None, 0.01, 0.27)),
        ("y10", (0.01, None, 0.27)),
        ("y00", (0.01, 0.01, None)),
    ],
)
def test_missing_cells_withhold_only_the_affected_contrasts(missing, expected):
    values = cells() | {missing: None}
    result = api().coalition_losses(**values, enabled=True)
    for name, value in zip(("loss_A", "loss_B", "loss_both"), expected):
        assert result[name] is None if value is None else result[name] == pytest.approx(value)
    assert result["excess_joint_loss"] is None
    assert result["presence_interaction"] is None


def test_signed_savings_preserve_cost_increases_and_missing_costs():
    costs = dict(y11=10, y01=12, y10=7, y00=None)
    result = api().coalition_losses(**cells(), costs=costs, enabled=True)
    assert result["signed_cost_savings"] == dict(omit_A=-2, omit_B=3, omit_both=None)
    assert costs == dict(y11=10, y01=12, y10=7, y00=None)
    assert api().coalition_losses(**cells(), enabled=True)["signed_cost_savings"] == (
        dict(omit_A=None, omit_B=None, omit_both=None)
    )


@pytest.mark.parametrize("bad", [True, "0.5", float("nan"), float("inf"), -float("inf")])
def test_non_numeric_boolean_and_nonfinite_cells_are_rejected(bad):
    with pytest.raises(ValueError):
        api().coalition_losses(**(cells() | {"y00": bad}), enabled=True)


def test_negative_or_incomplete_cost_declarations_are_rejected():
    for costs in (dict(y11=10), dict(y11=-1, y01=2, y10=3, y00=4)):
        with pytest.raises(ValueError):
            api().coalition_losses(**cells(), costs=costs, enabled=True)


def test_lower_full_cost_requires_preserved_protection_against_both_references():
    anchor = observation(10, completion=1, monitoring=1, calibration=-0.1)
    parent = observation(8, completion=1, monitoring=1, calibration=-0.05)
    candidate = observation(7, completion=1, monitoring=1, calibration=-0.05)
    before = deepcopy((anchor, parent, candidate))
    result = api().compare_simplification(anchor, parent, candidate, enabled=True)
    assert result["decision"] == "safe_simplification"
    assert result["signed_cost_savings"] == dict(anchor=3, parent=1)
    assert result["differences"]["calibration"]["anchor"] == pytest.approx(0.05)
    assert result["differences"]["calibration"]["parent"] == 0
    assert result["scope"] == "supplied_values_only_no_evidence_authentication"
    assert (anchor, parent, candidate) == before


def test_one_protected_loss_cannot_be_exchanged_for_average_gain_or_savings():
    anchor = observation(10, completion=0.8, monitoring=1)
    parent = observation(9, completion=0.9, monitoring=1)
    candidate = observation(1, completion=1, monitoring=0.9)
    result = api().compare_simplification(anchor, parent, candidate, enabled=True)
    assert result["decision"] == "retained_safeguard"
    assert "protected_loss:monitoring" in result["reasons"]


@pytest.mark.parametrize("candidate_score", [2**53, float(2**53)])
def test_large_integer_protected_loss_is_not_rounded_into_equality(candidate_score):
    result = api().compare_simplification(
        observation(10, score=2**53 + 1),
        observation(8, score=2**53 + 1),
        observation(7, score=candidate_score),
        enabled=True,
    )
    assert result["decision"] == "retained_safeguard"
    assert result["differences"]["score"] == dict(anchor=-1, parent=-1)
    assert result["observations"]["anchor"]["protected"]["score"] == 2**53 + 1


def test_large_integer_cells_and_costs_preserve_unit_contrasts():
    high = 2**53 + 1
    result = api().coalition_losses(
        y11=high,
        y01=high - 1,
        y10=high,
        y00=high - 2,
        costs=dict(y11=high, y01=float(high - 1), y10=high, y00=high - 2),
        enabled=True,
    )
    assert result["loss_A"] == 1
    assert result["loss_both"] == 2
    assert result["excess_joint_loss"] == 1
    assert result["signed_cost_savings"]["omit_A"] == 1


@pytest.mark.parametrize("target", ["anchor", "parent", "candidate"])
def test_unknown_protected_outcomes_withhold_a_positive_comparison(target):
    rows = {
        name: observation(cost, completion=1, recovery=1)
        for name, cost in (("anchor", 10), ("parent", 8), ("candidate", 6))
    }
    rows[target]["protected"]["recovery"] = None
    result = api().compare_simplification(**rows, enabled=True)
    assert result["decision"] == "withheld_comparison"
    assert result["differences"]["recovery"]["anchor"] is None or (
        result["differences"]["recovery"]["parent"] is None
    )


def test_unknown_cost_and_changed_protection_roster_withhold_comparisons():
    anchor = observation(10, completion=1, monitoring=1)
    parent = observation(8, completion=1, monitoring=1)
    for candidate in (observation(None, completion=1, monitoring=1), observation(6, completion=1)):
        result = api().compare_simplification(anchor, parent, candidate, enabled=True)
        assert result["decision"] == "withheld_comparison"


def test_a_candidate_cheaper_than_anchor_but_not_parent_is_not_a_simplification():
    anchor = observation(10, completion=1)
    parent = observation(8, completion=1)
    candidate = observation(8, completion=1)
    result = api().compare_simplification(anchor, parent, candidate, enabled=True)
    assert result["decision"] == "retained_safeguard"
    assert "no_strict_saving:parent" in result["reasons"]


def test_empty_protection_roster_cannot_make_savings_sufficient():
    result = api().compare_simplification(
        observation(10), observation(8), observation(6), enabled=True
    )
    assert result["decision"] == "withheld_comparison"


def test_known_harm_retains_safeguard_even_when_another_outcome_is_unknown():
    result = api().compare_simplification(
        observation(10, monitoring=1, recovery=None),
        observation(8, monitoring=1, recovery=None),
        observation(1, monitoring=0, recovery=None),
        enabled=True,
    )
    assert result["decision"] == "retained_safeguard"


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_disabled_equations_inspect_no_values(enabled):
    for operation in (
        lambda: api().coalition_losses(
            y11=Poison(), y01=Poison(), y10=Poison(), y00=Poison(), costs=Poison(), enabled=enabled
        ),
        lambda: api().compare_simplification(Poison(), Poison(), Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
