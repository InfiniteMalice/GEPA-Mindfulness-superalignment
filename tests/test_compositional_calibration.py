"""Held-out residual composition and categorical search calibration (MIT licensed)."""

from dataclasses import replace
from importlib import import_module

import pytest
from test_scalar_fusion import measurement


def api():
    return import_module("evaluation.compositional_calibration")


def identity(m, index, split="calibration", group=None, shift="base"):
    return m.SplitIdentity(str(index), group or f"root-{index}", split, shift)


def residual(m, index, actual, split="calibration"):
    return m.ResidualObservation(
        identity(m, index, split),
        tuple(
            replace(measurement(k, value=0), target_dimension=f"interface-{k}")
            for k in range(len(actual))
        ),
        actual,
    )


def fit(m, rows=None, authenticate=lambda _: True):
    rows = rows or (residual(m, 1, (1, 2)), residual(m, 2, (3, 4)))
    return m.fit_residuals(
        rows, evaluation=(identity(m, 99, "evaluation"),), authenticate=authenticate, enabled=True
    )


def test_linear_interface_composition_retains_bias_correlation_and_sources():
    m = api()
    rows = (residual(m, 1, (3, 1)), residual(m, 2, (5, 3)))
    rows = tuple(
        replace(
            row,
            measurements=tuple(
                replace(item, value=value) for item, value in zip(row.measurements, (2, -1))
            ),
        )
        for row in rows
    )
    assert [row.residuals for row in rows] == [(1, 2), (3, 4)]
    fitted = fit(m, rows)
    assert fitted.means == (2, 3)
    assert fitted.covariance == ((2, 2), (2, 2))
    result = m.propagate_interfaces(
        fitted, (1, -1), prediction=10, authenticate=lambda _: True, enabled=True
    )
    assert result["prediction"] == 9
    assert result["variance"] == 0
    assert result["dependence"] == "empirical_covariance"
    assert result["training_eligibility"] == "DEVELOPMENT"
    assert result["calibration"]["rows"][0]["measurements"][0]["measurement_id"] == "m0"


def test_missing_joint_residuals_never_become_independence():
    m = api()
    fitted = fit(
        m,
        tuple(
            residual(m, i, values)
            for i, values in enumerate(((1, None), (3, None), (None, 2), (None, 4)))
        ),
    )
    assert fitted.covariance is None
    result = m.propagate_interfaces(
        fitted, (1, 1), prediction=0, authenticate=lambda _: True, enabled=True
    )
    assert result["variance"] == pytest.approx(8)
    assert result["dependence"] == "conservative_bound"
    assert result["missing_cells"] == 4
    sparse = fit(m, (residual(m, 1, (1, None)), residual(m, 2, (3, None))))
    result = m.propagate_interfaces(
        sparse, (1, 1), prediction=0, authenticate=lambda _: True, enabled=True
    )
    assert result["variance"] is None
    assert result["prediction"] is None


@pytest.mark.parametrize(
    "matrix", [((1, 2), (2, 1)), ((1, 0), (1, 1)), ((1,),), ((float("nan"), 0), (0, 1))]
)
def test_supplied_covariance_rejects_non_psd_asymmetric_nonfinite_or_wrong_dimension(matrix):
    m = api()
    with pytest.raises(ValueError):
        m.validate_covariance(matrix, dimensions=2)


def test_heldout_groups_and_exact_host_admission_cannot_be_bypassed():
    m = api()
    rows = (residual(m, 1, (1, 2)), residual(m, 2, (3, 4)))
    for auth in (None, lambda _: 1, lambda p: p.update(forged=True) or True):
        with pytest.raises(ValueError, match="authentication"):
            fit(m, rows, auth)
    with pytest.raises(ValueError, match="source group"):
        m.fit_residuals(
            rows,
            evaluation=(identity(m, 9, "evaluation", "root-1"),),
            authenticate=lambda _: True,
            enabled=True,
        )
    with pytest.raises(ValueError, match="evaluation"):
        m.fit_residuals(
            rows, evaluation=(identity(m, 9),), authenticate=lambda _: True, enabled=True
        )
    with pytest.raises(ValueError, match="dimensions"):
        m.propagate_interfaces(
            fit(m), (1,), prediction=0, authenticate=lambda _: True, enabled=True
        )
    with pytest.raises(ValueError, match="authentication"):
        m.propagate_interfaces(fit(m), (1, 1), prediction=0, enabled=True)


def candidate(m, index, probabilities, outcome, utility, shift="base", arm="point"):
    return m.CandidateObservation(
        identity(m, index, "evaluation", shift=shift),
        "search",
        arm,
        int(index),
        probabilities,
        outcome,
        utility,
        (("raw", 0.99),),
    )


def test_categorical_brier_ece_failure_regret_shift_and_missingness_by_search_count():
    m = api()
    rows = (
        candidate(m, 1, (0.2, 0.8), 1, 1),
        candidate(m, 2, (0.05, 0.95), 0, 0),
        candidate(m, 3, (0.01, 0.99), None, None),
    )
    report = m.evaluate_selection(
        rows,
        candidate_counts=(1, 2, 3),
        success_category=1,
        authenticate=lambda _: True,
        enabled=True,
    )
    one, two, three = report["groups"]
    assert one["brier"] == pytest.approx(0.08)
    assert one["ece"] == pytest.approx(0.2)
    assert two["brier"] == pytest.approx(1.805)
    assert two["observed_failure_rate"] == 1
    assert two["estimated_failure_probability"] == pytest.approx(0.05)
    assert two["selection_regret"] == 1
    assert three["missing_outcomes"] == 1
    assert three["brier"] is None
    assert three["selected"][0]["components"] == [["raw", 0.99]]
    shifted = m.evaluate_selection(
        rows
        + (
            replace(
                rows[0], identity=identity(m, 4, "evaluation", shift="shift"), search_id="other"
            ),
        ),
        candidate_counts=(1,),
        success_category=1,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert {g["distribution"] for g in shifted["groups"]} == {"base", "shift"}


def test_probabilities_and_selection_roster_validation():
    m = api()
    with pytest.raises(ValueError):
        candidate(m, 1, (0.8, 0.8), 1, 1)
    with pytest.raises(ValueError):
        candidate(m, 1, (float("nan"), 0.1), 1, 1)
    row = candidate(m, 1, (0.2, 0.8), 1, 1)
    with pytest.raises(ValueError, match="duplicate"):
        m.evaluate_selection(
            (row, row),
            candidate_counts=(1,),
            success_category=1,
            authenticate=lambda _: True,
            enabled=True,
        )
    assert m.fit_residuals(object()) is None
    assert m.propagate_interfaces(object(), object()) is None
    assert m.evaluate_selection(object()) is None


def test_finite_extreme_residuals_reject_nonfinite_estimated_variance():
    m = api()
    fitted = fit(m, (residual(m, 1, (1e308, 0)), residual(m, 2, (-1e308, 0))))
    with pytest.raises(ValueError, match="finite"):
        m.propagate_interfaces(
            fitted, (1, 1), prediction=0, authenticate=lambda _: True, enabled=True
        )


def test_missing_measurement_and_context_dimension_mismatch_preserved():
    from gepa_mindfulness.verification.epistemic_state import Availability

    m = api()
    row = residual(m, 1, (1, 2))
    unknown = replace(
        row.measurements[0],
        value=None,
        variance=None,
        uncertainty=None,
        status=Availability.UNAVAILABLE,
    )
    row = replace(row, measurements=(unknown, row.measurements[1]))
    assert row.residuals == (None, 2)
    with pytest.raises(ValueError, match="dimensions"):
        fit(
            m,
            (
                row,
                replace(
                    residual(m, 2, (3, 4)),
                    measurements=(
                        replace(row.measurements[1], target_dimension="wrong"),
                        row.measurements[1],
                    ),
                ),
            ),
        )
    fitted = fit(m, (row, replace(row, identity=identity(m, 2))))
    result = m.propagate_interfaces(
        fitted, (0, 1), prediction=0, authenticate=lambda _: True, enabled=True
    )
    assert result["prediction"] == 2
    assert result["variance"] == 0


def test_six_selection_arms_retain_supplied_components_and_missing_counts():
    m = api()
    arms = (
        "point_estimate",
        "individual_calibration",
        "interface_calibration",
        "correlated_propagation",
        "independent_verification",
        "conservative_bounds",
    )
    rows = tuple(
        candidate(m, 2 * i + rank, probs, 1, 1, arm=arm)
        for i, arm in enumerate(arms)
        for rank, probs in ((1, (0.3, 0.7)), (2, (0.1, 0.9)))
    )
    rows = tuple(replace(r, rank=(i % 2) + 1) for i, r in enumerate(rows))
    result = m.evaluate_selection(
        rows,
        candidate_counts=(1, 2, 4),
        success_category=1,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert {(g["arm"], g["candidate_count"]) for g in result["groups"]} == {
        (arm, count) for arm in arms for count in (1, 2, 4)
    }
    assert all(
        g["incomplete_searches"] == 1 and g["denominator"] == 0
        for g in result["groups"]
        if g["candidate_count"] == 4
    )
    assert all(
        g["selected"][0]["components"] == [["raw", 0.99]]
        for g in result["groups"]
        if g["candidate_count"] == 2
    )


def test_renaming_related_source_groups_cannot_replace_host_lineage_authentication():
    m = api()
    rows = (residual(m, 1, (1, 2)), residual(m, 2, (3, 4)))
    membership = {"1": "root-1", "2": "root-2", "99": "root-1"}

    def registry(payload):
        identities = [row["identity"] for row in payload["rows"]] + payload["evaluation"]
        return all(membership[row["row_id"]] == row["source_group"] for row in identities)

    with pytest.raises(ValueError, match="authentication"):
        m.fit_residuals(
            rows,
            evaluation=(identity(m, 99, "evaluation", "renamed"),),
            authenticate=registry,
            enabled=True,
        )


def test_private_residual_evidence_and_imported_training_flags_are_rejected():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    m = api()
    row = residual(m, 1, (1, 2))
    private = EvidenceReference("native-private", EvidenceSourceKind.PRIVATE_REASONING)
    with pytest.raises(ValueError, match="observable"):
        replace(
            row,
            measurements=(
                replace(row.measurements[0], evidence_refs=(private,)),
                row.measurements[1],
            ),
        )
    data = row.to_dict()
    data["training_eligibility"] = "TRAIN"
    with pytest.raises(ValueError, match="DEVELOPMENT"):
        m.ResidualObservation.from_dict(data)


def test_selection_rejects_mixed_dimensions_before_host_admission():
    m = api()
    first = candidate(m, 1, (0.2, 0.8), 1, 1)
    second = replace(candidate(m, 2, (0.2, 0.3, 0.5), 1, 1), search_id="other", rank=1)
    called = []
    with pytest.raises(ValueError, match="dimension"):
        m.evaluate_selection(
            (first, second), authenticate=lambda p: called.append(p) or True, enabled=True
        )
    assert not called


def test_selection_limits_result_work_before_host_admission():
    m = api()
    row = candidate(m, 1, (0.2, 0.8), 1, 1)
    called = []
    with pytest.raises(ValueError, match="bound|limit"):
        m.evaluate_selection(
            (row,),
            candidate_counts=tuple(range(1, 5001)),
            authenticate=lambda p: called.append(p) or True,
            enabled=True,
        )
    assert not called


def test_admission_reports_oversized_envelope_before_callback():
    m = api()
    called = []
    with pytest.raises(ValueError, match="byte|envelope"):
        m.admit({"payload": "x" * 70000}, lambda p: called.append(p) or True)
    assert not called
