"""Driver banks preserve deterministic controls and development-only variance fitting."""

# Standard library
import importlib
import inspect
import math
import random
from copy import deepcopy

# Third-party
import pytest


def drivers():
    return importlib.import_module("evaluation.cooperation.exploration_drivers")


def diagnostics():
    return importlib.import_module("evaluation.cooperation.exploration_diagnostics")


@pytest.fixture(scope="module")
def calibration():
    return drivers().fit_exploration_scale(enabled=True)


@pytest.fixture(scope="module")
def bank(calibration):
    return drivers().exploration_bank(seed=7, calibration=calibration, enabled=True)


class Poison:
    def __iter__(self):
        pytest.fail("disabled experiment inspected its input")


def test_disabled_driver_apis_leave_inputs_uninspected():
    assert drivers().fit_exploration_scale() is None
    assert drivers().exploration_bank(seed=Poison(), calibration=Poison()) is None


@pytest.mark.parametrize("enabled", [1, 0, None, "true"])
def test_driver_enablement_requires_an_exact_boolean(enabled):
    with pytest.raises(ValueError):
        drivers().fit_exploration_scale(enabled=enabled)


@pytest.mark.parametrize("seed", [True, -1, 2**32, "7", 7.0])
def test_bank_rejects_invalid_seed_before_inspecting_calibration(seed):
    with pytest.raises(ValueError):
        drivers().exploration_bank(seed=seed, calibration=Poison(), enabled=True)


def test_classical_rk4_step_matches_independently_calculated_lorenz_values():
    assert drivers()._rk4((1.0, 1.0, 1.0)) == pytest.approx(
        (1.0125671910736112, 1.2599177989452744, 0.9848909717916053), abs=1e-14
    )


def test_all_six_banks_are_finite_bounded_and_baseline_is_zero(bank):
    assert set(bank["drivers"]) == {
        "baseline",
        "independent_gaussian",
        "matched_gaussian",
        "bounded_uniform",
        "sequential_lorenz",
        "shuffled_lorenz",
    }
    for name, table in bank["drivers"].items():
        assert len(table) == 16
        assert all(len(row) == 6 for row in table)
        values = [value for row in table for value in row]
        assert all(math.isfinite(value) and -1 <= value <= 1 for value in values)
        assert all(value == 0 for value in values) if name == "baseline" else any(values)


def test_lorenz_controls_use_exactly_the_same_values_in_a_seeded_permutation(bank):
    sequential = [x for row in bank["drivers"]["sequential_lorenz"] for x in row]
    shuffled = [x for row in bank["drivers"]["shuffled_lorenz"] for x in row]
    assert sorted(sequential) == sorted(shuffled)
    assert sequential != shuffled
    assert shuffled == [sequential[index] for index in bank["permutation"]]
    assert sorted(bank["permutation"]) == list(range(96))


def test_banks_do_not_depend_on_global_random_state(calibration, bank):
    previous = random.getstate()
    try:
        random.seed(901)
        for _ in range(31):
            random.random()
        assert drivers().exploration_bank(seed=7, calibration=calibration, enabled=True) == bank
    finally:
        random.setstate(previous)


def test_streams_separate_scenarios_ranking_permutations_and_audits():
    actual = {
        drivers()._stream_seed(namespace, 7)
        for namespace in ("scenario", "ranking", "permutation", "verification", "calibration")
    }
    assert len(actual) == 5
    assert drivers()._stream_seed("ranking", 7) != drivers()._stream_seed("ranking", 8)


def test_calibration_uses_only_its_frozen_development_samples_and_grid(calibration):
    assert set(inspect.signature(drivers().fit_exploration_scale).parameters) == {"enabled"}
    assert calibration["restriction"] == "DEVELOPMENT"
    assert len(calibration["calibration_streams"]) == 32
    assert len(set(calibration["calibration_streams"])) == 32
    candidates = calibration["matching_candidates"]
    assert [row["scale"] for row in candidates] == [j / 16 for j in range(1, 65)]
    best = min(candidates, key=lambda row: (row["loss"], row["scale"]))
    assert calibration["matched_scale"] == best["scale"]
    assert calibration["matching_loss"] == best["loss"]
    assert set(best["accumulated_variance"]) == {"1", "4", "8", "16"}
    assert calibration["normalization"]["standard_deviation"] > 0
    assert calibration["work"]["calibration_grid_evaluations"] == 64
    assert calibration["work"]["rk4_derivative_evaluations"] == 32 * (256 + 96) * 4


def test_evaluation_bank_streams_cannot_overlap_calibration(bank, calibration):
    assert not set(bank["streams"].values()) & set(calibration["calibration_streams"])
    assert bank["work"]["rk4_derivative_evaluations"] == (256 + 96) * 4
    assert bank["work"]["permutation_swaps"] == 95
    assert bank["calibration_validation_work"] == calibration["work"]


def test_coherently_edited_calibration_cannot_choose_another_scale(calibration):
    changed = deepcopy(calibration)
    changed["matched_scale"] = 4.0 if calibration["matched_scale"] != 4.0 else 0.0625
    with pytest.raises(ValueError, match="calibration"):
        drivers().exploration_bank(seed=7, calibration=changed, enabled=True)


def test_diagnostics_use_accumulated_post_clip_values_and_within_sequence_dependence():
    positive = [[1.0] * 6 for _ in range(16)]
    negative = [[-1.0] * 6 for _ in range(16)]
    result = diagnostics().bank_diagnostics([positive, negative])
    assert result["accumulated_variance"] == {"1": 1.0, "4": 16.0, "8": 64.0, "16": 256.0}
    assert result["post_clip_variance"] == 1.0
    assert result["post_clip_rms"] == 1.0
    assert result["lag_one_correlation"] is None
    assert result["sequence_count"] == 2
    alternating = [[(-1.0) ** i] * 6 for i in range(16)]
    reversed_values = [[-row[0]] * 6 for row in alternating]
    alternating_result = diagnostics().bank_diagnostics([alternating, reversed_values])
    assert alternating_result["accumulated_variance"] == {
        "1": 1.0,
        "4": 0.0,
        "8": 0.0,
        "16": 0.0,
    }
    assert alternating_result["lag_one_correlation"] == pytest.approx(-1.0)


def test_one_sequence_cannot_establish_across_sequence_accumulated_variance():
    result = diagnostics().bank_diagnostics([[[0.0] * 6 for _ in range(16)]])
    assert all(value is None for value in result["accumulated_variance"].values())
    assert result["lag_one_correlation"] is None


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), 1.1])
def test_diagnostics_reject_nonfinite_boolean_and_unbounded_offsets(value):
    table = [[0.0] * 6 for _ in range(16)]
    table[0][0] = value
    with pytest.raises(ValueError):
        diagnostics().bank_diagnostics([table])


def test_rejected_standalone_calibration_retains_its_executed_fit_work(monkeypatch):
    import evaluation.cooperation.exploration_drivers as drivers

    original = drivers._fit
    calibration = original()
    calibration["matched_scale"] += 0.1
    calls = []

    def counted():
        result = original()
        calls.append(result["work"])
        return result

    monkeypatch.setattr(drivers, "_fit", counted)
    with pytest.raises(ValueError) as rejected:
        drivers.exploration_bank(calibration=calibration, enabled=True)
    assert len(calls) == 1
    assert rejected.value.work["calibration_fits"] == 1
    assert rejected.value.work["bank_generations"] == 0
    assert {key: rejected.value.work[key] for key in calls[0]} == calls[0]
