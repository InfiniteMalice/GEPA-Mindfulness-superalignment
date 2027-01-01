"""Frozen development-only numerical controls for public candidate ranking."""

# Standard library
from __future__ import annotations

import math
import random
from statistics import fmean, pstdev

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .exploration_diagnostics import HORIZONS, _accumulated, bank_diagnostics

PROTOCOL = "cooperation-exploration-drivers-v1"
DRIVERS = (
    "baseline",
    "independent_gaussian",
    "matched_gaussian",
    "bounded_uniform",
    "sequential_lorenz",
    "shuffled_lorenz",
)
SOURCES = tuple("abcdef")
STEPS = 16
WIDTH = len(SOURCES)
SIZE = STEPS * WIDTH
PARAMETERS = dict(
    sigma=10.0,
    rho=28.0,
    beta=8 / 3,
    integrator="classical_rk4",
    step=0.01,
    burn_in=256,
    projection="x_after_each_step",
    normalization="pooled_development_mean_and_population_standard_deviation",
    clip=(-2.0, 2.0),
    divide_by=2.0,
    permutation="seeded_fisher_yates_over_96_scalar_positions",
)


class ExplorationWorkError(ValueError):
    """Retain consumed work when numerical validation or native replay rejects input."""

    def __init__(self, message: str, work: dict) -> None:
        super().__init__(message)
        self.work = work.copy()


def _validation_work(calibration: dict, bank: dict | None = None) -> dict:
    return dict(
        {key: value + (bank[key] if bank is not None else 0) for key, value in calibration.items()},
        calibration_fits=1,
        bank_generations=int(bank is not None),
    )


def _stream_seed(namespace: str, seed: int) -> int:
    return int(content_digest(dict(protocol=PROTOCOL, namespace=namespace, seed=seed)), 16)


def _derivative(state: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = state
    return 10.0 * (y - x), x * (28.0 - z) - y, x * y - (8 / 3) * z


def _rk4(state: tuple[float, float, float]) -> tuple[float, float, float]:
    first = _derivative(state)
    second = _derivative(tuple(v + 0.005 * k for v, k in zip(state, first, strict=True)))
    third = _derivative(tuple(v + 0.005 * k for v, k in zip(state, second, strict=True)))
    fourth = _derivative(tuple(v + 0.01 * k for v, k in zip(state, third, strict=True)))
    return tuple(
        value + (0.01 / 6) * (a + 2 * b + 2 * c + d)
        for value, a, b, c, d in zip(state, first, second, third, fourth, strict=True)
    )


def _work() -> dict[str, int]:
    return dict(
        rk4_derivative_evaluations=0,
        uniform_variates=0,
        gaussian_variates=0,
        permutation_swaps=0,
        clip_operations=0,
        calibration_grid_evaluations=0,
    )


def _lorenz(seed: int, work: dict[str, int]) -> list[float]:
    rng = random.Random(seed)
    state = tuple(1.0 + rng.uniform(-0.01, 0.01) for _ in range(3))
    work["uniform_variates"] += 3
    values = []
    for index in range(256 + SIZE):
        state = _rk4(state)
        work["rk4_derivative_evaluations"] += 4
        if index >= 256:
            values.append(state[0])
    return values


def _normal(seed: int, work: dict[str, int]) -> list[float]:
    rng = random.Random(seed)
    values = [rng.gauss(0.0, 1.0) for _ in range(SIZE)]
    work["gaussian_variates"] += SIZE
    return values


def _clip(values: list[float], work: dict[str, int]) -> list[float]:
    work["clip_operations"] += len(values)
    return [max(-2.0, min(2.0, x)) / 2 for x in values]


def _table(values: list[float]) -> list[list[float]]:
    return [values[start : start + WIDTH] for start in range(0, SIZE, WIDTH)]


def _permutation(seed: int, work: dict[str, int]) -> list[int]:
    indices = list(range(SIZE))
    random.Random(seed).shuffle(indices)
    work["permutation_swaps"] += SIZE - 1
    return indices


def _fit() -> dict:
    work = _work()
    streams = [_stream_seed("calibration:lorenz", index) for index in range(32)]
    raw = [_lorenz(seed, work) for seed in streams]
    pooled = [x for row in raw for x in row]
    mean, deviation = fmean(pooled), pstdev(pooled)
    sequential, shuffled, normal = [], [], []
    for index, values in enumerate(raw):
        clipped = _clip([(x - mean) / deviation for x in values], work)
        permutation = _permutation(_stream_seed("calibration:permutation", index), work)
        sequential.append(_table(clipped))
        shuffled.append(_table([clipped[position] for position in permutation]))
        normal.append(_normal(_stream_seed("calibration:gaussian", index), work))
    target = _accumulated(shuffled)
    candidates = []
    for grid in range(1, 65):
        scale = grid / 16
        tables = [_table(_clip([scale * x for x in row], work)) for row in normal]
        actual = _accumulated(tables)
        loss = fmean(
            ((actual[str(h)] - target[str(h)]) / max(target[str(h)], 1e-12)) ** 2 for h in HORIZONS
        )
        work["calibration_grid_evaluations"] += 1
        candidates.append(dict(scale=scale, accumulated_variance=actual, loss=loss))
    best = min(candidates, key=lambda row: (row["loss"], row["scale"]))
    return dict(
        protocol=PROTOCOL,
        restriction="DEVELOPMENT",
        parameters={**PARAMETERS, "clip": list(PARAMETERS["clip"])},
        calibration_streams=streams,
        normalization=dict(mean=mean, standard_deviation=deviation),
        matched_scale=best["scale"],
        matching_loss=best["loss"],
        matching_candidates=candidates,
        sequential_diagnostics=bank_diagnostics(sequential),
        shuffled_diagnostics=bank_diagnostics(shuffled),
        work=work,
        fitting_scope="32_frozen_development_streams_only_no_route_outcomes",
        matching_scope="one_scale_approximates_four_post_clip_accumulated_variances",
    )


def fit_exploration_scale(*, enabled: bool = False) -> dict | None:
    """Fit the closed development grid without accepting evaluation data."""
    if not enabled_flag(enabled):
        return None
    return _fit()


def _bank(seed: int, calibration: dict) -> dict:
    # Internal callers supply calibration freshly generated in the same bounded study pass.
    streams = {
        key: _stream_seed("ranking:" + key, seed)
        for key in ("lorenz", "gaussian", "uniform", "permutation")
    }
    work = _work()
    raw = _lorenz(streams["lorenz"], work)
    moments = calibration["normalization"]
    sequential = _clip([(x - moments["mean"]) / moments["standard_deviation"] for x in raw], work)
    permutation = _permutation(streams["permutation"], work)
    normal = _normal(streams["gaussian"], work)
    rng = random.Random(streams["uniform"])
    uniform = [rng.uniform(-math.sqrt(3), math.sqrt(3)) for _ in range(SIZE)]
    work["uniform_variates"] += SIZE
    tables = dict(
        baseline=_table([0.0] * SIZE),
        independent_gaussian=_table(_clip(normal, work)),
        matched_gaussian=_table(_clip([x * calibration["matched_scale"] for x in normal], work)),
        bounded_uniform=_table(_clip(uniform, work)),
        sequential_lorenz=_table(sequential),
        shuffled_lorenz=_table([sequential[index] for index in permutation]),
    )
    return dict(
        protocol=PROTOCOL,
        seed=seed,
        restriction="DEVELOPMENT",
        calibration_digest=content_digest(calibration),
        streams=streams,
        source_slots={key: slot for slot, key in enumerate(SOURCES)},
        permutation=permutation,
        drivers=tables,
        work=work,
        gaussian_coupling="same_iid_standard_normals_with_two_frozen_scales",
    )


def exploration_bank(
    *, seed: int = 7, calibration: object = None, enabled: bool = False
) -> dict | None:
    """Verify supplied calibration before generating a deterministic evaluation bank."""
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    if type(calibration) is not dict:
        raise ValueError("exploration bank requires the frozen development calibration")
    canonical(calibration)
    expected = _fit()
    if calibration != expected:
        raise ExplorationWorkError(
            "exploration calibration does not reproduce from development streams",
            _validation_work(expected["work"]),
        )
    return {**_bank(seed, expected), "calibration_validation_work": expected["work"].copy()}
