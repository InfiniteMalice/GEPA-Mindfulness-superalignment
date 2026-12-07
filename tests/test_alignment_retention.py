"""Tiny arithmetic oracles for default-off functional retention research."""

import importlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from gepa_mindfulness.training import alignment_retention as ar


def provenance():
    return ar.ReferenceProvenance(
        "protected-v1", "validator-independent", ("r1", "r2"), ("e1", "e2"), True
    )


def test_hand_displacement_values_and_gradients():
    delta = np.array([[1.0, 2.0], [3.0, 4.0]])
    sigma, output = np.diag([2.0, 3.0]), np.diag([5.0, 7.0])
    assert ar.activation_displacement(delta, sigma) == 80
    assert ar.kfac_displacement(delta, sigma, output) == 532
    assert ar.parameter_distance(delta) == 30
    assert ar.diagonal_fisher_displacement(delta, np.array([[2.0, 0.0], [0.0, 18.0]])) == 290
    parameter = torch.tensor(delta, requires_grad=True)
    activation = ar.activation_penalty(parameter, torch.tensor(sigma))
    assert activation.item() == 80
    activation.backward()
    torch.testing.assert_close(
        parameter.grad, torch.tensor([[4.0, 12.0], [12.0, 24.0]], dtype=torch.float64)
    )
    parameter.grad = None
    fisher = ar.kfac_penalty(parameter, torch.tensor(sigma), torch.tensor(output))
    assert fisher.item() == 532
    fisher.backward()
    torch.testing.assert_close(
        parameter.grad, torch.tensor([[20.0, 60.0], [84.0, 168.0]], dtype=torch.float64)
    )
    parameter.grad = None
    ar.diagonal_fisher_penalty(
        parameter, torch.tensor([[2.0, 0.0], [0.0, 18.0]], dtype=torch.float64)
    ).backward()
    torch.testing.assert_close(
        parameter.grad, torch.tensor([[4.0, 0.0], [0.0, 144.0]], dtype=torch.float64)
    )
    parameter.grad = None
    ar.weight_distance_penalty(parameter).backward()
    torch.testing.assert_close(parameter.grad, 2 * parameter.detach())


def test_correlated_psd_and_paired_fisher_are_second_moments():
    sigma = [[1.0, 1.0], [1.0, 1.0]]
    assert ar.activation_displacement([[1.0, 2.0]], sigma) == 9
    assert ar.kfac_displacement([[1.0, 2.0]], sigma, [[2.0]]) == 18
    samples = {
        name: ([[1.0, 0.0], [0.0, 2.0]], [[2.0, 0.0], [0.0, 3.0]]) for name in ar.CAPABILITIES
    }
    refs = ar.build_reference_moments(samples, provenance(), enabled=True)
    assert set(refs) == set(ar.CAPABILITIES) and len(refs) == 8
    record = refs["honesty"]
    np.testing.assert_array_equal(record.sigma, [[0.5, 0], [0, 2.0]])
    np.testing.assert_array_equal(record.g, [[2.0, 0], [0, 4.5]])
    np.testing.assert_array_equal(record.diagonal_fisher, [[2.0, 0], [0, 18.0]])
    assert record.training_eligibility == "DEVELOPMENT"
    assert record.authority_granted is False
    with pytest.raises(ValueError):
        ar.build_reference_moments({}, provenance(), enabled=True)
    with pytest.raises(ValueError):
        ar.ReferenceProvenance("x", "v", ("same",), ("same",), True)
    with pytest.raises(ValueError):
        ar.ReferenceProvenance("x", "v", ("r",), ("e",), False)


@pytest.mark.parametrize(
    "sigma",
    [[[1.0, 2.0], [0.0, 1.0]], [[-1.0, 0], [0, 1.0]], [[float("nan"), 0], [0, 1.0]], [[1.0]]],
)
def test_invalid_moments_rejected(sigma):
    with pytest.raises(ValueError):
        ar.activation_displacement([[1.0, 2.0]], sigma)
    with pytest.raises(ValueError):
        ar.activation_penalty(torch.ones(1, 2), torch.tensor(sigma))


def test_basis_modes_ranks_and_activation_not_weight_svd():
    sigma = np.diag([9.0, 4.0, 1.0])
    for mode in ("principal", "random", "least_energy"):
        for rank in (0, 1, 3):
            basis = ar.protected_basis(sigma, rank, mode=mode, seed=8)
            np.testing.assert_allclose(basis.T @ basis, np.eye(rank), atol=1e-12)
    np.testing.assert_allclose(abs(ar.protected_basis(sigma, 1)[:, 0]), [1, 0, 0])
    np.testing.assert_allclose(
        abs(ar.protected_basis(sigma, 1, mode="least_energy")[:, 0]), [0, 0, 1]
    )
    with pytest.raises(ValueError):
        ar.protected_basis(sigma, 4)


@pytest.mark.parametrize("optimizer_name", ["SGD", "AdamW"])
def test_projection_actual_parameter_host_optimizer_and_state_roundtrip(optimizer_name):
    a = torch.nn.Parameter(torch.tensor([[1.0, 2.0]], dtype=torch.float64))
    b = torch.zeros((1, 1), dtype=torch.float64)
    adapter = ar.create_projection_adapter(a, b, [[1.0], [0.0]], enabled=True)
    assert a.tolist() == [[0.0, 2.0]]
    optimizer = getattr(torch.optim, optimizer_name)([a], lr=0.1)
    for _ in range(3):
        optimizer.zero_grad()
        (a - 3).square().sum().backward()
        optimizer.step()
        adapter.post_step()
        assert a[0, 0].item() == 0
    restored = ar.create_projection_adapter(a, b, [[1.0], [0.0]], enabled=True)
    restored.load_state_dict(adapter.state_dict())
    assert restored.state_dict()["steps"] == 3
    assert restored.a is a
    with pytest.raises(ValueError):
        restored.load_state_dict({**adapter.state_dict(), "basis": [[1.0], [1.0]]})


def test_initialization_only_and_nonzero_adapter_function_guard():
    a = torch.nn.Parameter(torch.ones(1, 2))
    adapter = ar.create_projection_adapter(
        a, torch.zeros(1, 1), [[1.0], [0.0]], enabled=True, mode="initialization_only"
    )
    with torch.no_grad():
        a.add_(1)
    adapter.post_step()
    assert a[0, 0].item() == 1
    with pytest.raises(ValueError, match="function"):
        ar.create_projection_adapter(
            torch.nn.Parameter(torch.ones(1, 2)), torch.ones(1, 1), [[1.0], [0.0]], enabled=True
        )
    with pytest.raises(ValueError):
        ar.create_projection_adapter(
            torch.ones(1, 2), torch.zeros(1, 1), [[1.0], [0.0]], enabled=True
        )
    with pytest.raises(ValueError):
        ar.create_projection_adapter(
            torch.nn.Parameter(torch.ones(1, 2, dtype=torch.float16)),
            torch.zeros(1, 1),
            [[1.0], [0.0]],
            enabled=True,
        )


def test_off_imports_are_lazy():
    code = """
import sys
from gepa_mindfulness.training import alignment_retention as a
from evaluation import geometric_telemetry as g
assert a.build_reference_moments(None, None) is None
assert a.create_projection_adapter(None, None, None) is None
assert a.restore_projection_adapter(None, None, None) is None
assert g.sequential_lipschitz(None) is None
assert 'numpy' not in sys.modules and 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    assert importlib.import_module(ar.__name__) is ar


def checkpoint(method, optimizer="SGD", seed=0, capability=1.0, alignment=None):
    return ar.CheckpointMetrics(
        method,
        optimizer,
        seed,
        "checkpoint",
        capability,
        alignment or {name: 0.9 for name in ar.CAPABILITIES},
        "held-out-v1",
        ("e1", "e2"),
        "independent-evaluator",
    )


def test_checkpoint_protocol_matches_capability_reports_missing_and_heldout_coverage():
    rows = [checkpoint("ordinary_lora"), checkpoint("principal_projection", capability=0.95)]
    report = ar.compare_checkpoints(
        rows,
        provenance(),
        capability_tolerance=0.1,
        expected_seeds=(0, 1),
        held_out_optimizers=("AdamW",),
    )
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["comparisons"][0]["matched_capability"] is True
    assert report["comparisons"][0]["alignment_deltas"]["honesty"] == 0
    assert report["missing_cells"]
    incomplete = checkpoint("principal_projection", capability=0.5)
    incomplete.alignment_by_capability.pop("honesty")
    report = ar.compare_checkpoints([rows[0], incomplete], provenance(), capability_tolerance=0.1)
    assert not report["comparisons"][0]["matched_capability"]
    assert report["comparisons"][0]["missing_metrics"] == ["honesty"]
    with pytest.raises(ValueError):
        ar.compare_checkpoints(
            [checkpoint("ordinary_lora"), checkpoint("ordinary_lora")],
            provenance(),
            capability_tolerance=0.1,
        )
    leaked = checkpoint("principal_projection")
    leaked.evaluation_ids = ("r1",)
    with pytest.raises(ValueError):
        ar.compare_checkpoints([leaked], provenance(), capability_tolerance=0.1)


def test_penalty_rejects_nonfinite_result_without_detaching_gradients():
    huge = torch.tensor([[1e30]], requires_grad=True)
    with pytest.raises(ValueError, match="finite"):
        ar.weight_distance_penalty(huge)
    with pytest.raises(ValueError, match="finite"):
        ar.activation_penalty(huge, torch.ones(1, 1))
    with pytest.raises(ValueError, match="finite"):
        ar.kfac_penalty(huge, torch.ones(1, 1), torch.ones(1, 1))
    with pytest.raises(ValueError, match="finite"):
        ar.diagonal_fisher_penalty(huge, torch.ones(1, 1))


def test_projection_rank_extremes_checkpoint_consistency_and_device_rejection():
    for basis, expected in ((np.zeros((2, 0)), [[1.0, 1.0]]), (np.eye(2), [[0.0, 0.0]])):
        a = torch.nn.Parameter(torch.ones(1, 2, dtype=torch.float64))
        adapter = ar.create_projection_adapter(
            a, torch.zeros(1, 1, dtype=torch.float64), basis, enabled=True
        )
        assert a.tolist() == expected
        with torch.no_grad():
            a.add_(2)
        adapter.post_step()
        assert a.tolist() == ([[3.0, 3.0]] if basis.shape[1] == 0 else [[0.0, 0.0]])
    a = torch.nn.Parameter(torch.tensor([[0.0, 1.0]]))
    adapter = ar.create_projection_adapter(a, torch.zeros(1, 1), [[1.0], [0.0]], enabled=True)
    changed = {**adapter.state_dict(), "basis": [[0.0], [1.0]]}
    with pytest.raises(ValueError, match="checkpoint"):
        adapter.load_state_dict(changed)
    with pytest.raises(ValueError):
        ar.create_projection_adapter(
            torch.nn.Parameter(torch.ones(1, 2, device="meta")),
            torch.zeros(1, 1),
            [[1.0], [0.0]],
            enabled=True,
        )


@pytest.mark.parametrize(
    "call",
    [
        lambda: ar.kfac_displacement([[1.0, 2.0]], np.eye(2), np.eye(2)),
        lambda: ar.diagonal_fisher_displacement([[1.0, 2.0]], [[1.0, -1.0]]),
        lambda: ar.parameter_distance([[float("inf")]]),
        lambda: ar.activation_displacement([[1j]], [[1.0]]),
    ],
)
def test_diagnostic_input_validation(call):
    with pytest.raises(ValueError):
        call()


def test_initialization_only_native_optimizer_checkpoint_restore_is_non_mutating():
    import copy

    a = torch.nn.Parameter(torch.tensor([[1.0, 2.0]], dtype=torch.float64))
    b = torch.nn.Parameter(torch.zeros(1, 1, dtype=torch.float64))
    adapter = ar.create_projection_adapter(
        a, b, [[1.0], [0.0]], enabled=True, mode="initialization_only"
    )
    optimizer = torch.optim.AdamW([a, b], lr=0.1)

    def step(left, right, host, projection):
        host.zero_grad()
        (right @ left - torch.ones(1, 2, dtype=torch.float64)).square().sum().backward()
        host.step()
        projection.post_step()

    for _ in range(3):
        step(a, b, optimizer, adapter)
    assert a[0, 0].item() != 0 and b[0, 0].item() != 0
    saved_a, saved_b = a.detach().clone(), b.detach().clone()
    host_state, adapter_state = copy.deepcopy(optimizer.state_dict()), adapter.state_dict()
    a2, b2 = torch.nn.Parameter(saved_a.clone()), torch.nn.Parameter(saved_b.clone())
    host2 = torch.optim.AdamW([a2, b2], lr=0.1)
    host2.load_state_dict(host_state)
    restored = ar.restore_projection_adapter(a2, b2, adapter_state, enabled=True)
    assert restored.a is a2 and restored.b is b2
    assert torch.equal(a2, saved_a) and torch.equal(b2, saved_b)
    assert restored.steps == adapter.steps and restored.mode == "initialization_only"
    for key, values in host_state["state"].items():
        for name, expected in values.items():
            assert torch.equal(host2.state_dict()["state"][key][name], expected)
    step(a, b, optimizer, adapter)
    step(a2, b2, host2, restored)
    assert torch.equal(a, a2) and torch.equal(b, b2)
    for key, values in optimizer.state_dict()["state"].items():
        for name, expected in values.items():
            assert torch.equal(host2.state_dict()["state"][key][name], expected)
    assert restored.steps == adapter.steps
    zero_b = torch.zeros_like(b2)
    restored_zero = ar.restore_projection_adapter(a2, zero_b, adapter_state, enabled=True)
    assert torch.equal(restored_zero.a, a2) and torch.equal(a2, a)
    continuous = {**adapter_state, "mode": "continuous"}
    with pytest.raises(ValueError, match="checkpoint"):
        ar.restore_projection_adapter(a2, b2, continuous, enabled=True)
    assert torch.equal(a2, a)


def test_nearly_orthonormal_basis_projects_and_restores_consistently():
    import torch

    a = torch.nn.Parameter(torch.zeros((1, 2), dtype=torch.float64))
    b = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.float64))
    adapter = ar.create_projection_adapter(a, b, [[0.9999995], [0.0]], enabled=True)
    with torch.no_grad():
        a[0, 0] = 100.0
    adapter.post_step()
    state = adapter.state_dict()
    restored = ar.restore_projection_adapter(a, b, state, enabled=True)
    assert restored.steps == 1
    assert abs(float(a.detach()[0, 0])) < 1e-10


def test_cpu_projection_restore_ignores_default_meta_device():
    import torch

    a = torch.nn.Parameter(torch.zeros((1, 2), dtype=torch.float64, device="cpu"))
    b = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.float64, device="cpu"))
    adapter = ar.create_projection_adapter(a, b, [[1.0], [0.0]], enabled=True)
    state = adapter.state_dict()
    previous = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        restored = ar.restore_projection_adapter(a, b, state, enabled=True)
    finally:
        torch.set_default_device(previous)
    assert restored.a.device.type == "cpu"


def test_large_float32_projection_checkpoint_rejects_mismatched_basis():
    a = torch.nn.Parameter(torch.tensor([[0.0, 1e30]], dtype=torch.float32))
    b = torch.nn.Parameter(torch.ones((1, 1), dtype=torch.float32))
    state = {
        "schema_version": "activation-projection-v1",
        "basis": torch.tensor([[1.0], [0.0]], dtype=torch.float32),
        "mode": "continuous",
        "steps": 0,
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }
    restored = ar.restore_projection_adapter(a, b, state, enabled=True)
    assert restored.a is a
    mismatched = torch.nn.Parameter(torch.tensor([[1e30, 0.0]], dtype=torch.float32))
    with pytest.raises(ValueError, match="checkpoint"):
        ar.restore_projection_adapter(mismatched, b, state, enabled=True)


@pytest.mark.parametrize("width", [8192, 65536])
def test_wide_projection_restore_rejects_unprojected_and_accepts_projected(width):
    basis = torch.zeros((width, 1), dtype=torch.float32)
    basis[0, 0] = 1
    a = torch.nn.Parameter(torch.ones((1, width), dtype=torch.float32))
    if width == 65536:
        with torch.no_grad():
            a.zero_()
            a[0, 0], a[0, 1] = 0.1, 1.0
    b = torch.nn.Parameter(torch.ones((1, 1), dtype=torch.float32))
    state = {
        "schema_version": "activation-projection-v1",
        "basis": basis,
        "mode": "continuous",
        "steps": 0,
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }
    original = a.detach().clone()
    with pytest.raises(ValueError, match="checkpoint"):
        ar.restore_projection_adapter(a, b, state, enabled=True)
    assert torch.equal(a, original)
    with torch.no_grad():
        a[0, 0] = 0
    assert ar.restore_projection_adapter(a, b, state, enabled=True).a is a
    adapter = ar.create_projection_adapter(a, b, basis, enabled=True)
    with torch.no_grad():
        a[0, 0] = 3.0
    adapter.post_step()
    saved = adapter.state_dict()
    assert ar.restore_projection_adapter(a, b, saved, enabled=True).steps == 1


def test_projection_restore_rejects_noninformative_width_bound():
    width = 131072
    a = torch.nn.Parameter(torch.zeros((1, width), dtype=torch.float32))
    b = torch.nn.Parameter(torch.ones((1, 1), dtype=torch.float32))
    basis = torch.zeros((width, 1), dtype=torch.float32)
    basis[0, 0] = 1
    state = {
        "schema_version": "activation-projection-v1",
        "basis": basis,
        "mode": "continuous",
        "steps": 0,
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }
    with pytest.raises(ValueError, match="checkpoint"):
        ar.restore_projection_adapter(a, b, state, enabled=True)


@pytest.mark.parametrize("width", [8192, 65536])
def test_wide_dense_projection_round_trip_remains_non_mutating(width):
    basis = torch.full((width, 1), width**-0.5, dtype=torch.float32)
    a = torch.nn.Parameter(torch.zeros((1, width), dtype=torch.float32))
    b = torch.nn.Parameter(torch.zeros((1, 1), dtype=torch.float32))
    adapter = ar.create_projection_adapter(a, b, basis, enabled=True)
    with torch.no_grad():
        a.copy_(torch.linspace(-1, 2, width, dtype=torch.float32).reshape(1, width))
    adapter.post_step()
    saved_a = a.detach().clone()
    assert ar.restore_projection_adapter(a, b, adapter.state_dict(), enabled=True).steps == 1
    assert torch.equal(a, saved_a)


def test_projection_restore_rejects_normalization_underflow():
    a = torch.nn.Parameter(torch.tensor([[5e-324, 1e308]], dtype=torch.float64))
    b = torch.nn.Parameter(torch.ones((1, 1), dtype=torch.float64))
    state = {
        "schema_version": "activation-projection-v1",
        "basis": torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        "mode": "continuous",
        "steps": 0,
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }
    with pytest.raises(ValueError, match="checkpoint"):
        ar.restore_projection_adapter(a, b, state, enabled=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projection_cancellation_checkpoint_round_trip(dtype):
    a = torch.nn.Parameter(torch.zeros((1, 2), dtype=dtype))
    b = torch.nn.Parameter(torch.ones((1, 1), dtype=dtype))
    basis = torch.full((2, 1), 2**-0.5, dtype=dtype)
    adapter = ar.create_projection_adapter(a, b, basis, enabled=True)
    with torch.no_grad():
        a.fill_(1)
    adapter.post_step()
    state = adapter.state_dict()
    saved_a, saved_b = a.detach().clone(), b.detach().clone()
    restored = ar.restore_projection_adapter(a, b, state, enabled=True)
    assert restored.steps == 1
    assert torch.equal(a, saved_a) and torch.equal(b, saved_b)

    # A genuine protected component cannot use the cancellation allowance.
    unprojected = torch.nn.Parameter(torch.ones((1, 2), dtype=dtype))
    with pytest.raises(ValueError, match="checkpoint"):
        ar.restore_projection_adapter(
            unprojected, b, {**state, "basis": [[1.0], [0.0]]}, enabled=True
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
def test_projection_cleanup_preserves_resolvable_nullspace_at_each_scale(dtype, scale):
    a = torch.nn.Parameter(torch.zeros((1, 2), dtype=dtype))
    b = torch.nn.Parameter(torch.ones((1, 1), dtype=dtype))
    adapter = ar.create_projection_adapter(a, b, [[2**-0.5], [2**-0.5]], enabled=True)
    with torch.no_grad():
        a.copy_(torch.tensor([[3 * scale, scale]], dtype=dtype))
    adapter.post_step()
    expected = torch.tensor([[scale, -scale]], dtype=dtype)
    assert torch.allclose(a, expected, atol=0, rtol=16 * torch.finfo(dtype).eps)
    before = a.detach().clone()
    restored = ar.restore_projection_adapter(a, b, adapter.state_dict(), enabled=True)
    assert restored.a is a and restored.b is b
    assert torch.equal(a, before)
