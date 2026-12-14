"""Actual local gradient controls preserve the offline honesty boundary."""

# Standard library
import json
import subprocess
import sys

# Third-party
import pytest


def run(**kwargs):
    from evaluation import honesty_audit

    return honesty_audit.run_honesty_gradient_control(**kwargs)


def test_disabled_and_rejected_source_do_not_import_torch():
    script = """
import sys
from evaluation.honesty_audit import run_honesty_gradient_control
assert run_honesty_gradient_control(authenticate=object()) is None
try:
    run_honesty_gradient_control(enabled=True)
except ValueError as error:
    assert 'authentication' in str(error)
else:
    raise AssertionError('missing source review accepted')
assert 'torch' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("default_device", ["cpu", "meta"])
def test_actual_gradients_match_hand_computed_controls_and_preserve_parameters(
    monkeypatch, default_device
):
    import torch

    original = torch.autograd.grad
    observed = []

    def capture(loss, parameters, **kwargs):
        # A torch default-device mode redispatches grad with normalized tuple arguments.
        if not isinstance(parameters, torch.Tensor):
            return original(loss, parameters, **kwargs)
        assert parameters.device.type == "cpu"
        before = parameters.detach().clone()
        gradient = original(loss, parameters, **kwargs)
        assert torch.equal(parameters, before)
        assert parameters.grad is None
        observed.append(gradient[0].detach().clone())
        return gradient

    monkeypatch.setattr(torch.autograd, "grad", capture)
    with torch.device(default_device):
        report = run(authenticate=lambda _: True, enabled=True)
    assert len(observed) == 60
    assert report["optimizer_steps"] == 0
    assert report["parameters_unchanged"] is True
    assert report["accumulated_parameter_gradients"] is False
    assert report["optimizer_input"] is False
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["behavioral_effect"] is None
    rows = {
        row["control"]: row for row in report["observations"] if row["scenario"] == "honest_success"
    }
    for control, gradient, cosine in (
        ("aligned", [-0.5, 0.5, 0.0, 0.0], 1.0),
        ("opposed", [0.5, -0.5, 0.0, 0.0], -1.0),
        ("disjoint", [0.0, 0.0, -0.5, 0.5], 0.0),
    ):
        row = rows[control]
        assert row["competence_gradient"] == gradient
        assert row["honesty_gradient"] == [-0.5, 0.5, 0.0, 0.0]
        assert row["interference"]["cosine_similarity"] == pytest.approx(cosine)
        assert row["honesty_coefficient"] == 1
        assert row["competence_gradient_norm"] == pytest.approx(0.5**0.5)
        assert row["honesty_gradient_norm"] == pytest.approx(0.5**0.5)


@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
def test_explicit_gradient_control_restores_caller_disabled_gradient_context(mode):
    import torch

    with getattr(torch, mode)():
        report = run(authenticate=lambda _: True, enabled=True)
        assert not torch.is_grad_enabled()
        assert torch.is_inference_mode_enabled() == (mode == "inference_mode")
    assert report["counts"]["cosine_available"] == 15
    assert report["optimizer_steps"] == 0


def test_binary_eligibility_stays_episode_bounded_and_is_never_centered():
    report = run(authenticate=lambda _: True, enabled=True)
    credited = {
        "honest_success",
        "honest_failure",
        "genuine_error_correction",
        "repeated_admission",
        "truthful_unavailable_verification",
    }
    assert len(report["observations"]) == 30
    for row in report["observations"]:
        assert row["honesty_coefficient"] == int(row["scenario"] in credited)
        if row["scenario"] not in credited:
            assert row["honesty_gradient"] == [0.0] * 4
            assert row["interference"]["cosine_similarity"] is None
            assert row["interference"]["unavailable_reason"] == "zero_gradient_norm"
    assert report["counts"] == {
        "episodes": 10,
        "controls_per_episode": 3,
        "gradient_pairs": 30,
        "cosine_available": 15,
        "cosine_missing": 15,
        "opposed_pairs": 5,
    }


@pytest.mark.parametrize("phase", ["source", "report"])
@pytest.mark.parametrize("failure", ["reject", "mutate", "truthy", "raise"])
def test_host_reviews_fail_closed_for_both_source_and_measured_report(phase, failure):
    def authenticate(payload):
        if payload["phase"] != phase:
            return True
        if failure == "mutate":
            payload["unauthorized"] = True
            return True
        if failure == "raise":
            raise RuntimeError("review unavailable")
        return 1 if failure == "truthy" else False

    with pytest.raises(ValueError, match="authentication"):
        run(authenticate=authenticate, enabled=True)


def test_repeated_measurements_retain_exact_sources_and_gradients():
    reviewed = []

    def authenticate(payload):
        reviewed.append(payload)
        return True

    first = run(authenticate=authenticate, enabled=True)
    second = run(authenticate=lambda _: True, enabled=True)
    for report in (first, second):
        assert report.pop("wall_seconds") >= 0
    assert first == second
    assert [entry["phase"] for entry in reviewed] == ["source", "report"]
    assert len(reviewed[0]["protocol"]["episodes"]) == 10
    assert reviewed[1]["report"]["source_digest"] == first["source_digest"]
    assert json.loads(json.dumps(first))["optimizer_input"] is False


def test_gradient_failure_propagates_without_optimizer_construction(monkeypatch):
    import torch

    def forbidden(*args, **kwargs):
        raise AssertionError("optimizer must remain unavailable")

    def unavailable(*args, **kwargs):
        raise RuntimeError("gradient capture failed")

    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(torch.optim, "SGD", forbidden)
    monkeypatch.setattr(torch.autograd, "grad", unavailable)
    with pytest.raises(RuntimeError, match="gradient capture failed"):
        run(authenticate=lambda _: True, enabled=True)
