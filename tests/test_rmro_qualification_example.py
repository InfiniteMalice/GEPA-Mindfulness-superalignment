"""Constructor-only checks of the example's exact backend configuration boundary."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, NoReturn

import pytest

pytest.importorskip("torch")
import torch

from evaluation.rmro import cpu, experiments, search


class Boundary(NamedTuple):
    host: cpu.CPUHost
    reviewer: Any
    runner: Any
    output: Path
    counts: dict[str, int]


@pytest.fixture
def boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Boundary]:
    counts = {"backend_stub_calls": 0, "denied_effect_calls": 0}

    def deny(*args: Any, **kwargs: Any) -> NoReturn:
        counts["denied_effect_calls"] += 1
        raise AssertionError("constructor regression attempted a model/dataset/owner effect")

    monkeypatch.setattr(torch.nn.Module, "__init__", deny)
    monkeypatch.setattr(cpu, "run_cpu_trials", deny)
    monkeypatch.setattr(cpu._CPU, "effect", deny)
    monkeypatch.setattr(cpu._CPU, "initialize", deny)
    monkeypatch.setattr(search, "run_offline", deny)
    monkeypatch.setattr(search, "advance_search", deny)
    monkeypatch.setattr(experiments, "run_experiments", deny)
    path = Path(__file__).resolve().parents[1] / "docs/examples/rmro/current_host_qualification.py"
    spec = importlib.util.spec_from_file_location("rmro_qualification_example_test", path)
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    settings = cpu.CPUSettings()
    protocol = SimpleNamespace(model_id="tiny-local-causal-lm")
    output = tmp_path / "unused-cpu-output"

    def backend(config: Any) -> Any:
        counts["backend_stub_calls"] += 1
        return SimpleNamespace(policy_parameter_checksum=lambda: "a" * 64)

    host = cpu.CPUHost("0" * 64, (), "0" * 64, settings, deny, backend, deny)
    reviewer = object.__new__(example.CurrentCPUReview)
    reviewer.protocol, reviewer.implementations, reviewer.host = protocol, (), host
    reviewer.output, reviewer.serial = output, 0
    reviewer.initialized = {}
    # Config adapter isolation deliberately does not exercise admission or construct a run.
    runner: Any = object.__new__(cpu._CPU)
    runner.plan = SimpleNamespace(protocol=protocol, settings=settings)
    runner.output = output
    try:
        yield Boundary(reviewer.bind_factories(host), reviewer, runner, output, counts)
    finally:
        (tmp_path / "constructor-effects.json").write_text(json.dumps(counts, sort_keys=True))
        assert counts["denied_effect_calls"] == 0
        assert not output.exists()


@pytest.mark.parametrize("seed", (11, 23))
def test_initialization_config_matches_owner_before_backend(boundary: Boundary, seed: int) -> None:
    boundary.reviewer.active = f"initialize-{seed}"
    root = boundary.output / "native/invocation-0001"
    config = boundary.runner.config(root, seed, 1, 0)
    assert type(config.reward.alpha) is int and type(config.reward.beta) is int
    returned = boundary.host.backend_factory(config)
    assert returned.policy_parameter_checksum() == "a" * 64
    assert boundary.counts["backend_stub_calls"] == 1
    assert boundary.reviewer.initialized == {seed: "a" * 64}


@pytest.mark.parametrize("seed", (11, 23))
def test_initialization_config_mismatch_blocks_backend(boundary: Boundary, seed: int) -> None:
    boundary.reviewer.active = f"initialize-{seed}"
    root = boundary.output / "native/invocation-0001"
    config = boundary.runner.config(root, seed, 1, 0)
    changed = replace(config, reward=replace(config.reward, alpha=0.5))
    with pytest.raises(ValueError, match="actual backend config differs from admission"):
        boundary.host.backend_factory(changed)
    assert boundary.counts["backend_stub_calls"] == 0
    assert boundary.reviewer.initialized == {}
