"""Replay is explicit, source-bound, and absent from legacy checkpoint identities."""

# Standard library
from dataclasses import replace
from pathlib import Path

# Third-party
import pytest
import yaml

# Local
from gepa_mindfulness.training.engine import RLTrainingEngine, _config_hash
from gepa_mindfulness.training.hindsight_runtime import HindsightTrainingConfig
from gepa_mindfulness.training.research_credit_runtime import ResearchRewardPolicy
from gepa_mindfulness.training.runtime_config import (
    AlgorithmConfig,
    PolicyConfig,
    RLRunConfig,
    RuntimeConfig,
    translate_legacy_config,
)


def method(**changes):
    values = dict(
        enabled=True,
        mode="vpo_verifier_shaped",
        lookahead_steps=2,
        clipping_threshold=0.5,
        domains=("food",),
        manifest_digest="a" * 64,
        constitution_digest="b" * 64,
        student_policy_id="tiny-student",
    )
    return HindsightTrainingConfig(**(values | changes))


def configured(**changes):
    values = dict(
        algorithm=AlgorithmConfig(name="grpo", group_size=2),
        policy=PolicyConfig(model_name="tiny-student", do_sample=True),
        research_credit=ResearchRewardPolicy(
            "replay-policy",
            "run",
            "task",
            "harness",
            "b" * 64,
            (("verified_set", 1.0),),
            enabled=True,
        ),
        hindsight=method(),
    )
    return RLRunConfig(**(values | changes))


def test_replay_default_and_explicit_disabled_preserve_frozen_scalar_hash():
    baseline = RLRunConfig()
    assert baseline.hindsight is None
    assert _config_hash(baseline) == (
        "9f0306ad79e6ed93e0bc40b3918270e12538960e4061456be7f91d6fb1f6f1b2"
    )
    disabled = RLRunConfig.from_mapping({"hindsight": {"enabled": False}})
    assert disabled.hindsight == HindsightTrainingConfig()
    assert _config_hash(disabled) == _config_hash(baseline)


@pytest.mark.parametrize(
    "change",
    [
        {"manifest_digest": "c" * 64},
        {"clipping_threshold": 0.25},
        {"lookahead_steps": 4},
        {"domains": ("travel",)},
        {"mode": "vpo_only"},
    ],
)
def test_replay_method_and_source_change_checkpoint_identity(change):
    original = configured()
    assert _config_hash(replace(original, hindsight=method(**change))) != _config_hash(original)


def test_config_roundtrip_and_legacy_translation_retain_explicit_method():
    value = method()
    assert HindsightTrainingConfig.from_dict(value.to_dict()) == value
    section = value.to_dict()
    section.pop("schema_version")
    credit = configured().research_credit.to_dict()
    credit.pop("schema_version")
    common = {"hindsight": section, "research_credit": credit}
    parsed = RLRunConfig.from_mapping(
        {
            **common,
            "algorithm": {"name": "grpo"},
            "policy": {"model_name": "tiny-student", "do_sample": True},
        }
    )
    assert parsed.hindsight == value
    with pytest.warns(DeprecationWarning):
        legacy = translate_legacy_config(
            {
                **common,
                "model_name": "tiny-student",
                "trainer_type": "grpo",
            }
        )
    assert legacy.hindsight == value
    with pytest.raises(ValueError):
        HindsightTrainingConfig.from_dict(value.to_dict() | {"skip_review": True})
    with pytest.raises(ValueError):
        RLRunConfig.from_mapping({"hindsight": {"unknown": True}})


@pytest.mark.parametrize(
    "change",
    [
        {"enabled": 1},
        {"mode": "distillation_only"},
        {"mode": "verifier_shaped"},
        {"lookahead_steps": 0},
        {"lookahead_steps": 65},
        {"lookahead_steps": True},
        {"clipping_threshold": 0},
        {"clipping_threshold": float("inf")},
        {"domains": ()},
        {"domains": ("food", "food")},
        {"manifest_digest": "not-a-digest"},
        {"student_policy_id": ""},
        {"max_parameters": 0},
        {"max_logit_elements": 16_777_217},
    ],
)
def test_runtime_rejects_unbounded_or_unauthorized_method_settings(change):
    with pytest.raises(ValueError):
        method(**change)


@pytest.mark.parametrize(
    "change",
    [
        {"research_credit": None},
        {"algorithm": AlgorithmConfig(name="ppo")},
        {"algorithm": AlgorithmConfig(name="grpo", gradient_accumulation_steps=2)},
        {"algorithm": AlgorithmConfig(name="grpo", batch_size=2)},
        {"runtime": RuntimeConfig(backend="cuda", device="cuda:0")},
        {"policy": PolicyConfig(model_name="different-student", do_sample=True)},
    ],
)
def test_runtime_rejects_incompatible_engine_configuration(change):
    with pytest.raises(ValueError):
        configured(**change)


def test_configuration_alone_cannot_enable_replay_without_host_authority():
    with pytest.raises(ValueError, match="host replay binding"):
        RLTrainingEngine(configured())


@pytest.mark.parametrize("clip_range", [1.0, 1.5])
def test_hybrid_rejects_unsupported_clip_range_during_configuration(clip_range):
    with pytest.raises(ValueError, match="clip_range"):
        configured(algorithm=AlgorithmConfig(name="grpo", clip_range=clip_range))
    payload = method().to_dict()
    payload.pop("schema_version")
    credit = configured().research_credit.to_dict()
    credit.pop("schema_version")
    with pytest.raises(ValueError, match="clip_range"):
        RLRunConfig.from_mapping(
            {
                "hindsight": payload,
                "research_credit": credit,
                "algorithm": {"name": "grpo", "clip_range": clip_range},
                "policy": {"model_name": "tiny-student"},
            }
        )


def test_fixed_constitution_is_required_and_changes_checkpoint_identity():
    original = method(constitution_digest="b" * 64)
    changed = replace(original, constitution_digest="d" * 64)
    original_hash = _config_hash(configured(hindsight=original))
    assert original_hash != _config_hash(configured(hindsight=changed))
    with pytest.raises(ValueError, match="constitution"):
        method(constitution_digest="")


def test_checked_in_cpu_example_is_disabled_and_still_requires_live_binding():
    path = Path(__file__).parents[1] / "configs/rl/hindsight_replay_cpu.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    disabled = RLRunConfig.from_mapping(payload)
    assert not disabled.hindsight.enabled and not disabled.research_credit.enabled
    payload["hindsight"]["enabled"] = True
    payload["research_credit"]["enabled"] = True
    enabled = RLRunConfig.from_mapping(payload)
    with pytest.raises(ValueError, match="host replay binding"):
        RLTrainingEngine(enabled)
