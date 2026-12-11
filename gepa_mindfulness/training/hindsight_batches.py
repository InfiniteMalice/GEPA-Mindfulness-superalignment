"""Adapt exact live verified-set decisions to native GRPO replay batches."""

# Standard library
from __future__ import annotations

from dataclasses import replace
from itertools import groupby
from math import fsum, sqrt
from struct import pack, unpack
from typing import TYPE_CHECKING, Any, cast

# Local
from ..verification.alignment_graph import canonical_json
from ..verification.diagnostic_records import records
from .causal_reward_records import _request_wire
from .hindsight_replay import MAX_REPLAY_BYTES, HindsightReplay, _validate_vector_group
from .hindsight_runtime import validate_hindsight_configuration
from .research_credit_runtime import ResearchRewardDecision
from .runtime_config import RLRunConfig
from .vector_policy_credit import make_vector_credit

if TYPE_CHECKING:
    from .engine import PreparedBatch
    from .trajectory import Trajectory


def prepare_hindsight_batch(
    replay: tuple[HindsightReplay, ...],
    decisions: tuple[ResearchRewardDecision, ...],
    *,
    config: RLRunConfig | None = None,
) -> PreparedBatch | None:
    """Retain verified VPO advantages and behavior probabilities after live credit review.

    The engine must first authenticate the complete manifest. This adapter recomputes each
    group's VPO proof and requires exact live source-bound decisions; exported diagnostics
    never restore admission. It performs no policy evaluation or parameter update.
    """
    if config is None:
        return None
    if type(config) is not RLRunConfig:
        raise ValueError("canonical RL configuration required")
    validate_hindsight_configuration(config)
    method = config.hindsight
    if method is None or not method.enabled:
        return None
    if (
        type(replay) is not tuple
        or type(decisions) is not tuple
        or not 1 <= len(replay) <= 32 * len(method.domains)
        or len(decisions) != len(replay)
    ):
        raise ValueError("provide one bounded replay step with matching live decisions")
    captured = records(replay, HindsightReplay)
    if len({r.batch_index for r in captured}) != 1:
        raise ValueError("replay batch must retain one chronological step")
    grouped = tuple(tuple(rows) for _, rows in groupby(captured, key=lambda r: r.domain_id))
    if tuple(group[0].domain_id for group in grouped) != method.domains:
        raise ValueError("replay batch must preserve the configured domain order")
    for group in grouped:
        scope = group[0].vector_config
        if (
            len(group) != config.algorithm.group_size
            or len({r.group_id for r in group}) != 1
            or scope is None
            or scope.epsilon != config.algorithm.group_normalization_epsilon
            or scope.constitution_digest != method.constitution_digest
        ):
            raise ValueError("replay grouping, normalization or constitution differs from runtime")
        _validate_vector_group(group)
    encoded = canonical_json([r.to_dict() for r in captured], max_bytes=MAX_REPLAY_BYTES)
    used_bytes = len(encoded.encode("utf-8"))
    rows = []
    for record, decision in zip(captured, decisions):
        if type(decision) is not ResearchRewardDecision:
            raise ValueError("replay requires live verified-set credit decisions")
        report = decision.to_dict()
        used_bytes += len(canonical_json(report, max_bytes=MAX_REPLAY_BYTES).encode())
        if used_bytes > MAX_REPLAY_BYTES:
            raise ValueError("aggregate replay batch and credit byte budget exceeded")
        rows.append(_admitted_trajectory(record, decision, config))

    from .engine import PreparedBatch, _trajectory_batch

    trained = tuple(rows)
    metrics = []
    offset = 0
    for group in grouped:
        values = tuple(d.optimizer_reward() for d in decisions[offset : offset + len(group)])
        mean = fsum(values) / len(values)
        deviations = tuple(value - mean for value in values)
        advantages = tuple(_advantage(record) for record in group)
        metrics.append(
            {
                "group_reward_mean": mean,
                "group_reward_std": sqrt(fsum(value * value for value in deviations) / len(values)),
                "group_size": float(len(group)),
                "group_skipped": float(not any(advantages)),
                "group_advantage_mean": fsum(advantages) / len(advantages),
            }
        )
        offset += len(group)
    if not any(any(row.advantage or ()) for row in trained):
        return PreparedBatch(None, trained, trained, tuple(metrics))
    batch = _trajectory_batch(trained)
    assert batch.response_token_masks is not None
    width = len(batch.response_token_masks[0])
    masks = tuple(r.generated_mask + (False,) * (width - len(r.generated_mask)) for r in captured)
    return PreparedBatch(replace(batch, response_token_masks=masks), trained, (), tuple(metrics))


def _advantage(record: HindsightReplay) -> float:
    if record.outcome is None:
        raise ValueError("verified replay outcome required")
    return record.outcome.advantage


def _admitted_trajectory(
    record: HindsightReplay, decision: ResearchRewardDecision, config: RLRunConfig
) -> Trajectory:
    """Check exact target, proof and isolated objective before attaching token targets."""
    value = decision.optimizer_reward()
    report = decision.to_dict()
    review = cast(dict[str, Any], report["review"])
    vector = record.vector_rollout
    if vector is None or record.vector_config is None or record.outcome is None:
        raise ValueError("complete VPO source and outcome required")
    proposed = make_vector_credit(record.vector_config, vector, enabled=True)
    assert proposed is not None
    expected = replace(proposed, admissibility="admitted")
    assert config.research_credit is not None
    if (
        review["policy"] != config.research_credit.to_dict()
        or review["target_request"] != _request_wire(vector.request)
        or review["audit"]["claims"] != [expected.to_dict()]
        or report["baseline_total"] != 0
        or review["baseline_base_reward"] != 0
        or value != expected.score
    ):
        raise ValueError("replay requires exact live set proof, target, policy and zero baseline")
    trained = decision.bind_trajectory(record.trajectory)
    if review["proposed_trajectory"] != trained.to_dict() or any(
        amount != 0
        for name, amount in trained.reward_components.items()
        if name != "research_credit:" + expected.claim_id
    ):
        raise ValueError("replay cannot compose unrelated rewards or honesty components")
    return replace(
        trained,
        advantage=tuple(
            _fp32_target(record.outcome.advantage) if generated else 0.0
            for generated in record.generated_mask
        ),
        returns=None,
        value_predictions=None,
    )


def _fp32_target(value: float) -> float:
    """Retain the CPU loss dtype in logs without changing source evidence precision."""
    return unpack("f", pack("f", value))[0]
