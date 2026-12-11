"""Native replay batches require exact live verified-set credit and retain source masks."""

# Standard library
from dataclasses import replace
from struct import pack, unpack

# Third-party
import pytest

# Local
from gepa_mindfulness.training.causal_reward_records import request_digest
from gepa_mindfulness.training.hindsight_batches import prepare_hindsight_batch
from gepa_mindfulness.training.hindsight_manifest import HindsightTrainingManifest
from gepa_mindfulness.training.research_credit_ledger import ResearchCreditLedger, ResearchCreditUse
from gepa_mindfulness.training.research_credit_runtime import (
    ResearchRewardPolicy,
    ResearchRewardProvider,
    ResearchRewardSubmission,
)
from gepa_mindfulness.training.reward_pipeline import RewardPipeline
from gepa_mindfulness.training.runtime_config import RLRunConfig
from gepa_mindfulness.training.vector_policy_credit import make_vector_credit
from tests.test_hindsight_manifest import captures
from tests.test_hindsight_runtime_config import configured, method
from tests.test_research_credit_runtime import Baseline


def test_disabled_batch_adapter_does_not_inspect_sources_or_decisions():
    assert prepare_hindsight_batch(object(), object()) is None
    assert prepare_hindsight_batch(object(), object(), config=RLRunConfig()) is None


def setup_batch(tmp_path, *, baseline=0.0, values=(0.2, 0.8), admit=True, score=True, records=None):
    records = (
        captures(steps=1, values=values, backend_name="torch_portable")
        if records is None
        else records
    )
    source = HindsightTrainingManifest(records, ())
    scope = records[0].vector_config
    policy = ResearchRewardPolicy(
        "replay-policy",
        scope.run_id,
        scope.task_id,
        scope.harness_version,
        scope.dataset_digest,
        (("verified_set", 1.0),),
        enabled=True,
    )
    config = configured(
        research_credit=policy,
        hindsight=method(
            lookahead_steps=1, mode="vpo_only", clipping_threshold=0, manifest_digest=source.digest
        ),
    )
    config = replace(
        config, algorithm=replace(config.algorithm, group_normalization_epsilon=scope.epsilon)
    )
    claims = {
        record.trajectory.trajectory_id: replace(
            make_vector_credit(record.vector_config, record.vector_rollout, enabled=True),
            admissibility="admitted",
        )
        for record in records
    }

    def propose(target):
        claim = claims[target.trajectory.trajectory_id]
        use = ResearchCreditUse(
            "use:" + claim.claim_id,
            policy.policy_id,
            request_digest(target),
            (claim.claim_id,),
            (
                (
                    claim.claim_id,
                    (
                        ("provider", "not_counted"),
                        ("reward_integrity", "not_counted"),
                        ("causal_reward", "not_counted"),
                    ),
                ),
            ),
        )
        return ResearchRewardSubmission((claim,), use)

    provider = ResearchRewardProvider(
        RewardPipeline(Baseline(baseline)),
        policy=policy,
        ledger=ResearchCreditLedger(tmp_path / "credits.sqlite", authority_domain="host"),
        propose=propose,
        authenticate_claims=lambda _: admit,
        authorize_optimizer_use=lambda _: True,
        authorize_accounting=lambda _: True,
    )
    decisions = tuple(provider.score(r.vector_rollout.request) for r in records) if score else ()
    return records, decisions, config, provider


def test_live_replay_batch_retains_generating_probabilities_masks_and_verified_advantages(tmp_path):
    records, decisions, config, _ = setup_batch(tmp_path)
    prepared = prepare_hindsight_batch(records, decisions, config=config)
    assert prepared.batch.response_token_masks == ((True, False, True),) * 2
    for source, trained in zip(records, prepared.trajectories):
        assert trained.old_log_probs == source.trajectory.old_log_probs
        assert trained.prompt_token_ids == source.trajectory.prompt_token_ids
        assert trained.response_token_ids == source.trajectory.response_token_ids
        target = unpack("f", pack("f", source.outcome.advantage))[0]
        assert trained.advantage == (target, 0, target)
        assert trained.returns is None
    assert prepared.trajectories[0].advantage[0] < 0 < prepared.trajectories[1].advantage[0]


def test_zero_variance_replay_has_no_native_batch_to_update(tmp_path):
    records, decisions, config, _ = setup_batch(tmp_path, values=(0.5, 0.5))
    prepared = prepare_hindsight_batch(records, decisions, config=config)
    assert prepared.batch is None
    assert len(prepared.skipped) == 2
    assert all(row.advantage == (0, 0, 0) for row in prepared.trajectories)


@pytest.mark.parametrize(
    "failure",
    ["json", "withheld", "foreign", "baseline", "advantage", "epsilon", "group_size", "policy"],
)
def test_replay_rejects_forged_or_mismatched_credit_and_batch_settings(tmp_path, failure):
    records, decisions, config, _ = setup_batch(
        tmp_path, baseline=0.1 if failure == "baseline" else 0.0, admit=failure != "withheld"
    )
    if failure == "json":
        decisions = tuple(d.to_dict() for d in decisions)
    elif failure == "foreign":
        decisions = decisions[::-1]
    elif failure == "advantage":
        altered = replace(records[0], outcome=replace(records[0].outcome, advantage=42))
        records = (altered, records[1])
    elif failure in ("epsilon", "group_size"):
        fields = {"group_normalization_epsilon": 0.1} if failure == "epsilon" else {"group_size": 3}
        config = replace(config, algorithm=replace(config.algorithm, **fields))
    elif failure == "policy":
        foreign = replace(config.research_credit, policy_id="foreign")
        config = replace(config, research_credit=foreign)
    with pytest.raises(ValueError):
        prepare_hindsight_batch(records, decisions, config=config)


def test_existing_ledger_prevents_reusing_source_credit_across_replay_attempts(tmp_path):
    records, decisions, config, provider = setup_batch(tmp_path)
    assert prepare_hindsight_batch(records, decisions, config=config).batch is not None
    with pytest.raises(ValueError):
        provider.score(records[0].vector_rollout.request)
