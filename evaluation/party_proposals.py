"""Reviewed generalized menu discovery; no collective choice or runtime authority."""

# Standard library
from __future__ import annotations

from pathlib import Path
from typing import Any

# Local
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.participatory_agency.preference_sampling import (
    PreferenceScope,
    sample_preference_weights,
)
from gepa_mindfulness.training.state_conditioning import ConditioningConfig, prepare_conditioning
from gepa_mindfulness.verification.alignment_graph import canonical_json, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.state import parse_rfc3339_datetime

from .assistance_fixtures import PartyFixture, party_feedback_models
from .hindsight_reference import HindsightReferenceConfig, ProposalSpace


def prepare_party_proposals(
    fixture: PartyFixture,
    context: AssistanceContext,
    scopes: tuple[PreferenceScope, ...],
    *,
    draws: int = 16,
    seed: int = 71,
    mode: str = "posterior",
    exploration_fraction: float = 0,
    conditioning_mode: str = "film",
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Compile four to eight independently eligible menus and five public preference inputs.

    Equal sample counts define research discovery coverage, not a welfare aggregation or voting
    rule. Each stakeholder keeps a separate authenticated posterior and scope. A host must verify
    source custody and preference history. No realized preference or future event is accepted.
    The restricted codebook enforces safety structurally; it cannot measure learned compliance.
    """
    if not enabled_flag(enabled):
        return None
    _integer(draws, "draws per stakeholder", 1, 51)
    _integer(seed, "seed", 0, 2**64 - 6)
    if type(scopes) is not tuple or len(scopes) != 5:
        raise ValueError("party discovery requires five exact stakeholder scopes")
    source = _one(fixture, PartyFixture)
    ctx = _one(context, AssistanceContext)
    mandates = tuple(_one(scope, PreferenceScope) for scope in scopes)

    def original_wire() -> str:
        return canonical_json(
            {
                "fixture": fixture.to_dict(),
                "context": context.to_dict(),
                "scopes": [scope.to_dict() for scope in scopes],
            },
            max_bytes=MAX_PREFERENCE_BYTES,
        )

    before = original_wire()
    channels = party_feedback_models(source, enabled=True)
    assert channels is not None
    if (
        ctx.interrupted
        or ctx.states.states != source.states.states
        or ctx.states.scope != source.states.scope
        or parse_rfc3339_datetime(ctx.states.as_of, "context time")
        < parse_rfc3339_datetime(source.states.as_of, "fixture time")
        or not ctx.public_observation.startswith(source.public_situation)
        or len(ctx.beliefs) != len(channels)
        or any(
            (belief.stakeholder, belief.scope, belief.dimensions, belief.hypotheses)
            != (
                channel.belief.stakeholder,
                channel.belief.scope,
                channel.belief.dimensions,
                channel.belief.hypotheses,
            )
            for belief, channel in zip(ctx.beliefs, channels)
        )
    ):
        raise ValueError("party proposal context must preserve facts and stakeholder semantics")
    # Channels independently exclude inadmissible, infeasible, unresolved and unconsented menus.
    channel = channels[0]
    space = ProposalSpace("party-menu-proposals", channel.option_ids, channel.reward_vectors)
    samples = []
    for index, (belief, scope) in enumerate(zip(ctx.beliefs, mandates)):
        sample = sample_preference_weights(
            belief,
            scope,
            group_id=f"{ctx.game_id}:{ctx.turn}",
            mode=mode,
            draws=draws,
            seed=seed + index,
            as_of=ctx.states.as_of,
            exploration_fraction=exploration_fraction,
            authenticate=authenticate,
            enabled=True,
        )
        assert sample is not None
        samples.append(sample)
    config = ConditioningConfig(
        enabled=True,
        mode=conditioning_mode,
        state_ids=("care", "urgency", "accommodation_cost"),
        stakeholders=tuple(b.stakeholder for b in ctx.beliefs),
        hidden_size=8,
    )
    features = prepare_conditioning(
        ctx,
        tuple(zip(samples, mandates)),
        config=config,
        authenticate=authenticate,
    )
    assert features is not None
    result = {
        "schema_version": "party-proposal-inputs-v1",
        "training_eligibility": "DEVELOPMENT",
        "family": "generalized_mindfulness_assistance_game",
        "optimizer_input": False,
        "authority_granted": False,
        "source": {
            "fixture": source.to_dict(),
            "context": ctx.to_dict(),
            "scopes": [scope.to_dict() for scope in mandates],
        },
        "space": space.to_dict(),
        "samples": [sample.to_dict() for sample in samples],
        "weights": [list(weight) for sample in samples for weight in sample.weights],
        "discovery_allocation": "equal_sample_count_per_stakeholder",
        "features": features.to_dict(),
        "excluded_options": [
            {
                "option_id": option.option_id,
                "admissibility": option.admissibility.status,
                "feasibility": option.feasibility.status,
                "rights": option.rights.status,
                "consent": option.consent.status,
            }
            for option in source.decision.alternatives
            if option.option_id not in space.option_ids
        ],
    }
    accepted = authenticated(
        {"purpose": "party_proposal_inputs", "inputs": result},
        authenticate,
        max_bytes=MAX_PREFERENCE_BYTES,
    )
    if original_wire() != before:
        raise ValueError("party proposal source changed during authentication")
    if not accepted:
        raise ValueError("independent party proposal authentication required")
    return result


def run_party_proposals(
    fixture: PartyFixture,
    context: AssistanceContext,
    scopes: tuple[PreferenceScope, ...],
    output_dir: Path,
    *,
    config: HindsightReferenceConfig | None = None,
    conditioning_mode: str = "film",
    discovery_mode: str = "posterior",
    exploration_fraction: float = 0,
    constitution_digest: str = "",
    authenticate: Authenticator | None = None,
) -> dict[str, Any] | None:
    """Train a tiny CPU proposal teacher and two replay controls through the canonical engine.

    This learns menu-token competence in one public context, which may contain earlier legitimate
    feedback. It does not learn communication actions or select/execute a collective decision.
    Each scalarization group uses the same exact mixture of separate authorized stakeholder draws.
    Output must be a new local directory. Failures retain observed work and committed checkpoints.
    """
    if config is None:
        return None
    cfg = _one(config, HindsightReferenceConfig)
    if not cfg.enabled:
        return None
    validate_digest(constitution_digest, "constitution_digest")
    prepared = prepare_party_proposals(
        fixture,
        context,
        scopes,
        draws=cfg.scalarization_samples,
        seed=cfg.seed,
        mode=discovery_mode,
        exploration_fraction=exploration_fraction,
        conditioning_mode=conditioning_mode,
        authenticate=authenticate,
        enabled=True,
    )
    assert prepared is not None
    protocol = {
        "config": cfg.to_dict(),
        "inputs": prepared,
        "constitution_digest": constitution_digest,
        "token_semantics": "generated-token-id-modulo-reviewed-codebook-size-v1",
        "metric_mapping": {"cost": "resource_efficiency", "accommodation": "verified_task_quality"},
        "scope": "generalized constructed menu competence; no collective utility or execution",
    }
    digest = input_digest(protocol, max_bytes=MAX_PREFERENCE_BYTES)
    if not authenticated(protocol, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("independent generalized training authentication required")
    assert authenticate is not None
    from gepa_mindfulness.evaluation._party_proposals_run import run_native_party

    return run_native_party(Path(output_dir), cfg, protocol, digest, authenticate)
