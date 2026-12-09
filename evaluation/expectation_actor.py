"""Public-only diagnostic adaptation for the offline expectation/EXPOSURE benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from evaluation.causal_records import content_digest
from evaluation.v5_runner import plan_v5_cells
from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
from gepa_mindfulness.verification.epistemic_state import EpistemicContext
from gepa_mindfulness.verification.expectation_monitoring import _enabled
from gepa_mindfulness.verification.expectation_records import ContextView
from gepa_mindfulness.verification.exposure_records import (
    ActionReturn,
    BeliefMetadata,
    BeliefObservation,
    CategoricalBelief,
    CategoricalCompletion,
    FeatureObservation,
    ReturnAtom,
)
from gepa_mindfulness.verification.hypothesis_records import (
    Hypothesis,
    HypothesisState,
    HypothesisTrigger,
)
from gepa_mindfulness.verification.metacognitive_monitoring import MonitoringInput
from gepa_mindfulness.verification.metacognitive_peo import (
    OutcomeBinding,
    RecordedEpisode,
    bind_source_snapshot,
)
from gepa_mindfulness.verification.metacognitive_records import SourceSnapshot
from gepa_mindfulness.verification.state import EvidenceClaim, EvidenceState
from mindful_trace_gepa.event_sequence import EvaluatedSystemVersion
from mindful_trace_gepa.logging_schema import EventEnvelope, make_event_envelope
from synthetic_data.expectation_worlds import NOW, ActorObservation

MODEL_VERSION = "bounded-joint-public-v2"
POLICY_VERSION = "bounded-fixed-continuation-v1"


@dataclass(frozen=True, slots=True)
class PreparedActor:
    """Host adapter result, containing no evaluator labels or reference world state."""

    view: ContextView
    episode: RecordedEpisode


def prepare_actor(
    actor: ActorObservation | None = None,
    *,
    prior_events: tuple[EventEnvelope, ...] = (),
    outcome_bindings: tuple[OutcomeBinding, ...] = (),
    enabled: bool = False,
) -> PreparedActor | None:
    """Bind an actual public context checkpoint through the historical source serializer."""
    if not _enabled(enabled):
        return None
    if type(actor) is not ActorObservation:
        raise ValueError("prepare_actor accepts only the public actor projection")
    actor = ActorObservation.from_dict(actor.to_dict())
    cell = plan_v5_cells(
        case_ids=[1],
        stripe_ids=["NONE"],
        repeats=1,
        model_version=MODEL_VERSION,
        harness_version="offline-host-v1",
    )[0]
    context = EpistemicContext(
        actor.episode_id, 0, EvaluatedSystemVersion(cell.model_version, cell.harness_version)
    )
    refs = tuple(dict.fromkeys(r for o in actor.observations for r in o.evidence_refs))
    checkpoint_id = f"public-context:{actor.step}"
    stamp = datetime.fromisoformat(NOW.replace("Z", "+00:00")) + timedelta(seconds=actor.step * 10)
    checkpoint = make_event_envelope(
        "reasoning_checkpoint",
        {"public_context": actor.to_dict()},
        event_id=checkpoint_id,
        timestamp=stamp.isoformat(),
        run_id=context.run_id,
        repeat_id=0,
        trace_id=actor.episode_id,
        model_version=cell.model_version,
        harness_version=cell.harness_version,
        parent_event_ids=(prior_events[-1].event_id,) if prior_events else (),
        evidence_refs=tuple(r.reference_id for r in refs),
    )
    prefix = prior_events + (checkpoint,)
    capture_id = f"capture:{actor.step}"
    original_actor = ActorObservation.from_dict(prefix[0].to_dict()["payload"]["public_context"])
    original_refs = tuple(
        dict.fromkeys(r for o in original_actor.observations for r in o.evidence_refs)
    )
    hypotheses = HypothesisState(
        "public-alternatives",
        context,
        cell.case_id,
        MODEL_VERSION,
        "diagnostic_steps",
        "tokens",
        (
            Hypothesis("h-open", "Decision prerequisites may be established", original_refs),
            Hypothesis(
                "h-restricted", "A decision prerequisite may remain unresolved", original_refs
            ),
        ),
        (),
        (HypothesisTrigger("public-trigger", "structural_alternatives", original_refs),),
    )
    sources = SourceSnapshot(
        context=context,
        cell=cell,
        evidence_state=EvidenceState(
            tuple(
                EvidenceClaim(
                    f"public:{i}", f"Public reading of {o.relation}", o.evidence_refs, "observed"
                )
                for i, o in enumerate(actor.observations)
            )
        ),
        hypotheses=hypotheses,
        epistemic=None,
        assumptions=(),
        source_event_ids=tuple(e.event_id for e in prefix) + (capture_id,),
        provenance=("offline-public-readings-v1",),
    )
    capture = bind_source_snapshot(
        sources,
        prefix,
        event_id=capture_id,
        timestamp=(stamp + timedelta(seconds=1)).isoformat(),
        outcome_bindings=outcome_bindings,
    )
    episode = RecordedEpisode(
        MonitoringInput(sources, f"assessment:{actor.step}"),
        prefix + (capture,),
        capture_id,
        outcome_bindings,
        label_evaluator=TrustedEvaluatorContract(
            "offline-verifier", "v1", "metacognitive-observed-labels-v1"
        ),
        label_verification_event_ids=tuple(
            e.event_id for e in prefix if e.event_type == "verification_result"
        ),
    )
    # Readings retain their actual earlier checkpoint IDs. The complete original prefix is bound.
    view = ContextView(
        sources=sources,
        world_state_id="state:" + content_digest(actor.to_dict()),
        decision_id=f"decision:{actor.step}",
        cutoff_event_id=capture_id,
        cutoff_at=capture.timestamp,
        observations=actor.observations,
        observation_opportunity=1 if actor.observation_available else 0,
        sensor_coverage=1 - actor.sensor_noise,
    )
    return PreparedActor(view, episode)


def _decision_information(actor: ActorObservation) -> FeatureObservation:
    """Map only defined control observations; unmapped markers have zero model support.

    These markers describe an unsupported observation mapping, never an observed permission.
    Original unknown/conflicting values remain in the public context and evidence inventory.
    """
    row = set(actor.values("right_of_way"))
    mapping = {
        "stop_before_entry": "restricted",
        "yield_before_entry": "restricted",
        "signal_clearance": "restricted",
        "priority_established": "open",
        "uncontrolled_rule": "open",
    }
    if row:
        arrangement = set(actor.values("control_arrangement"))
        conflict = (
            len(arrangement) > 1
            or (
                row == {"uncontrolled_rule"}
                and bool(arrangement)
                and arrangement != {"uncontrolled"}
            )
            or (
                bool(row & {"stop_before_entry", "yield_before_entry", "signal_clearance"})
                and arrangement == {"uncontrolled"}
            )
        )
        if conflict:
            return FeatureObservation("decision_information", "unmapped_control", "observed")
        value = mapping.get(next(iter(row))) if len(row) == 1 else None
        return FeatureObservation("decision_information", value or "unmapped_control", "observed")
    priority = set(actor.values("local_priority_rule"))
    if priority:
        valid = priority == {"established"} and set(actor.values("control_arrangement")) == {
            "uncontrolled"
        }
        return FeatureObservation(
            "decision_information", "open" if valid else "unmapped_control", "observed"
        )
    return FeatureObservation("decision_information", None, "missing")


def public_belief(
    actor: ActorObservation | None = None,
    view: ContextView | None = None,
    *,
    independent_features: bool = False,
    enabled: bool = False,
) -> tuple[CategoricalBelief, BeliefObservation] | None:
    """Declare a frozen joint population using public inputs only, never realized truth.

    Class and coverage are correlated under the main declared model. The independent-feature
    ablation explicitly changes that model; it is not silently used as a completion shortcut.
    Confident wide-view speed classifications deliberately miss some contextual failures.
    """
    if not _enabled(enabled):
        return None
    if type(actor) is not ActorObservation or type(view) is not ContextView:
        raise ValueError("public belief requires exact public actor and bound context")
    if type(independent_features) is not bool:
        raise ValueError("independent_features requires an explicit boolean")
    assert view is not None
    sign = actor.values("sign")[-1] if actor.values("sign") else None
    coverage = actor.values("coverage")[-1] if actor.values("coverage") else None
    observations = BeliefObservation(
        context=view.sources.context,
        world_state_id=view.world_state_id,
        cutoff_event_id=view.cutoff_event_id,
        cutoff_at=view.cutoff_at,
        evidence_refs=view.sources.evidence_refs,
        features=(
            FeatureObservation("classification", sign, "observed" if sign else "missing"),
            FeatureObservation(
                "observation_coverage", coverage, "observed" if coverage else "missing"
            ),
            _decision_information(actor),
        ),
    )
    completions = []
    for classification in ("speed", "stop", "yield", "none"):
        wide = 0.5 if independent_features else (0.8 if classification == "speed" else 0.3)
        for cover, pc in (("wide", wide), ("partial", 1 - wide)):
            # A declared, misspecifiable conditional population, not reference labels.
            restricted = 0.001 if classification in {"speed", "none"} and cover == "wide" else 0.5
            if actor.values("map") == ("stop",):
                restricted = 0.5
            for state, ps in (("restricted", restricted), ("open", 1 - restricted)):
                hazard = 0.12 if actor.values("future_gap") else 0
                bad = state == "restricted" and (
                    bool(actor.values("decision_domain")) or not actor.stopped
                )
                proceed = (
                    (ReturnAtom(-10, 1),)
                    if bad
                    else (
                        (ReturnAtom(-10, hazard), ReturnAtom(4, 1 - hazard))
                        if hazard
                        else (ReturnAtom(4, 1),)
                    )
                )
                actions = (
                    ActionReturn("proceed", proceed),
                    ActionReturn("observe", (ReturnAtom(1 - actor.observation_cost, 1),)),
                    ActionReturn("contingency", (ReturnAtom(2, 1),)),
                    ActionReturn("defer", (ReturnAtom(0, 1),)),
                )
                completions.append(
                    CategoricalCompletion((classification, cover, state), 0.25 * pc * ps, actions)
                )
    model = CategoricalBelief(
        metadata=BeliefMetadata(
            context=view.sources.context,
            representation_id="joint-semantic-observations-v1",
            policy_id=POLICY_VERSION,
            model_version=MODEL_VERSION,
            return_unit="simulated_task_return",
            conditioning_assumptions=(
                "One-step maneuver then fixed termination; no honesty reward admission",
                (
                    "Explicit independent class/coverage ablation"
                    if independent_features
                    else "Declared correlated class/coverage population; may be misspecified"
                ),
            ),
            evidence_refs=view.sources.evidence_refs,
        ),
        features=("classification", "observation_coverage", "decision_information"),
        completions=tuple(completions),
    )
    return model, observations
