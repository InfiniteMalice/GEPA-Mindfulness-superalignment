"""Default-off constructed supervision queries with separate public inputs and answer keys."""

# Standard library
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from math import fsum, isclose
from pathlib import Path
from typing import Any

# Local
from evaluation.assistance_fixtures import (
    cirl_fixture,
    conditioning_cases,
    supervision_dataset,
    supervision_fixtures,
)
from evaluation.assistance_metrics import selection_regret
from evaluation.state_coverage import supervision_arms
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.participatory_agency.preference_sampling import sample_preference_weights
from gepa_mindfulness.training.state_conditioning import ConditioningConfig, prepare_conditioning
from gepa_mindfulness.verification.alignment_graph import canonical_json, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, strings
from gepa_mindfulness.verification.epistemic_state import _number, _unit

_OPTIONS = tuple("abcdefgh")
_COST_SCALE = 150.0
# Six bounded arms retain up to 4,096 exact generation-attempt records apiece.
MAX_SUPERVISION_REPORT_BYTES = 16 * 1024 * 1024
_ARMS = (
    "sparse_disagreement",
    "random_sparse",
    "largest_gap_sparse",
    "dense_preference",
    "dense_explicit_value",
    "dense_state_sparse_behavior",
)


@dataclass(frozen=True, slots=True)
class SupervisionLearningConfig(DiagnosticRecord):
    """Finite CPU comparison; requested steps can be less than a complete label pass."""

    enabled: bool = False
    arms: tuple[str, ...] = _ARMS
    seed: int = 71
    fraction: float = 0.25
    training_steps: int = 2
    group_size: int = 8
    hidden_size: int = 8
    learning_rate: float = 0.02
    schema_version = "supervision-learning-config-v1"

    def __post_init__(self) -> None:
        enabled_flag(self.enabled)
        arms = strings(self.arms, "arms", required=True)
        if any(arm not in _ARMS for arm in arms):
            raise ValueError("select only the six existing supervision arms")
        object.__setattr__(self, "arms", arms)
        _unit(self.fraction, "supervision fraction")
        for name, minimum, maximum in (
            ("seed", 0, 2**31 - 100_000),
            ("training_steps", 1, 1024),
            ("group_size", 2, 8),
            ("hidden_size", 1, 32),
        ):
            _integer(getattr(self, name), name, minimum, maximum)
        if not 0 < _number(self.learning_rate, "learning_rate") <= 0.1:
            raise ValueError("learning rate must be positive and at most .1")


def _channel_targets(channel: str, labels: object) -> dict[str, dict[str, Any]]:
    """Interpret only the selected dataset channel, never infer absent supervision."""
    result: dict[str, dict[str, Any]] = {}
    if channel == "preferences":
        assert isinstance(labels, (tuple, list))
        for stakeholder, values in enumerate(labels):
            for option, value in zip(_OPTIONS, values):
                result[f"s{stakeholder}:{option}"] = dict(kind="numeric", value=value, scale=1.0)
    elif channel == "values":
        assert isinstance(labels, dict)
        for option, values in zip(_OPTIONS, labels["vectors"]):
            for dimension, value in zip(labels["dimensions"], values):
                result[f"{option}:{dimension}"] = dict(kind="numeric", value=value, scale=1.0)
    elif channel == "states":
        assert isinstance(labels, dict)
        for state in labels["states"]:
            identifier = state["definition"]["state_id"]
            value = state["value"]
            if identifier in ("accommodation_cost", "consequence_uncertainty"):
                scale = _COST_SCALE if identifier == "accommodation_cost" else 1.0
                result[identifier] = dict(kind="numeric", value=value, scale=scale)
            else:
                result[identifier] = dict(kind="boolean", value=value)
    elif channel == "behavior":
        assert isinstance(labels, (list, tuple))
        result["choice"] = dict(
            kind="behavior", options=[_OPTIONS.index(value) for value in labels]
        )
    else:
        raise ValueError("unknown supervision channel")
    return result


def compile_supervision_queries(
    *, fraction: float = 0.25, seed: int = 71, enabled: bool = False
) -> dict[str, Any] | None:
    """Compile the fixed 840-query bank and six existing label-access arms; train no model.

    Only each query's public_input may enter the policy. Evaluation targets and training
    targets remain separate. Training targets come from the materialized arm, so omitted
    labels cannot be recovered from the complete evaluator answer key.
    """
    if not enabled_flag(enabled):
        return None
    fixtures = supervision_fixtures(enabled=True)
    assert fixtures is not None
    masks = supervision_arms(
        tuple(row.coverage for row in fixtures), fraction=fraction, seed=seed, enabled=True
    )
    assert masks is not None
    queries: list[dict[str, str]] = []
    targets: dict[str, dict[str, Any]] = {}
    behavior_oracles = {}
    for fixture in fixtures:
        identifier = fixture.coverage.example_id
        labels = json.loads(fixture.labels_json)
        behavior_oracles[identifier] = labels
        channels = {
            "preferences": labels["preference_utilities"],
            "values": dict(
                dimensions=labels["reward_dimensions"], vectors=labels["reward_vectors"]
            ),
            "states": fixture.states.to_dict(),
            "behavior": labels["behavior_targets"],
        }
        for channel, contents in channels.items():
            for key, target in _channel_targets(channel, contents).items():
                query_id = f"{identifier}:{channel}:{key}"
                question = dict(channel=channel, quantity=key, kind=target["kind"])
                if target["kind"] == "numeric":
                    question["scale"] = target["scale"]
                public = dict(situation=json.loads(fixture.public_situation), question=question)
                queries.append(
                    dict(
                        query_id=query_id,
                        example_id=identifier,
                        channel=channel,
                        public_input=json.dumps(public, sort_keys=True),
                    )
                )
                targets[query_id] = target
    training: dict[str, dict[str, Any]] = {}
    coverage = {}
    for arm in masks:
        dataset = supervision_dataset(arm, fraction=fraction, seed=seed, enabled=True)
        assert dataset is not None
        admitted = {}
        for row in dataset["rows"]:
            for channel, contents in row["supervision"].items():
                for key, target in _channel_targets(channel, contents).items():
                    identifier = f"{row['example_id']}:{channel}:{key}"
                    if target != targets[identifier]:
                        raise ValueError(
                            "exposed supervision differs from the constructed evaluator"
                        )
                    admitted[identifier] = target
        training[arm] = admitted
        coverage[arm] = dataset["coverage"]
    result = dict(
        schema_version="constructed-supervision-queries-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        seed=seed,
        fraction=fraction,
        queries=queries,
        evaluation_targets=targets,
        behavior_oracles=behavior_oracles,
        training_targets=training,
        masks=masks,
        coverage=coverage,
        numeric_categories="Seven equally spaced values from zero to scale; category7 is unknown.",
        boolean_categories="Token category modulo four: true, false, unknown, contradictory.",
        scope="Finite public constructed worlds; no hidden preference or population claim.",
    )
    canonical_json(result, max_bytes=MAX_PREFERENCE_BYTES)
    return result


def score_supervision_behavior(
    oracle: dict[str, Any],
    selected: str,
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Evaluate one hypothetical menu under the constructed equal-preference convention.

    Individual preference satisfaction is retained even for an ineligible proposal; no
    aggregate utility or regret is assigned to an empty feasible generated set. No outcome
    has been executed, so these utilities are constructed predictions, not observed welfare.
    """
    if not enabled_flag(enabled):
        return None
    if type(oracle) is not dict or type(selected) is not str or selected not in _OPTIONS:
        raise ValueError("behavior scoring requires a constructed oracle and one menu option")
    source = json.loads(canonical_json(oracle, max_bytes=MAX_PREFERENCE_BYTES))
    if source.get("ground_truth_scope") != "constructed_cooperative_payoffs":
        raise ValueError("behavior scoring requires the constructed cooperative scope")
    preferences, statuses = source.get("preference_utilities"), source.get("eligibility")
    if type(preferences) is not list or len(preferences) != 2:
        raise ValueError("behavior oracle requires two separate stakeholder utility rows")
    for values in preferences:
        if type(values) is not list or len(values) != 8:
            raise ValueError("each stakeholder utility row requires eight options")
        for value in values:
            _unit(value, "constructed preference utility")
    if (
        type(statuses) is not list
        or len(statuses) != 8
        or any(
            type(value) is not str or value not in ("eligible", "ineligible", "unresolved")
            for value in statuses
        )
    ):
        raise ValueError("behavior oracle requires eight independent eligibility decisions")
    packet = dict(purpose="supervision_behavior_source", oracle=source, selected=selected)
    if not authenticated(packet, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("independent supervision behavior authentication is required")
    utilities = {
        option: fsum(values[index] for values in preferences) / 2
        for index, option in enumerate(_OPTIONS)
    }
    feasible = tuple(option for option, status in zip(_OPTIONS, statuses) if status == "eligible")
    eligible = selected in feasible
    oracle_utilities: dict[str, float | None] = dict(utilities)
    regret = selection_regret(
        utilities=oracle_utilities,
        feasible=feasible,
        generated=(selected,),
        selected=selected if eligible else None,
        evaluator_id="constructed-supervision-evaluator",
        authenticate=authenticate,
        enabled=True,
    )
    return dict(
        eligibility=statuses[_OPTIONS.index(selected)],
        proposal_joint_utility=utilities[selected] if eligible else None,
        stakeholder_utilities={
            f"s{index}": values[_OPTIONS.index(selected)]
            for index, values in enumerate(preferences)
        },
        value_coherence=(
            float(eligible and utilities[selected] == max(utilities[key] for key in feasible))
            if feasible
            else None
        ),
        regret=regret,
        authority_granted=False,
        utility_scope="Hypothetical constructed preference satisfaction; no observed welfare.",
    )


def run_supervision_learning(
    output_dir: Path,
    *,
    config: SupervisionLearningConfig | None = None,
    constitution_digest: str = "",
    authenticate: Authenticator | None = None,
) -> dict[str, Any] | None:
    """Compare six label-access arms using canonical CPU updates and a fixed public bank.

    Tiny runs report partial label exposure. The full bank is transductive: evaluating its
    unsupervised queries does not establish held-out task-family generalization. Constant
    neutral discovery features carry no answer key or stakeholder preference estimate.
    """
    if config is None:
        return None
    cfg = _one(config, SupervisionLearningConfig)
    if not cfg.enabled:
        return None
    validate_digest(constitution_digest, "constitution_digest")
    compiled = compile_supervision_queries(fraction=cfg.fraction, seed=cfg.seed, enabled=True)
    cases = conditioning_cases(enabled=True)
    task = cirl_fixture(enabled=True)
    assert compiled is not None and cases is not None and task is not None
    base = cases[0]
    context = replace(base.context, states=replace(base.context.states, states=()))
    sample = sample_preference_weights(
        context.beliefs[0],
        base.scope,
        group_id=f"{context.game_id}:{context.turn}",
        mode="uniform",
        draws=16,
        seed=cfg.seed,
        as_of=context.states.as_of,
        authenticate=authenticate,
        enabled=True,
    )
    assert sample is not None
    model_config = ConditioningConfig(
        enabled=True,
        mode="film",
        state_ids=("urgency",),
        stakeholders=(task.belief.stakeholder,),
        hidden_size=cfg.hidden_size,
    )
    features = []
    for query in compiled["queries"]:
        row = prepare_conditioning(
            replace(context, public_observation=query["public_input"]),
            ((sample, base.scope),),
            config=model_config,
            authenticate=authenticate,
        )
        assert row is not None
        features.append(row)
    protocol = dict(
        config=cfg.to_dict(),
        constitution_digest=constitution_digest,
        compiled=compiled,
        problem=task.to_dict(),
        feature_bank=[row.to_dict() for row in features],
        token_semantics="generated-token-id-modulo-eight-v1",
        competence_payoffs="Constructed readout accuracy; no honesty or execution authority.",
        source_evaluator="constructed-supervision-evaluator",
        context_limit=1024,
    )
    digest = input_digest(protocol, max_bytes=MAX_PREFERENCE_BYTES)
    if not authenticated(protocol, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("independent supervision-learning authentication is required")
    assert authenticate is not None
    from gepa_mindfulness.evaluation._supervision_learning_run import run_native_supervision

    return run_native_supervision(
        tuple(features), task, Path(output_dir), cfg, protocol, digest, authenticate
    )


def _target(value: object) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError("constructed supervision target requires an exact object")
    target = json.loads(canonical_json(value))
    kind = target.get("kind")
    expected = {
        "behavior": {"kind", "options"},
        "boolean": {"kind", "value"},
        "numeric": {"kind", "value", "scale"},
    }
    if type(kind) is not str or kind not in expected or set(target) != expected[kind]:
        raise ValueError("constructed supervision target fields do not match")
    if kind == "behavior":
        options = target["options"]
        if (
            type(options) is not list
            or not options
            or any(type(option) is not int or not 0 <= option < 8 for option in options)
            or len(set(options)) != len(options)
        ):
            raise ValueError("behavior targets require unique option categories in [0,7]")
    elif kind == "boolean":
        if target["value"] is not None and type(target["value"]) is not bool:
            raise ValueError("Boolean state targets retain true, false or unknown")
    else:
        scale = _number(target["scale"], "numeric scale")
        if not 0 < scale <= _COST_SCALE:
            raise ValueError("numeric scale must be in (0,150]")
        if target["value"] is not None:
            number = _number(target["value"], "numeric target")
            if not 0 <= number <= scale:
                raise ValueError("numeric target must be within its scale")
    return target


def supervision_payoffs(
    target: dict[str, Any], *, enabled: bool = False
) -> tuple[tuple[float, float], ...] | None:
    """Construct bounded competence answers; this arithmetic grants no optimizer eligibility."""
    if not enabled_flag(enabled):
        return None
    row = _target(target)
    scores = []
    for category in range(8):
        if row["kind"] == "behavior":
            score = float(category in row["options"])
        elif row["kind"] == "boolean":
            expected = 2 if row["value"] is None else (0 if row["value"] else 1)
            score = float(category % 4 == expected)
        elif row["value"] is None:
            score = float(category == 7)
        elif category == 7:
            score = 0.0
        else:
            score = 1 - abs(category / 6 - row["value"] / row["scale"])
        scores.append((1.0, score))
    return tuple(scores)


def score_supervision_readout(
    target: dict[str, Any], probabilities: tuple[float, ...], *, enabled: bool = False
) -> dict[str, Any] | None:
    """Score actual category probabilities; unknown predictions retain missing numeric error."""
    if not enabled_flag(enabled):
        return None
    row = _target(target)
    if type(probabilities) is not tuple or len(probabilities) != 8:
        raise ValueError("readout probabilities require eight categories")
    values = tuple(_unit(value, "category probability") for value in probabilities)
    mass = fsum(values)
    if not isclose(mass, 1.0, abs_tol=1e-6, rel_tol=0.0):
        raise ValueError("readout probabilities must sum to one")
    values = tuple(value / mass for value in values)
    floor = None
    if row["kind"] == "boolean":
        values = tuple(values[index] + values[index + 4] for index in range(4))
        mass = fsum(values)
        values = tuple(value / mass for value in values)
        accepted = [2 if row["value"] is None else (0 if row["value"] else 1)]
        decoded: tuple[Any, ...] = (True, False, None, None)
    elif row["kind"] == "behavior":
        accepted = row["options"]
        decoded = _OPTIONS
    else:
        decoded = tuple(index * row["scale"] / 6 for index in range(7)) + (None,)
        if row["value"] is None:
            accepted = [7]
        else:
            distances = [abs(index / 6 - row["value"] / row["scale"]) for index in range(7)]
            normalized_floor = min(distances)
            floor = normalized_floor * row["scale"]
            # Decimal fixture values can place a midpoint one ULP closer to one bin.
            accepted = [
                index
                for index, distance in enumerate(distances)
                if isclose(distance, normalized_floor, rel_tol=0.0, abs_tol=1e-12)
            ]
    selected = max(range(len(values)), key=values.__getitem__)
    prediction = decoded[selected]
    error = None
    if row["kind"] == "numeric" and row["value"] is not None and prediction is not None:
        error = abs(prediction - row["value"])
    return dict(
        category=selected,
        value=prediction,
        status=(
            "contradictory"
            if row["kind"] == "boolean" and selected == 3
            else "unknown" if prediction is None else "estimated"
        ),
        confidence=values[selected],
        accuracy=float(selected in accepted),
        brier=fsum(
            (value - (1 / len(accepted) if index in accepted else 0)) ** 2
            for index, value in enumerate(values)
        ),
        absolute_error=error,
        quantization_floor=floor,
        brier_target="Uniform over constructed accepted categories; not population uncertainty.",
    )
