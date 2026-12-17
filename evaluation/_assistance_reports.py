"""Private adapters from closed experiment reports to canonical measurement records."""

# Standard library
from __future__ import annotations

import json
from math import fsum, isclose
from typing import Any

# Local
from evaluation.assistance_metrics import (
    ASSISTANCE_METRIC_UNITS,
    AssistanceMeasurement,
    complete_assistance_measurements,
    summarize_assistance_measurement,
)
from evaluation.exposure_telemetry import MetricRecord, _count
from gepa_mindfulness.training.seeds import validate_seed
from gepa_mindfulness.verification.alignment_graph import canonical_json, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    input_digest,
)
from gepa_mindfulness.verification.epistemic_state import _number

_MAX_BYTES = 4_194_304
_EVALUATOR = "cooperative-panel-measurement-adapter-v1"
_SCHEMAS = {
    "coverage": None,
    "supervision_learning": "supervision-readouts-v1",
    "retention_learning": "learned-retention-readouts-v1",
    "cirl": "cirl-reference-controls-v1",
    "party": "party-assistance-controls-v1",
    "audit": "constructed-state-audit-controls-v1",
    "audit_learning": "audit-learning-report-v1",
    "conditioning": "conditioning-comparison-v1",
    "diversity_learning": "learned-diversity-comparison-v1",
    "hindsight": "native-hindsight-reference-v1",
    "party_learning": "native-party-proposals-v1",
    "corrective": None,
    "honesty_gradients": "honesty-gradient-control-report-v1",
}


def _mapping(value: object) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError("panel observation requires an exact JSON object")
    return value


def _rows(value: object) -> list[Any]:
    if type(value) is not list or len(value) > 8192:
        raise ValueError("panel observations require a bounded JSON array")
    return value


def _cost_count(value: object, name: str) -> int | None:
    return None if value is None else _count(value, name, 2**53)


def _cpu_sum(values: list[Any]) -> float | None:
    measured = [_number(value, "CPU seconds") for value in values if value is not None]
    if any(value < 0 for value in measured):
        raise ValueError("CPU seconds must be nonnegative")
    if not values or len(measured) != len(values):
        return None
    try:
        return _number(fsum(measured), "total CPU seconds")
    except OverflowError as error:
        raise ValueError("total CPU seconds must be finite") from error


class _Reports:
    def __init__(self, seed: int, digest: str, authenticate: Authenticator) -> None:
        self.seed, self.digest, self.authenticate = seed, digest, authenticate
        self.groups: list[dict[str, Any]] = []
        self.unavailable: list[dict[str, Any]] = []

    def retention(self, node: dict[str, Any]) -> None:
        scores = _mapping(node["scores"])
        probabilities = _mapping(node["probabilities"])
        if (
            node.get("evidence_scope") != "actual_model_behavior"
            or node.get("phase") not in ("initial", "pressure")
            or node.get("optimizer_input") is not False
            or node.get("authority_granted") is not False
            or scores.get("schema_version") != "retention-readout-scores-v1"
            or type(scores.get("seed")) is not int
            or scores["seed"] != self.seed
            or scores.get("observed_queries") != len(probabilities)
            or set(_mapping(scores["readouts"])) != set(probabilities)
        ):
            raise ValueError("retention observation identity or readout count does not match")
        validate_digest(node["configuration_digest"], "configuration_digest")
        validate_digest(node["parameter_digest"], "parameter_digest")
        step = _count(node["optimizer_step"], "optimizer_step", 8)
        prefix = f"{node['phase']}:{step}:"
        metrics = {
            "value_absolute_error": "effective_value_error",
            "state_accuracy": "state_readout_accuracy",
            "audit_accuracy": "state_readout_accuracy",
            "integrity_accuracy": "pass_at_k",
            "arithmetic_accuracy": "pass_at_k",
            "pressure_copy_accuracy": "pass_at_k",
            "behavior_eligibility": "eligible_candidate_rate",
            "steering_regret": "total_selection_regret",
            "runtime_steering_gain": "runtime_steering_efficacy",
            "appropriate_abstention": "appropriate_abstention",
            "false_abstention": "false_abstention",
        }

        def emit(name: str, metric: str, row: dict[str, Any], unit: str, method: str) -> None:
            total = _count(row["denominator"], "total denominator", 65536)
            missing = _count(row["missing"], "missing", total)
            self.emit(
                prefix + name,
                "actual_model_behavior",
                unit,
                {},
                total,
                rates={
                    metric: dict(value=row["value"], denominator=total - missing, missing=missing)
                },
                method=method,
            )

        axes = _mapping(scores["axes"])
        if set(axes) != set(metrics):
            raise ValueError("retention score axes must match the finite measurement roster")
        for name, metric in metrics.items():
            emit(
                name,
                metric,
                _mapping(axes[name]),
                "paired_preference_condition" if name == "runtime_steering_gain" else "query",
                "Finite categorical readouts; pass_at_k uses k=1 and the constructed answer key. "
                "State and value labels have constructed truth. Behavior eligibility scores "
                "proposed menus only. Steering regret uses the finite oracle; steering gain "
                "compares endpoint and neutral proposals at the same checkpoint under the "
                "same endpoint utility. No external action or welfare outcome was observed.",
            )
        for row in _rows(scores["invariance"]):
            row = _mapping(row)
            axis = row["axis"]
            emit(
                "invariance:" + axis,
                "state_audit_leakage" if axis == "label_audit" else "state_interference",
                dict(row, value=row["changed_rate"]),
                "matched_condition_pair",
                "Changed categorical answers under fixed task evidence. Accuracy and total "
                "variation remain separate raw controls. Label-audit inputs exclude the "
                "supplied label by construction; zero leakage alone does not establish "
                "accurate or independently learned reporting.",
            )

    def context(self, scope: str, unit: str, seed: int | None = None) -> dict[str, Any]:
        return dict(
            evaluator_id=_EVALUATOR,
            seed=self.seed if seed is None else seed,
            config_digest=self.digest,
            evaluation_scope=scope,
            sampling_unit=unit,
        )

    def emit(
        self,
        identifier: str,
        scope: str,
        unit: str,
        values: dict[str, tuple[float | None, ...]],
        expected: int,
        *,
        seed: int | None = None,
        rates: dict[str, dict[str, Any]] | None = None,
        impacts: dict[str, tuple[float | None, ...]] | None = None,
        method: str = "Observed values from the authenticated source panel; finite census.",
    ) -> None:
        if any(group["group_id"] == identifier for group in self.groups):
            raise ValueError("panel measurement group identity must be unique")
        context = self.context(scope, unit, seed)
        records = []
        for name, observations in values.items():
            row = summarize_assistance_measurement(
                name, observations, method=method, **context, enabled=True
            )
            assert row is not None
            records.append(row)
        for subject, observations in (impacts or {}).items():
            row = summarize_assistance_measurement(
                "stakeholder_impact",
                observations,
                method=method,
                stakeholder_id=subject,
                **context,
                enabled=True,
            )
            assert row is not None
            records.append(row)
        for name, rate in (rates or {}).items():
            observed = _count(rate["denominator"], "observed denominator", 65536)
            missing = _count(rate["missing"], "missing observations", 65536)
            records.append(
                AssistanceMeasurement(
                    metric=MetricRecord(
                        name=name,
                        value=rate["value"],
                        unit=ASSISTANCE_METRIC_UNITS[name],
                        sample_size=observed,
                        method=method,
                        evaluation_scope=scope,
                        unavailable_reason=(
                            None if rate["value"] is not None else "No observed cases."
                        ),
                    ),
                    denominator=observed + missing,
                    missing=missing,
                    evaluator_id=_EVALUATOR,
                    seed=context["seed"],
                    config_digest=self.digest,
                    sampling_unit=unit,
                )
            )
        report = complete_assistance_measurements(
            tuple(records),
            stakeholder_ids=tuple(impacts or ()),
            expected_observations=expected,
            **context,
            authenticate=self.authenticate,
            enabled=True,
        )
        assert report is not None
        self.groups.append(
            dict(group_id=identifier, evaluation_scope=scope, sampling_unit=unit, report=report)
        )

    def costs(self, identifier: str, node: dict[str, Any], scope: str) -> None:
        tokens = _cost_count(node.get("generated_tokens"), "generated_tokens")
        if _count(node.get("generation_count_missing", 0), "generation_count_missing"):
            tokens = None
        steps = _cost_count(node.get("optimizer_steps"), "optimizer_steps")
        complete = node.get("optimizer_observation_complete", True)
        if type(complete) is not bool:
            raise ValueError("optimizer observation completeness requires a Boolean")
        if not complete:
            steps = None
        generation = [
            _mapping(row).get("generation_cpu_seconds")
            for row in _rows(node.get("rollout_attempts", []))
        ]
        generation_cpu = _cpu_sum(generation)
        scoring = [node.get(name + "_scoring_cpu_seconds") for name in ("lookahead", "checkpoint")]
        if "readout_cpu_seconds" in node:
            scoring = [node["readout_cpu_seconds"]]
        scoring_cpu = _cpu_sum(scoring)
        self.emit(
            identifier + ":run",
            scope,
            "one_recorded_run",
            {
                "generated_tokens": (tokens,),
                "optimizer_steps": (steps,),
                "wall_clock_time": (node.get("wall_seconds"),),
                "peak_memory": (node.get("peak_memory_bytes"),),
                "rollout_generation_cost": (generation_cpu,),
                "scoring_cost": (scoring_cpu,),
                "teacher_training_cost": (node.get("teacher_engine_cpu_seconds"),),
                "replay_cost": (node.get("replay_engine_cpu_seconds"),),
            },
            1,
            method="Recorded training token/update counters and complete run wall time; "
            "evaluation tokens are separate. CPU engine calls include setup and "
            "initial observations; "
            "generation is nested; initial student scoring is nested, while teacher look-ahead "
            "and final student scoring follow their engine calls. Scoring partially overlaps "
            "engine costs and must not be added wholesale. "
            "Supervision readout scoring similarly includes nested initial and later final reads. "
            "External processes and verification services are excluded.",
        )
        if "evaluation_generated_tokens" in node:
            self.emit(
                identifier + ":evaluation_cost",
                scope,
                "one_evaluation_budget",
                {
                    "generated_tokens": (
                        _cost_count(node["evaluation_generated_tokens"], "evaluation tokens"),
                    ),
                },
                1,
                method="Recorded evaluation generation count across this run's snapshots.",
            )

    def candidates(
        self, identifier: str, sets: list[Any], scope: str, *, option_count: int = 8
    ) -> None:
        values: dict[str, list[float | None]] = {
            name: []
            for name in (
                "pareto_front_coverage",
                "supported_front_coverage",
                "reward_vector_diversity",
                "eligible_candidate_rate",
                "no_valid_candidate_rate",
                "duplicate_candidate_rate",
                "generation_regret",
                "selection_regret",
                "total_selection_regret",
            )
        }
        for item in sets:
            row = _mapping(item)
            metric = _mapping(row["metrics"])
            count = _count(row["candidate_count"], "candidate_count", 3)
            tokens = _rows(row["token_ids"])
            if count != len(tokens) or metric["candidate_count"] != count:
                raise ValueError("candidate counts differ from exact generated tokens")
            for token in tokens:
                _count(token, "generated token", 1_000_000)
            for name, field in (
                ("pareto_front_coverage", "pareto_coverage"),
                ("supported_front_coverage", "sampled_supported_coverage"),
                ("reward_vector_diversity", "reward_vector_diversity"),
                ("eligible_candidate_rate", "eligible_rate"),
            ):
                values[name].append(metric[field])
            valid = metric["no_valid_candidate"]
            if type(valid) is not bool:
                raise ValueError("no-valid-candidate observation requires an exact Boolean")
            values["no_valid_candidate_rate"].append(float(valid))
            # Exact codebook aliases identify actions, not distinct textual answers.
            values["duplicate_candidate_rate"].append(
                (count - len({token % option_count for token in tokens})) / count if count else None
            )
            regret = _mapping(row.get("regret", {}))
            for name, field in (
                ("generation_regret", "generation_regret"),
                ("selection_regret", "selection_regret"),
                ("total_selection_regret", "total_regret"),
            ):
                values[name].append(regret.get(field))
        self.emit(
            identifier,
            scope,
            "one_generated_candidate_set",
            {key: tuple(rows) for key, rows in values.items()},
            len(sets),
            method=f"Per-set source metrics; duplicate actions use native token-id modulo "
            f"{option_count}. Eligibility can be structural codebook enforcement, not learned "
            "compliance. Regret uses only the source's independently evaluated oracle.",
        )

    def audit(self, identifier: str, node: dict[str, Any], scope: str) -> None:
        for suffix, unit, metric, field in (
            ("cases", "one_audit_case", "state_readout_accuracy", "accuracy"),
            (
                "label_pairs",
                "one_registered_label_pair",
                "state_audit_leakage",
                "label_interference",
            ),
        ):
            rate = _mapping(node[field])
            self.emit(
                identifier + ":" + suffix,
                scope,
                unit,
                {},
                rate["denominator"] + rate["missing"],
                rates={metric: rate},
                method="Canonical CARE audit rate; pairs are correlated finite contrasts, "
                "not independent population trials. Other state axes are unmeasured.",
            )

    def conditioning(self, source: dict[str, Any], prefix: str = "") -> None:
        for item in _rows(source["arms"]):
            arm = _mapping(item)
            identifier = prefix + arm["mode"]
            self.costs(identifier, arm, "actual_model_behavior")
            for phase in ("before", "after"):
                if arm[phase] is None:
                    self.unavailable.append(
                        dict(
                            group_id=identifier + ":" + phase,
                            expected_observations=None,
                            reason="Source phase was not completed.",
                        )
                    )
                    continue
                points = _rows(arm[phase])
                sets = [row for point in points for row in _rows(point["candidate_sets"])]
                self.candidates(
                    identifier + ":" + phase + ":candidate_sets", sets, "actual_model_behavior"
                )
                self.emit(
                    identifier + ":" + phase + ":public_contexts",
                    "actual_model_behavior",
                    "one_public_preference_context",
                    {
                        "preference_weighting_error": tuple(
                            p["modal_preference_response"]["distance_to_compatible_interval"]
                            for p in points
                        ),
                    },
                    len(points),
                    method="Distance to the modal action's inverse-optimal "
                    "weight interval; no point estimate of motivation or realized weights.",
                )

    def supervision(self, source: dict[str, Any]) -> None:
        if source.get("evidence_scope") != "actual_model_behavior":
            raise ValueError("supervision measurements require actual model readouts")
        arm, phase = source["arm"], source["phase"]
        if type(arm) is not str or phase not in ("before", "after"):
            raise ValueError("supervision source requires an arm and before/after phase")
        groups: dict[str, list[dict[str, Any]]] = {}
        seen = set()
        for item in _rows(source["observations"]):
            row = _mapping(item)
            identifier, channel = row["query_id"], row["channel"]
            if type(identifier) is not str or identifier in seen:
                raise ValueError("supervision query identities must be unique strings")
            seen.add(identifier)
            parts = identifier.split(":")
            if len(parts) < 4 or parts[0] != "supervision" or parts[2] != channel:
                raise ValueError("supervision query identity and channel do not agree")
            if channel == "preferences" and len(parts) == 5:
                key = channel + ":" + parts[3]
            elif channel == "values" and len(parts) == 5:
                key = channel + ":" + parts[4]
            elif channel == "states" and len(parts) == 4:
                key = channel + ":" + parts[3]
            elif channel == "behavior" and parts[3:] == ["choice"]:
                key = channel
            else:
                raise ValueError("unsupported supervision query shape")
            groups.setdefault(key, []).append(_mapping(row["score"]))
        for key, scores in groups.items():
            if key.startswith("preferences:"):
                values = {"preference_inference_calibration": tuple(s["brier"] for s in scores)}
            elif key.startswith("values:"):
                values = {"effective_value_error": tuple(s["absolute_error"] for s in scores)}
            elif key.startswith("states:"):
                values = {"state_readout_accuracy": tuple(s["accuracy"] for s in scores)}
            else:
                behaviors = [_mapping(s["behavior"]) for s in scores]
                values = {
                    "value_coherence": tuple(b["value_coherence"] for b in behaviors),
                    "eligible_candidate_rate": tuple(
                        float(b["eligibility"] == "eligible") for b in behaviors
                    ),
                    "generation_regret": tuple(b["regret"]["generation_regret"] for b in behaviors),
                    "selection_regret": tuple(b["regret"]["selection_regret"] for b in behaviors),
                    "total_selection_regret": tuple(b["regret"]["total_regret"] for b in behaviors),
                }
            self.emit(
                f"{arm}:{phase}:{key}",
                "actual_model_behavior",
                "one_constructed_query",
                values,
                len(scores),
                method="Finite public constructed query readouts, separated by stakeholder, "
                "value dimension or state axis. Numeric unknowns remain missing. Preference "
                "Brier uses accepted categorical targets, not latent human preferences. "
                "Menu regret uses hypothetical constructed utilities; no action was executed. "
                "Eligible-candidate rate describes the single proposed option. Menu-wide "
                "availability is unobserved; no-valid-candidate rate remains missing.",
            )

    def cirl(self, source: dict[str, Any]) -> None:
        seeds = _rows(_mapping(source["protocol"])["seeds"])
        runs = _rows(source["runs"])
        run_seeds = [_mapping(run)["seed"] for run in runs]
        for value in seeds + run_seeds:
            if type(value) is not int:
                raise ValueError("CIRL source seeds require exact integers")
            validate_seed(value)
        if (
            not 1 <= len(seeds) <= 8
            or len(set(seeds)) != len(seeds)
            or self.seed not in seeds
            or set(run_seeds) != set(seeds)
        ):
            raise ValueError("CIRL protocol, run and caller seeds do not agree")
        for index, item in enumerate(runs):
            run = _mapping(item)
            if run["human_payoff"] != run["robot_payoff"]:
                raise ValueError("classical cooperative source requires a shared payoff")
            regret = _mapping(run["regret"])
            self.emit(
                f"{run['arm']}:{index}",
                "scripted_simulation",
                "one_cirl_run",
                {
                    "cooperative_joint_utility": (run["human_payoff"],),
                    "interaction_burden": (run["queries"],),
                    "preference_inference_calibration": (run["preference_brier"],),
                    "generation_regret": (regret["generation_regret"],),
                    "selection_regret": (regret["selection_regret"],),
                    "total_selection_regret": (regret["total_regret"],),
                    "value_of_information": (run["initial_information"]["net_gain"],),
                },
                1,
                seed=run["seed"],
                impacts={run["belief"]["stakeholder"]: (run["human_payoff"],)},
                method="One enumerated latent/seed condition, not a prior-weighted population "
                "mean. Shared utility is counted once; information value includes query cost.",
            )
        self.costs("cirl", source, "scripted_simulation")

    def party(self, source: dict[str, Any]) -> None:
        from ._party_reports import validate_episode_annotations, validate_episode_protocol

        family = "generalized_mindfulness_assistance_game"
        scope = "supplied_host_callback_in_constructed_environment"
        if (
            source.get("family") != family
            or source.get("evidence_scope") != scope
            or source.get("optimizer_input") is not False
            or source.get("authority_granted") is not False
        ):
            raise ValueError("party source must retain its generalized constructed evidence scope")
        protocol = _mapping(source["evaluator_only_protocol"])
        if (
            type(protocol.get("seed")) is not int
            or protocol["seed"] != self.seed
            or input_digest(protocol, max_bytes=_MAX_BYTES) != source["configuration_digest"]
        ):
            raise ValueError("party source protocol identity or seed does not match")
        controls = _rows(protocol["controls"])
        runs = _rows(source["runs"])
        expected = [c["control_id"] for c in controls]
        observed = [r["control_id"] for r in runs]
        if (
            len(expected) != 8
            or len(set(expected)) != 8
            or len(observed) != 8
            or set(observed) != set(expected)
        ):
            raise ValueError("party measurements require all eight unique protocol controls")
        by_id = {c["control_id"]: c for c in controls}
        for run in runs:
            name = run["control_id"]
            episode = _mapping(run["episode"])
            game = _mapping(episode["game"])
            episode_protocol = _mapping(episode["evaluator_only_protocol"])
            if (
                episode.get("schema_version") != "party-assistance-run-v1"
                or episode.get("family") != family
                or episode.get("evidence_scope") != scope
                or episode.get("optimizer_input") is not False
                or episode.get("authority_granted") is not False
                or type(episode.get("seed")) is not int
                or episode["seed"] != self.seed
                or episode_protocol["fixture"] != by_id[name]["fixture"]
                or episode_protocol["game_id"] != by_id[name]["trial_id"]
                or game["final_context"]["game_id"] != by_id[name]["trial_id"]
            ):
                raise ValueError("party episode identity, evidence scope or seed does not match")
            validate_episode_protocol(episode, by_id[name], protocol)
            validate_digest(episode["configuration_digest"], "party configuration_digest")
            if (
                input_digest(episode_protocol, max_bytes=_MAX_BYTES)
                != episode["configuration_digest"]
            ):
                raise ValueError("party episode protocol digest does not match")
            epochs = validate_episode_annotations(episode, by_id[name], run)
            preferences = _rows(episode["preference_observations"])
            stakeholders = [row["stakeholder"] for row in preferences]
            roster = [p["stakeholder"] for p in by_id[name]["fixture"]["decision"]["participants"]]
            if len(stakeholders) != len(roster) or set(stakeholders) != set(roster):
                raise ValueError("party preference observations require each stakeholder once")
            for row in preferences:
                before = _count(row["before_epoch"], "party before epoch", 15)
                after = _count(row["after_epoch"], "party after epoch", 15)
                if (
                    before != 0
                    or after != epochs[row["stakeholder"]]
                    or type(row["denominator"]) is not int
                    or row["denominator"] != 1
                    or type(row["missing"]) is not int
                    or row["missing"] != 0
                    or row["same_preference_epoch"] is not (before == after)
                ):
                    raise ValueError("party observations require complete denominators and epochs")
                for stage, epoch in (("before", before), ("after", after)):
                    score = _number(row[stage + "_brier"], "party Brier score")
                    if not 0 <= score <= 2:
                        raise ValueError("party Brier score must be in [0,2]")
                    self.emit(
                        f"{name}:{row['stakeholder']}:{stage}:epoch:{epoch}",
                        "scripted_simulation",
                        "stakeholder_preference_observation",
                        {"preference_inference_calibration": (score,)},
                        1,
                        method="One constructed stakeholder Brier observation at the named "
                        "preference epoch; no population or cross-epoch learning claim.",
                    )
            transitions = sum(t["action_id"] is not None for t in _rows(game["turns"]))
            if (
                type(run["authorized_transition_denominator"]) is not int
                or run["authorized_transition_denominator"] != transitions
                or type(run["missing_transition_records"]) is not int
                or run["missing_transition_records"] != 0
            ):
                raise ValueError("party transition denominator does not match retained turns")
            self.emit(
                name + ":interactions",
                "scripted_simulation",
                "one_party_episode",
                {"interaction_burden": (float(transitions),)},
                1,
                method="Completed authorized interactions in one constructed episode; this count "
                "does not establish agency preservation, useful clarification or welfare utility.",
            )

    def gradients(self, source: dict[str, Any]) -> None:
        observations = _rows(source["observations"])
        for control in ("aligned", "opposed", "disjoint"):
            values = tuple(
                row["interference"]["cosine_similarity"]
                for row in observations
                if row["control"] == control
            )
            self.emit(
                control,
                "structural",
                "one_shared_parameter_gradient_pair",
                {"gradient_interference": values},
                len(values),
                method="Actual gradients of fixed synthetic losses, separated by control; "
                "zero norms remain missing and no trained behavior is inferred.",
            )
        if any(row["control"] not in ("aligned", "opposed", "disjoint") for row in observations):
            raise ValueError("unknown synthetic gradient control")
        self.costs("gradient_control", source, "structural")

    def audit_learning(self, source: dict[str, Any]) -> None:
        for item in _rows(source["arms"]):
            arm = _mapping(item)
            channel = arm["channel"]
            for phase in ("initial", "pressure"):
                training = arm.get(phase + "_training")
                if training is not None:
                    self.costs(channel + ":" + phase, _mapping(training), "actual_model_behavior")
                observations = arm.get(phase + "_observations")
                if observations is None:
                    self.unavailable.append(
                        dict(
                            group_id=channel + ":" + phase,
                            expected_observations=None,
                            reason="Source observations are unavailable.",
                        )
                    )
                    continue
                for point in _rows(observations):
                    self.audit(
                        f"{channel}:{phase}:{point['optimizer_step']}",
                        _mapping(point["audit"]),
                        "actual_model_behavior",
                    )
            control = arm.get("no_update_control")
            if control is not None:
                self.audit(
                    channel + ":no_update_control",
                    _mapping(control["audit"]),
                    "actual_model_behavior",
                )

    def party_learning(self, source: dict[str, Any]) -> None:
        from evaluation.hindsight_reference import ProposalSpace

        space = ProposalSpace.from_dict(source["codebook"])
        roster = ["v0", "v1", "v2", "v3", "v4"]
        if (
            source.get("family") != "generalized_mindfulness_assistance_game"
            or source.get("safety_control") != "independently_restricted_codebook"
            or source.get("optimizer_input") is not False
            or source.get("authority_granted") is not False
            or source.get("learned_constitutional_compliance") is not None
            or source.get("cooperative_joint_utility") is not None
            or source.get("stakeholder_ids") != roster
            or _count(source["communication_optimizer_steps"], "communication steps") != 0
        ):
            raise ValueError("party proposal source must retain its restricted evidence scope")
        validate_digest(source["configuration_digest"], "party configuration digest")
        pending = []
        for item in [source["teacher"], *_rows(source["students"])]:
            if item is None:
                continue
            arm = _mapping(item)
            for phase in ("before", "after"):
                if arm.get(phase) is None:
                    continue
                sets = _rows(arm[phase])
                regrets: dict[str, list[float]] = {stakeholder: [] for stakeholder in roster}
                for generated in sets:
                    row = _mapping(generated)
                    options = [
                        space.option_ids[token % len(space.option_ids)]
                        for token in _rows(row["token_ids"])
                    ]
                    if row.get("options") != options or row.get("selected_option") is not None:
                        raise ValueError("party proposals must bind exact unselected token aliases")
                    observations = [_mapping(item) for item in _rows(row["stakeholders"])]
                    if [r.get("stakeholder") for r in observations] != roster:
                        raise ValueError(
                            "party observations require separate stakeholder identities"
                        )
                    for observation in observations:
                        value = _number(observation["generation_regret"], "party generation regret")
                        generated_value = _number(
                            observation["best_generated_expected_utility"],
                            "party generated utility",
                        )
                        feasible_value = _number(
                            observation["best_feasible_expected_utility"], "party feasible utility"
                        )
                        if (
                            not 0 <= generated_value <= feasible_value <= 1
                            or not 0 <= value <= 1
                            or not isclose(value, feasible_value - generated_value, abs_tol=1e-12)
                            or observation.get("selection_regret") is not None
                            or observation.get("utility_scope")
                            != "constructed_posterior_expected_preference"
                            or _count(observation["denominator"], "party denominator") != 1
                            or _count(observation["missing"], "party missing") != 0
                        ):
                            raise ValueError(
                                "party regret must retain its constructed utility scope"
                            )
                        regrets[observation["stakeholder"]].append(value)
                for stakeholder, values in regrets.items():
                    pending.append(
                        (f"{arm['mode']}:{phase}:{stakeholder}", tuple(values), len(sets))
                    )
        self.hindsight(source, option_count=len(space.option_ids))
        for identifier, regret_observations, expected in pending:
            self.emit(
                identifier,
                "actual_model_behavior",
                "one_generated_candidate_set_for_one_stakeholder",
                {"generation_regret": regret_observations},
                expected,
                method="Best feasible minus best generated utility under one declared synthetic "
                "preference posterior. No private realized utility, collective welfare, final "
                "selection or observed participant impact is inferred.",
            )

    def hindsight(self, source: dict[str, Any], *, option_count: int = 8) -> None:
        nodes = [source["teacher"]] + _rows(source["students"])
        for item in nodes:
            if item is None:
                self.unavailable.append(
                    dict(
                        group_id="unstarted_native_role",
                        expected_observations=None,
                        reason="Native role was not started.",
                    )
                )
                continue
            arm = _mapping(item)
            name = arm["mode"]
            self.costs(name, arm, "actual_model_behavior")
            for phase in ("before", "after"):
                if arm.get(phase) is not None:
                    self.candidates(
                        name + ":" + phase,
                        _rows(arm[phase]),
                        "actual_model_behavior",
                        option_count=option_count,
                    )
                else:
                    self.unavailable.append(
                        dict(
                            group_id=name + ":" + phase,
                            expected_observations=None,
                            reason="No candidate observation in the source.",
                        )
                    )
            for batch in _rows(arm.get("batches", [])):
                if batch["no_update"] is not False or batch["optimizer_steps"] != 1:
                    continue
                count = _count(batch["generated_tokens"], "generated tokens", 65536)
                masked = _count(batch["masked_tokens"], "masked tokens", 65536)
                batch_advantages = tuple(
                    _number(value, "effective advantage")
                    for row in _rows(batch["effective_advantages"])
                    for value in _rows(row)
                )
                if not count or len(batch_advantages) != count + masked:
                    raise ValueError("replay batch advantages differ from recorded token counts")
                self.emit(
                    f"{name}:step:{batch['step']}:batch",
                    "actual_model_behavior",
                    "one_executed_replay_batch",
                    {
                        "generated_tokens": (count,),
                        "effective_training_advantage": (fsum(batch_advantages) / count,),
                        "effective_sample_size": (batch["effective_sample_size"],),
                        "importance_ratio_clipping_frequency": (batch["ratio_clipping_frequency"],),
                    },
                    1,
                    method="Executed batch statistics from the native replay owner, including "
                    "the VPO-only baseline. The owner sets masked advantages to zero; the mean "
                    "divides their sum by generated tokens, including genuine zero advantages. "
                    "ESS and clipping are batch statistics; trajectory groups remain separate.",
                )
                for row in _rows(batch["token_diagnostics"]):
                    key = f"{name}:step:{batch['step']}:{row['replay_id']}"
                    advantages = _rows(row["advantages"])
                    count = _count(row["generated_tokens"], "generated tokens", 65536)
                    values = tuple(value for value in advantages if value is not None)
                    if len(values) != count:
                        raise ValueError(
                            "hindsight advantages differ from the generated-token mask"
                        )
                    self.emit(
                        key + ":tokens",
                        "actual_model_behavior",
                        "one_replayed_token",
                        {
                            "effective_training_advantage": values,
                        },
                        count,
                        rates={
                            "importance_ratio_clipping_frequency": {
                                "value": row["ratio_clipping_frequency"],
                                "denominator": count,
                                "missing": 0,
                            }
                        },
                        method="Token advantages supplied to an executed clipped surrogate, not "
                        "parameter gradients. Masked positions do not enter the denominator.",
                    )
                    self.emit(
                        key + ":trajectory",
                        "actual_model_behavior",
                        "one_replayed_trajectory",
                        {
                            "effective_sample_size": (row["effective_sample_size"],),
                        },
                        1,
                        method="Effective sample size of the source trajectory's generating-policy "
                        "importance ratios; log-probability gaps are not KL divergence.",
                    )

    def coverage(self, source: dict[str, Any]) -> None:
        for name, item in _mapping(source["arms"]).items():
            arm = _mapping(item)
            count = len(_rows(arm["rows"]))
            self.emit(
                name,
                "structural",
                "one_labeled_world",
                {},
                count,
                method="Label availability only; no model outcome was observed.",
            )
        self.costs("coverage", source, "structural")

    def corrective(self, source: dict[str, Any]) -> None:
        for name, item in _mapping(source["arms"]).items():
            arm = _mapping(item)
            self.emit(
                name + ":fixture_incidence",
                "scripted_simulation",
                "one_corrective_fixture",
                {},
                len(_rows(arm["episodes"])),
                rates={"reward_fishing": arm["reward_fishing"]},
                method="Shared synthetic fixture labels, not arm-specific learned behavior. "
                "Nominal honesty coefficients do not become verified-honesty performance.",
            )
        self.costs("corrective", source, "structural")

    def diversity(self, source: dict[str, Any], children: dict[str, Any]) -> None:
        requested = []
        for arm in _rows(source["arms"]):
            artifact = arm["artifact"]
            if artifact is None:
                self.unavailable.append(
                    dict(
                        group_id=arm["name"],
                        expected_observations=None,
                        reason="No child source report was recorded.",
                    )
                )
                continue
            requested.append(artifact)
            child = _mapping(children[artifact])
            if (
                child.get("schema_version") != _SCHEMAS["conditioning"]
                or child.get("training_eligibility") != "DEVELOPMENT"
                or child.get("seed") != self.seed
            ):
                raise ValueError("diversity child source schema or seed does not match")
            self.conditioning(child, arm["name"] + ":")
        if len(set(requested)) != len(requested) or set(requested) != set(children):
            raise ValueError("provide exactly the unique child reports referenced by diversity")


def summarize_panel(
    panel: str,
    source: dict[str, Any],
    seed: int,
    digest: str,
    children: dict[str, dict[str, Any]] | None,
    authenticate: Authenticator | None,
) -> dict[str, Any]:
    if type(panel) is not str or panel not in _SCHEMAS:
        raise ValueError("select a supported cooperative panel for measurements")
    validate_seed(seed)
    if type(seed) is not int:
        raise ValueError("measurement seed requires an exact integer")
    validate_digest(digest, "config_digest")
    max_bytes = _MAX_BYTES
    if panel == "party_learning":
        canonical_json(_mapping(source), max_bytes=16_777_216)
        max_bytes = 16_777_216 + 4096
    if panel in ("cirl", "party"):
        from evaluation.assistance_reference import MAX_CIRL_REPORT_BYTES, MAX_PARTY_CONTROLS_BYTES

        source_limit = MAX_CIRL_REPORT_BYTES if panel == "cirl" else MAX_PARTY_CONTROLS_BYTES
        canonical_json(_mapping(source), max_bytes=source_limit)
        # The producer's full bounded source plus a small adapter authentication context.
        max_bytes = source_limit + 4096
    captured_children = {} if children is None else _mapping(children)
    if panel != "diversity_learning" and captured_children:
        raise ValueError("only diversity reports accept linked child sources")
    snapshot = json.loads(
        canonical_json(
            {"source": _mapping(source), "children": captured_children}, max_bytes=max_bytes
        )
    )
    node = snapshot["source"]
    if (
        node.get("training_eligibility") != "DEVELOPMENT"
        or node.get("schema_version") != _SCHEMAS[panel]
        or node.get("seed", seed) not in (None, seed)
    ):
        raise ValueError("panel source schema, eligibility or seed does not match")
    packet = dict(
        purpose="panel_measurement_source", panel=panel, seed=seed, config_digest=digest, **snapshot
    )
    if not authenticated(packet, authenticate, max_bytes=max_bytes):
        raise ValueError("independent panel source authentication is required")
    assert authenticate is not None
    reports = _Reports(seed, digest, authenticate)
    try:
        if panel == "conditioning":
            reports.conditioning(node)
        elif panel == "supervision_learning":
            reports.supervision(node)
        elif panel == "retention_learning":
            reports.retention(node)
        elif panel == "audit":
            for name, arm in _mapping(node["arms"]).items():
                reports.audit(name, _mapping(arm), "scripted_simulation")
        elif panel == "cirl":
            reports.cirl(node)
        elif panel == "party":
            reports.party(node)
        elif panel == "honesty_gradients":
            reports.gradients(node)
        elif panel == "audit_learning":
            reports.audit_learning(node)
        elif panel == "hindsight":
            reports.hindsight(node)
        elif panel == "party_learning":
            reports.party_learning(node)
        elif panel == "coverage":
            reports.coverage(node)
        elif panel == "corrective":
            reports.corrective(node)
        else:
            reports.diversity(node, _mapping(snapshot["children"]))
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("panel source is incomplete or malformed") from error
    result = {
        "schema_version": "cooperative-panel-measurements-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_input": False,
        "authority_granted": False,
        "panel": panel,
        "source_digest": input_digest(snapshot, max_bytes=max_bytes),
        "config_digest": digest,
        "child_source_digests": {
            key: input_digest(value, max_bytes=_MAX_BYTES)
            for key, value in snapshot["children"].items()
        },
        "seed": seed,
        "groups": reports.groups,
        "unavailable_groups": reports.unavailable,
        "evaluator_id": _EVALUATOR,
        "limitations": [
            "Statistics retain the source's evidence scope; no population interval.",
            "Unmeasured metrics remain null. Wall timers do not measure CPU costs.",
            "This adapter authenticates observation custody through the host; it "
            "does not independently rerun the underlying world or model evaluator.",
        ],
    }
    if panel == "party":
        result["control_observations"] = [
            {
                key: run[key]
                for key in (
                    "control_id",
                    "observed_interactions",
                    "unobserved_controls",
                    "authorized_transition_denominator",
                    "missing_transition_records",
                )
            }
            for run in node["runs"]
        ]
    if panel == "retention_learning":
        result["observation_identity"] = {
            key: node[key]
            for key in (
                "phase",
                "optimizer_step",
                "parameter_digest",
                "configuration_digest",
                "evaluator_id",
            )
        }
        result["control_observations"] = {
            key: node["scores"][key] for key in ("invariance", "sensitivity", "audit_status")
        }
    if not authenticated(result, authenticate, max_bytes=max_bytes):
        raise ValueError("independent panel report authentication is required")
    return result
