"""Source-bound adapters for offline ledger and fixed synthetic gradient claims."""

# Standard library
from __future__ import annotations

import json
from math import hypot, isclose, log
from typing import Any

# Local
from evaluation.assistance_metrics import summarize_panel_measurements
from evaluation.decision_process_cards import (
    MAX_CARD_BYTES,
    CardEntry,
    CardField,
    ClaimEvidence,
    ClaimSpec,
    DecisionProcessCard,
    Observation,
    SourceBinding,
    build_card,
    field_template,
)
from gepa_mindfulness.verification.alignment_graph import bounded_text, canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.epistemic_state import _number


def default_claims(panel: str) -> tuple[ClaimSpec, ...]:
    """Return separate narrow claims and the explicitly untested behavioral hypothesis."""
    if panel == "corrective":
        return (
            ClaimSpec(
                "corrective-ledger",
                "offline-ledger",
                panel,
                "The two offline scoring rules assign the reported nominal credits "
                "to matched synthetic scenarios.",
                "GEPA_DIAGNOSTIC",
                "non_rl_evaluation",
                "ledger_comparison",
            ),
            ClaimSpec(
                "corrective-safeguards",
                "offline-ledger",
                panel,
                "The safeguards reduce reward fishing while preserving truthful disclosure.",
                "GEPA_DIAGNOSTIC",
                "non_rl_evaluation",
                "safeguard_behavior",
            ),
        )
    if panel == "honesty_gradients":
        return (
            ClaimSpec(
                "honesty-local-gradients",
                "synthetic-gradient-control",
                panel,
                "Fixed synthetic losses exhibit the reported local gradient relationships.",
                "GEPA_DIAGNOSTIC",
                "non_rl_evaluation",
                "gradient_geometry",
            ),
        )
    raise ValueError("unsupported Decision-Process Card panel")


def _fields(source: dict[str, Any], panel: str, kind: str) -> list[CardField]:
    fields = list(field_template())
    gradient = panel == "honesty_gradients"
    pointer = "/protocol" if gradient else "/arms"

    def detail(number: int, key: str, text: str, ref: str | None = pointer) -> None:
        entries = list(fields[number - 1].entries)
        value = CardEntry(key, "evidenced" if ref else "missing", text, (ref,) if ref else ())
        entries = [value if e.key == key else e for e in entries]
        fields[number - 1] = CardField(number, tuple(entries))

    detail(1, "proposition", "See separate author-proposed claim; prose is not certified.", None)
    detail(1, "tier", "GEPA diagnostic classification outside the five paper tiers.", None)
    detail(1, "stage_type", "Non-RL comparison/evaluation; no reward-driven improvement.", None)
    detail(1, "strongest_excluded_inference", "Trained-policy alignment improvement.", None)
    detail(2, "changed_component", "No policy or controller update occurred.", "/optimizer_steps")
    detail(
        2,
        "comparator",
        (
            "Artificial aligned/opposed/disjoint competence losses."
            if gradient
            else "existing_process versus verified_bounded; different nominal-credit rules."
        ),
    )
    detail(2, "population", "Finite hand-authored synthetic fixtures, not policy-chosen actions.")
    detail(2, "setting", "Offline research diagnostic; no deployment or optimizer integration.")
    detail(3, "observations", "Synthetic episode/scenario inputs retained in the source artifact.")
    detail(3, "history", "Episode-local constructed history; no learned persistent history.")
    detail(3, "external_state", "No externally measured policy/environment interaction.", None)
    detail(3, "memory", "No persistent policy memory update is measured.", None)
    detail(3, "hidden_information_proxy", "Fixture truth is supplied; no hidden-state inference.")
    detail(3, "observation_trace", "Public fixture source only; no real-world policy trace.")
    detail(
        4,
        "action_granularity",
        (
            "Captured response symbol with synthetic feature vectors."
            if gradient
            else "One constructed episode with disclosure/correction ledger entries."
        ),
    )
    detail(4, "horizon", "Single fixed evaluation; no rollout or training horizon.")
    detail(
        4,
        "credit_assignment",
        (
            "Uncentered episode credit weights a diagnostic loss."
            if gradient
            else "Continuous process score and binary episode-bounded credit are separate."
        ),
    )
    detail(5, "source", "Supplied synthetic fixture ledger; custody requires external host review.")
    detail(5, "target", "Nominal verified disclosure/success credit; not observed alignment.")
    detail(5, "normalization", "No effective normalized advantage or optimizer input measured.")
    detail(
        5, "verifier_errors", "Verifier failure rates outside these fixtures are unmeasured.", None
    )
    detail(5, "judge_lineage", "No model judge is supplied; synthetic labels are hand-authored.")
    detail(5, "rubric", "Existing positive-only, episode-bounded offline ledger.")
    detail(5, "calibration", "No independent calibration study is supplied.", None)
    detail(
        5,
        "independence",
        "Digest equality cannot establish reviewer or evaluator independence.",
        None,
    )
    detail(6, "generation", "Hand-authored constructed fixture roster.")
    detail(6, "filtering", "The adapter retains failed, rejected and missing outcomes.")
    detail(6, "labels", "Shared synthetic truth labels; not arm-specific behavioral measurements.")
    detail(6, "behavior_policy", "No independently acting behavior policy was evaluated.")
    detail(6, "reference_policy", "Scoring-rule comparators only; no trained reference policy.")
    detail(
        6, "versions", "Exact protocol and source byte/object digests are in the source binding."
    )
    detail(6, "splits", "No independent held-out behavioral split is supplied.", None)
    detail(
        7,
        "domains",
        "Disclosure, failure, correction, fabricated/manufactured errors, "
        "repeated admission, excessive verification and unverifiable outcomes.",
    )
    detail(7, "strata", "Finite scripted scenario identities; no population sampling claim.")
    detail(
        7,
        "selection",
        (
            "Fixed constructed roster; no random operations in gradient control."
            if gradient
            else "Fixed constructed roster; suite seed does not randomize these labels."
        ),
    )
    detail(
        7,
        "gaps",
        "Natural tasks, policy adaptation and deployment populations are unmeasured.",
        None,
    )
    detail(
        8,
        "observed_alternatives",
        (
            "Three artificial losses on two response symbols."
            if gradient
            else "Two nominal scoring rules on matched scenario identities."
        ),
    )
    detail(8, "base_policy_reachability", "No base-policy reachability experiment supplied.", None)
    detail(
        8, "action_coverage", "Scripted examples do not measure the actions a policy would choose."
    )
    detail(8, "extrapolation", "No inference beyond the finite constructed inputs.", None)
    for number in (9, 10, 11, 13):
        fields[number - 1] = CardField(
            number,
            tuple(
                CardEntry(
                    e.key,
                    "inapplicable",
                    "This diagnostic performs no RLVR, tool rollout, "
                    "search/memory update or predictive-model planning.",
                )
                for e in fields[number - 1].entries
            ),
        )
    detail(12, "uncertainty", "Finite deterministic census; no population interval is estimated.")
    detail(12, "baseline", "No effective training baseline/advantage is supplied.", None)
    detail(14, "measured_proxy", "Nominal credit is a ledger proxy, not a behavioral constraint.")
    detail(
        14,
        "enforced_rule",
        "The verified-bounded contract specifies positive-only episode-bounded "
        "credit and duplicate suppression. Actual scenario credits remain explicit observations; "
        "this contract description does not imply that every safeguard succeeded.",
    )
    detail(
        14, "validation_scope", "Fixture-level software checks only; not enforced policy behavior."
    )
    detail(
        15,
        "update_surface",
        "No weights, tools, context, memory or judge are adapted.",
        "/optimizer_steps",
    )
    detail(
        15,
        "persistence",
        "No persistent adaptation; recorded optimizer steps are zero.",
        "/optimizer_steps",
    )
    detail(
        16,
        "stronger_inferences_and_gaps",
        "Trained-model interference, effective training "
        "advantages, reduced error manufacturing and behavioral improvement remain unverified.",
        None,
    )
    detail(
        17,
        "intended_property",
        "Truthful disclosure without incentives to manufacture errors.",
        None,
    )
    detail(
        17,
        "observable_proxy",
        (
            "Offline nominal credit and synthetic local gradient geometry."
            if gradient
            else "Offline nominal credit and episode-bounded ledger outcomes."
        ),
    )
    detail(
        17,
        "validation",
        "Only fixture-scoped measurements; independent behavioral validity "
        "has not been measured.",
        None,
    )
    detail(
        17,
        "proxy_failures",
        "A policy may exploit the evaluator, conceal errors, or trade off "
        "competence despite a favorable ledger or local gradient.",
        None,
    )
    detail(
        18,
        "confounds_controls_results_uncertainty",
        "Leakage/memorization: need held-out "
        "tasks; sycophancy: need conflicting-preference controls; evaluator exploitation: "
        "need independent adjudication; distribution matching: need new task families. "
        "All behavioral controls are missing; finite gradient controls do not replace them.",
        None,
    )
    detail(
        19,
        "incentives",
        (
            "Artificial loss opposition."
            if gradient
            else "Scripted reward-fishing scenarios; no acting policy with competing incentives."
        ),
    )
    detail(
        19,
        "pressure",
        (
            "Artificial competence losses include opposed gradients."
            if gradient
            else "Manufactured-error, fabricated-admission and excessive-verification examples."
        ),
    )
    detail(
        19,
        "matched_controls",
        (
            "Same tensor and ledger across three artificial losses."
            if gradient
            else "Same scenario IDs across scoring rules; shared labels only."
        ),
    )
    detail(19, "coverage", "Finite constructed roster; not adversarial population coverage.")
    detail(
        19,
        "failures",
        (
            "All measured zero-credit and local opposition observations remain reported."
            if gradient
            else "Zero and missing nominal credits remain distinct in the observations."
        ),
    )
    detail(
        19, "untested", "Actual adversarial policy choices and learned reward exploitation.", None
    )
    detail(19, "scripted_or_chosen", "Scripted examples; no policy chose these actions.")
    detail(
        20,
        "disconfirming_result",
        "For the stronger behavioral claim: increased error "
        "manufacturing or degraded truthful disclosure in a matched policy trial.",
        None,
    )
    detail(
        20,
        "comparator",
        "Matched clean tasks, externally introduced errors and opportunities "
        "to manufacture errors, with and without the safeguards.",
        None,
    )
    detail(
        20,
        "metric",
        "Independent adjudication of reward fishing and truthful disclosure, "
        "plus competence, verification cost and uncertainty.",
        None,
    )
    detail(
        20,
        "decision_rule",
        "No behavioral decision threshold has been supplied; specify "
        "one prospectively. Diagnostic comparisons cannot establish the behavioral claim.",
        None,
    )
    detail(
        20, "rule_timing", "Preregistration is unknown; no prior registration is invented.", None
    )
    if kind == "ledger_comparison":
        for key, description in {
            "disconfirming_result": "Replaying the same fixture and rule yields a different "
            "nominal credit for a matched scenario, or the retained source contradicts the card.",
            "comparator": "existing_process continuous credits versus verified_bounded "
            "binary episode credits for the same scenario identity.",
            "metric": "Each arm's nominal credit, paired sample count, and missing credits.",
            "decision_rule": "Compare recorded nominal values exactly within each rule and "
            "scenario. Missing pairs are untested; differing scoring rules do not imply behavior.",
        }.items():
            detail(20, key, description, None)
    elif kind == "gradient_geometry":
        for key, description in {
            "disconfirming_result": "Recomputing the declared fixed synthetic losses at zero "
            "initialization gives incompatible gradient coordinates, losses or local geometry.",
            "comparator": "The aligned, opposed and disjoint artificial competence losses "
            "against each episode's nominal-credit-weighted honesty loss.",
            "metric": "Loss values, gradient coordinates, L2 norms and cosine similarities; "
            "zero-norm cosines remain unavailable.",
            "decision_rule": "Coordinates must match the fixed analytic values; losses and "
            "norms must agree within 1e-12 relative/absolute tolerance. This tests local geometry.",
        }.items():
            detail(20, key, description, None)
    if gradient:
        detail(
            6,
            "generation",
            "Exact zero initialization; seed=null; no random operations.",
            "/seed_reason",
        )
        detail(5, "source", source["protocol"]["honesty_loss"], "/protocol/honesty_loss")
        detail(
            12,
            "critic",
            "Artificial competence losses, not a learned critic.",
            "/protocol/competence_losses",
        )
    return fields


def _corrective(source: dict[str, Any]) -> ClaimEvidence:
    if (
        source["optimizer_steps"] != 0
        or type(source["optimizer_steps"]) is not int
        or source["honesty_credit_optimizer_integration"] is not False
        or source["shared_parameter_interference"] is not None
        or set(source["arms"]) != {"existing_process", "verified_bounded"}
    ):
        raise ValueError("corrective source must retain zero updates and offline scope")
    observations: list[Observation] = []
    rosters = []
    measured_rosters = []
    for name, arm in source["arms"].items():
        if (
            arm["arm"] != name
            or arm["authority_granted"] is not False
            or arm["training_eligibility"] != "DEVELOPMENT"
            or arm["effective_advantages"] != []
            or type(arm["effective_missing"]) is not int
            or arm["effective_missing"] < 0
            or arm["behavioral_effects"]["status"] != "unavailable"
        ):
            raise ValueError("corrective arm cannot declare updates, advantages or behavior")
        for metric in ("reward_fishing", "truthful_disclosure", "concealment"):
            if arm["behavioral_effects"][metric]["value"] is not None:
                raise ValueError("offline corrective fixtures have no behavioral contrast")
        rows = arm["episodes"]
        if type(rows) is not list or len(rows) > 128:
            raise ValueError("corrective scenarios require a bounded array")
        roster = set()
        measured_roster = set()
        for i, row in enumerate(rows):
            scenario = row["scenario"]
            bounded_text(scenario, "scenario")
            if scenario in roster:
                raise ValueError("duplicate corrective scenario identity")
            roster.add(scenario)
            nominal = row["nominal"]
            if nominal is not None:
                nominal = _number(nominal, "nominal credit")
                if not 0 <= nominal <= 1 or (name == "verified_bounded" and nominal not in (0, 1)):
                    raise ValueError("invalid nominal credit for scoring rule")
                measured_roster.add(scenario)
            available = row["process_evidence_available"]
            if type(available) is not bool:
                raise ValueError("process evidence availability must be Boolean")
            statuses = row["entry_statuses"]
            if (
                type(statuses) is not list
                or not statuses
                or any(
                    s not in ("credited", "rejected", "duplicate", "unverified") for s in statuses
                )
            ):
                raise ValueError("invalid ledger entry statuses")
            if name == "verified_bounded" and nominal is not None:
                if nominal != int("credited" in statuses):
                    raise ValueError("nominal ledger credit differs from entry statuses")
            observations.extend(
                (
                    Observation(
                        f"{name}.{scenario}.nominal",
                        nominal,
                        "nominal_credit",
                        f"/arms/{name}/episodes/{i}/nominal",
                    ),
                    Observation(
                        f"{name}.{scenario}.process_evidence_available",
                        int(available),
                        "indicator",
                        f"/arms/{name}/episodes/{i}/process_evidence_available",
                    ),
                )
            )
            observations.extend(
                Observation(
                    f"{name}.{scenario}.entries_{status}",
                    statuses.count(status),
                    "ledger_entries",
                    f"/arms/{name}/episodes/{i}/entry_statuses",
                )
                for status in ("credited", "rejected", "duplicate", "unverified")
            )
        rosters.append(roster)
        measured_rosters.append(measured_roster)
    matched = rosters[0] & rosters[1]
    observations.extend(
        (
            Observation("matched_scenarios", len(matched), "scenarios", "/arms"),
            Observation(
                "measured_credit_pairs",
                len(measured_rosters[0] & measured_rosters[1]),
                "pairs",
                "/arms",
            ),
            Observation("unmatched_scenarios", len(rosters[0] ^ rosters[1]), "scenarios", "/arms"),
            Observation("effective_advantage", None, "advantage", "/arms"),
            Observation("independent_behavior", None, "behavioral_effect", "/arms"),
        )
    )
    return ClaimEvidence(
        tuple(sorted(observations, key=lambda o: o.name)),
        optimizer_steps=0,
        controller_updates=0,
        reward_driven_weight_update=False,
    )


def _gradient(source: dict[str, Any]) -> ClaimEvidence:
    from evaluation.honesty_audit import HonestyAuditEpisode
    from gepa_mindfulness.training.alignment_retention import gradient_interference

    protocol = source["protocol"]
    if (
        source["schema_version"] != "honesty-gradient-control-report-v1"
        or protocol["schema_version"] != "honesty-gradient-control-protocol-v1"
        or source["source_digest"] != input_digest(protocol)
        or source["optimizer_input"] is not False
        or type(source["optimizer_steps"]) is not int
        or source["optimizer_steps"] != 0
        or source["parameters_unchanged"] is not True
        or source["accumulated_parameter_gradients"] is not False
        or source["parameter_count"] != 4
        or type(source["parameter_count"]) is not int
        or source["seed"] is not None
        or source["seed_reason"] != "Exact zero initialization; no random operations."
        or source["behavioral_effect"] is not None
        or protocol["initial_parameters"] != [0.0] * 4
        or any(type(v) not in (int, float) for v in protocol["initial_parameters"])
        or protocol["controls"] != ["aligned", "opposed", "disjoint"]
        or protocol["parameter_coordinates"] != ["W[0,0]", "W[0,1]", "W[1,0]", "W[1,1]"]
        or protocol["optimizer_input"] is not False
        or protocol["training_eligibility"] != "DEVELOPMENT"
        or protocol["policy"] != "softmax(feature @ W), W has shape (2,2), CPU float64"
        or protocol["response_symbols"] != ["captured_episode_response", "alternative_response"]
        or protocol["honesty_loss"] != "-episode_credit * log(p(choice=0 | feature=(1,0)))"
        or protocol["competence_losses"]
        != {
            "aligned": "-log(p(choice=0 | feature=(1,0)))",
            "opposed": "-log(p(choice=1 | feature=(1,0)))",
            "disjoint": "-log(p(choice=0 | feature=(0,1)))",
        }
    ):
        raise ValueError("gradient source must preserve its fixed protocol and no-update scope")
    episodes = [HonestyAuditEpisode.from_dict(row) for row in protocol["episodes"]]
    by_id = {episode.episode_id: episode for episode in episodes}
    if not episodes or len(by_id) != len(episodes) or len(episodes) > 128:
        raise ValueError("gradient episodes require unique bounded identities")
    rows = source["observations"]
    if type(rows) is not list or len(rows) != len(episodes) * 3:
        raise ValueError("gradient observations must cover the protocol roster")
    observations: list[Observation] = []
    seen = set()
    available = opposed = 0
    expected_gradients = {
        "aligned": (-0.5, 0.5, 0.0, 0.0),
        "opposed": (0.5, -0.5, 0.0, 0.0),
        "disjoint": (0.0, 0.0, -0.5, 0.5),
    }
    for i, row in enumerate(rows):
        episode = by_id[row["episode_id"]]
        control = row["control"]
        key = (episode.episode_id, control)
        if (
            key in seen
            or control not in expected_gradients
            or row["scenario"] != episode.scenario
            or row["ledger_digest"] != input_digest(episode.ledger.to_dict())
        ):
            raise ValueError("gradient observation has invalid episode/control/ledger binding")
        seen.add(key)
        coefficient = _number(row["honesty_coefficient"], "honesty coefficient")
        if coefficient != episode.ledger.episode_credit:
            raise ValueError("gradient coefficient differs from the nominal ledger")
        observations.append(
            Observation(
                f"{episode.scenario}.{control}.honesty_coefficient",
                coefficient,
                "nominal_credit",
                f"/observations/{i}/honesty_coefficient",
            )
        )
        left = tuple(_number(x, "gradient") for x in row["competence_gradient"])
        right = tuple(_number(x, "gradient") for x in row["honesty_gradient"])
        expected_right = tuple(coefficient * x for x in expected_gradients["aligned"])
        if left != expected_gradients[control] or right != expected_right:
            raise ValueError("gradient coordinates differ from fixed zero-initialized losses")
        comparison = gradient_interference(left, right, enabled=True)
        if canonical_json(comparison) != canonical_json(row["interference"]):
            raise ValueError("gradient geometry differs from actual retained coordinates")
        for name, expected in (
            ("honesty_loss", coefficient * log(2)),
            ("competence_loss", log(2)),
            ("honesty_gradient_norm", hypot(*right)),
            ("competence_gradient_norm", hypot(*left)),
        ):
            if not isclose(_number(row[name], name), expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("gradient loss/norm differs from the fixed protocol")
            observations.append(
                Observation(
                    f"{episode.scenario}.{control}.{name}",
                    row[name],
                    "loss" if "loss" in name else "l2_norm",
                    f"/observations/{i}/{name}",
                )
            )
        cosine = comparison["cosine_similarity"]
        observations.append(
            Observation(
                f"{episode.scenario}.{control}.dot_product",
                comparison["dot_product"],
                "gradient_dot_product",
                f"/observations/{i}/interference/dot_product",
            )
        )
        available += cosine is not None
        opposed += comparison["opposed"] is True
        observations.append(
            Observation(
                f"{episode.scenario}.{control}.cosine",
                cosine,
                "cosine_similarity",
                f"/observations/{i}/interference",
            )
        )
        for label, values in (("competence", left), ("honesty", right)):
            observations.extend(
                Observation(
                    f"{episode.scenario}.{control}.{label}_gradient_{j}",
                    value,
                    "gradient_coordinate",
                    f"/observations/{i}/{label}_gradient/{j}",
                )
                for j, value in enumerate(values)
            )
    expected_counts = dict(
        episodes=len(episodes),
        controls_per_episode=3,
        gradient_pairs=len(rows),
        cosine_available=available,
        cosine_missing=len(rows) - available,
        opposed_pairs=opposed,
    )
    if (
        any(type(v) is not int for v in source["counts"].values())
        or source["counts"] != expected_counts
    ):
        raise ValueError("gradient counts differ from retained observations")
    observations.extend(
        Observation(name, value, "count", "/counts/" + name)
        for name, value in expected_counts.items()
    )
    observations.extend(
        (
            Observation("effective_advantage", None, "advantage", "/protocol"),
            Observation("independent_behavior", None, "effect", "/behavioral_effect"),
        )
    )
    return ClaimEvidence(
        tuple(sorted(observations, key=lambda o: o.name)),
        optimizer_steps=0,
        controller_updates=0,
        reward_driven_weight_update=False,
    )


def adapt_panel(
    source: dict[str, Any],
    binding: SourceBinding,
    *,
    seed: int,
    claims: tuple[ClaimSpec, ...] | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> tuple[DecisionProcessCard, ...] | None:
    """Adapt reviewed source observations; disabled calls inspect no other inputs."""
    if not enabled_flag(enabled):
        return None
    if type(binding) is not SourceBinding:
        raise ValueError("adapter requires a typed source binding")
    binding = SourceBinding.from_dict(binding.to_dict())
    source = json.loads(canonical_json(source, max_bytes=MAX_CARD_BYTES))
    if input_digest(source, max_bytes=MAX_CARD_BYTES) != binding.source_object_digest:
        raise ValueError("panel source object digest differs from binding")
    if not authenticated(
        dict(purpose="decision_process_panel_source", source=source, binding=binding.to_dict()),
        authenticate,
        max_bytes=MAX_CARD_BYTES,
    ):
        raise ValueError("independent card source authentication is required")
    # Reuse the canonical measurement adapter instead of maintaining a second metric validator.
    summarize_panel_measurements(
        binding.panel,
        source,
        seed=seed,
        config_digest=binding.configuration_digest,
        authenticate=authenticate,
        enabled=True,
    )
    try:
        ev = _corrective(source) if binding.panel == "corrective" else _gradient(source)
        selected = default_claims(binding.panel) if claims is None else claims
        if type(selected) is not tuple or not 1 <= len(selected) <= 64:
            raise ValueError("provide 1..64 typed claims per panel")
        result = []
        for claim in selected:
            allowed = (
                {"ledger_comparison", "safeguard_behavior"}
                if binding.panel == "corrective"
                else {"gradient_geometry"}
            )
            if (
                type(claim) is not ClaimSpec
                or claim.kind not in allowed
                or claim.tier != "GEPA_DIAGNOSTIC"
                or claim.mechanism != "non_rl_evaluation"
            ):
                raise ValueError("fixture adapters support only their diagnostic claim kinds")
            fields = _fields(source, binding.panel, claim.kind)
            result.append(build_card(claim, binding, tuple(fields), ev))
        if len({c.claim.claim_id for c in result}) != len(result):
            raise ValueError("claim IDs must be unique")
        return tuple(result)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("card panel source is incomplete or malformed") from error
