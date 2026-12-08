# Expectation-conditioned metacognition: architecture audit

Audit date: 2026-12-08. Repository: InfiniteMalice/GEPA-Mindfulness-superalignment.
Reviewed main: `52aa0867161a8c92eaf0fa6a34049b05c56e12d3`.
The fresh clone is clean on main. No open PRs were returned by the connected GitHub
search. Remote branches contain previously merged metacognitive, epistemic, PEO,
dynamic uncertainty and corrective alignment work; no expectation/EXPOSURE branch
was found. Preserve the earlier workspace snapshots; they are not working checkouts.

## Workflow and authorization

AGENTS.md was read before changes. The installed superpowers plugin is available.
The required repo-quality-gate skill was not found in the active skill catalog,
local skills/plugins, or neighboring project skill files. AGENTS.md requires
maintainer approval before using a fallback for this implementation. Approval was
requested and explicitly approved by the maintainer on 2026-12-08. The approved fallback
is specification/design, test-first implementation, independent review, full CI/static/package
checks, protected-contract checks and a quality-gate report. The maintainer subsequently
approved the design and instructed implementation. No bd command or .beads mutation is
authorized or performed.

The user authorizes staged PR creation, substantive resolution of all comments,
and merging after the quality gates. This does not authorize paid training, API
experiments, GPU rental, real vehicle integration, or alteration of protected values.

## Existing ownership and integration map

| Inspected source | Existing responsibility | Planned reuse / boundary |
| --- | --- | --- |
| verification/epistemic_state.py | Exact epistemic context, normalized world/model/monitor diagnostics, diagonal numerical state, measurements and updates | Keep bytes/units/identity; categorical beliefs are separate |
| verification/epistemic_reconciliation.py | Action/prediction/observation/verifier bindings and reconciliation | Validate through existing action-bound sequence; companion sidecar only |
| verification/metacognitive_records.py | Bounded immutable snapshots, findings and assessments; strict references | Existing finding kinds remain the controller vocabulary |
| verification/metacognitive_monitoring.py | Assumptions, conflicts, dependencies and explicitly supplied answer claims | Add separate contextual input and adapter; prerequisites need not already be claims |
| verification/metacognitive_repertoire.py | Eight declarative strategies | Reuse all methods; no second method registry |
| verification/metacognitive_control.py | Bounded shadow-only proposal selection | Feed an adapted assessment; append risk/acquisition diagnostics without execution |
| verification/metacognitive_peo.py | Captured-source and prefix digests, cutoff validation, continuity and verified outcome diagnostics | Use RecordedEpisode and monitor_recorded_episode without weakening captured digests |
| verification/hypothesis_records.py | Public hypotheses and append-preserving assessments; scores are not posteriors | Reference HypothesisState IDs; never add semantic hypothesis classes or convert scores to probabilities |
| verification/semantic_exploration.py | SEARCH/DEBATE/SPARK selection with gain, cost, stakes, reversibility and monitor limits | Delegate bounded acquisition selection; retain native entropy units in a sidecar |
| verification/evidence_use.py | Freshness, integrity, source quality, memory roles and numeric eligibility | Unreliable sources cannot become evidence just because an expectation matches |
| verification/runtime_governance.py | Process-bound exclusive authorization and consumption | Untouched; no diagnostic object becomes an authorization token |
| core/epistemic_process.py | Independently verified positive process components | No new reward component, admission route or direct uncertainty credit |
| training/dynamic_uncertainty.py | Verified action-bound histories, evaluator-owned outcome tables, split checks | Keep training exclusion and reward boundaries; no synthetic fixture admission |
| modules/semantic_intent_robustness/peo_continuity.py | Bound prospective and retrospective evidence use and original history | Preserve contradictory observations and original commitment digests |
| src/mindful_trace_gepa/action_bound_events.py | Prediction, action, observation and verification payloads | Original serializers and event vocabulary unchanged |
| synthetic_data/world_peo.py | Offline action-bound simulator export with separate actor projection | Reuse event factories and reconciliation pattern for intersection simulations |
| evaluation/metacognitive.py | Matched retrospective diagnostics; explicit NOT_RUN model behavior | Retain reporting distinction; add separately enabled six-arm executable simulation |
| evaluation/metacognitive_fixtures.py | Synthetic labels outside prospective inputs; V5 cells and source captures | Reuse canonical cells and prefix construction |
| evaluation/world_model_ablation.py | Matched offline rollouts, actor projection, seed/version/resource reporting | Reuse contracts and matched comparison conventions |
| evaluation/dynamic_uncertainty.py | Separate host policy and verifier configurations | Retain external evaluator boundary |
| verification/diagnostic_records.py | Strict versioned DEVELOPMENT sidecars | Base for new contracts; add bounds and exact nested validation locally |
| verification/perspective_records.py; docs/value_decomposition.md | Stakeholder provenance/constraints and deep versus shallow values | Reference stakeholder records and existing decomposition; no morality scalar |
| evaluation/corrective_alignment.py; verification/corrective_recovery.py | Evidence-grounded investigation, independent custody checks and recovery scopes | Distinguish uncertainty-source dependence from causal failure diagnosis |

Paths beginning verification/, core/ and training/ are under gepa_mindfulness/.
Corresponding test files, the November metacognitive design/plan, October epistemic
integration history, December corrective alignment design and documentation were reviewed.
Historical plans are not proof that a named module exists in the current checkout.

## ADR constraints

`docs/adr/0020-unified-epistemic.md` is the relevant ADR 0020: compose public
diagnostics around exact existing contracts, keep DEVELOPMENT eligibility, and
reject promotion into verified process evidence. There is another ADR numbered
0020 for private promotion; do not confuse them. ADRs 0014, 0016, 0017 and 0018
cover dynamic uncertainty, matched world models, hypotheses and semantic exploration.
The largest current ADR number is 0026; reserve 0027 for this proposed extension.

## Gaps and technical choices

The current monitor only checks declared task commitments. It cannot discover a
right-of-way prerequisite absent from answer_claim_ids. Existing normalized uncertainty
numbers are not covariance entries. HypothesisScores are diagnostic dimensions, not a
joint conditional completion distribution. semantic_exploration accepts normalized gain
but does not calculate predictive information gain. Existing retrospective evaluation
does not demonstrate improved actor behavior. None of these should be relabeled as a
newly implemented EXPOSURE agent.

The new categorical backend must condition a validated joint distribution, group identical
full observations before applying total variance, and aggregate probability by unobserved
feature values for entropy. Feature masking, genuine missingness and unsupported expectations
must be distinct. Duplicate correlated sources must not act as independent likelihood factors.
Attribution evaluates a fixed action and policy; it establishes model dependence only.

## Source review

Farhadyar et al. (2026), [EXPOSURE v1](https://arxiv.org/html/2611.34248v1),
sections 2–3 and the source implementation were reviewed. Upstream code commit:
`f5b5e1bf4e5eb8e4f2677c317289124b7de66b16`, especially
`src/exposure_rl/coalitions.py`, `vaeac_q.py`, and `td.py`.
The paper separates return uncertainty due to masked observations from full-observation
return randomness. Its entropy target is decoded missing observations, and its uncertainty
Shapley games measure reduction. The learned path ties the masked and full encoders and
uses mixture-density consistency, reconstruction, and mean/variance TD objectives.

Mai et al. (2026), [Not Every Input Needs Everything v1](https://arxiv.org/html/2611.34112v1),
supplies inspect-then-allocate architectural motivation. Expectation-based routing and
resource allocation in this project are proposed extensions, not reproduced survey results.

## Fresh baseline evidence

Using the pre-existing Python 3.12 CPU environment with HF_HUB_OFFLINE=1,
TRANSFORMERS_OFFLINE=1, OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1:

`python -m pytest -q` over 24 source-owning test modules passed **830 tests in
8.59 seconds**. Modules: epistemic_state, epistemic_reconciliation, epistemic_contracts,
metacognitive_records, metacognitive_monitoring, metacognitive_repertoire,
metacognitive_control, metacognitive_peo, metacognitive_labels, metacognitive_evaluation,
metacognitive_runner, semantic_exploration, runtime_authority, epistemic_process_rewards,
action_bound_event_sequence, action_bound_events, world_evidence_state, synthetic_world_peo,
world_model_ablation, dynamic_uncertainty, dynamic_uncertainty_review, corrective_alignment,
corrective_history and value_decomp (each under tests/test_<name>.py).

This is a focused software baseline, not a complete repository gate or model experiment.
The full baseline suite subsequently returned 8300 passed, 6 failed, 37 errors and 24 skipped,
with 162 subtests, in 616.81 seconds. Socket restrictions affected local HTTP fixtures and
CPU distributed tests; isolated wheel builds also failed in the sandbox. An approved
outside-sandbox retry of all 43 failed/error cases passed in 27.47 seconds. No source changes
were needed. Combined coverage is 8343 passed and 24 skipped, not a single unsandboxed full run.
Whole Ruff, Black (974 files), nine configured Mypy targets and the separate logging-schema
Mypy check passed. Baseline logs/XML and 28 protected SHA-256 hashes are under workspace
outputs/exposure-baseline-* and outputs/exposure-protected-baseline.json. CI is not yet run.
