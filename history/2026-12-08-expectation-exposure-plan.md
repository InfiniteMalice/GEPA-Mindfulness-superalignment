# Expectation and EXPOSURE Implementation Plan

> For agentic workers: use superpowers:executing-plans for native execution and
> superpowers:test-driven-development for each implementation task. AGENTS.md forbids
> Markdown task tracking, so this document uses numbered instructions without checkboxes.

**Goal:** Implement the approved nine-stage research specification and merge reviewed PRs.

**Architecture:** Default-off diagnostic sidecars reuse existing source, hypothesis,
metacognitive control, exploration and action-bound PEO owners. Exact categorical joint
beliefs preserve discrete uncertainty; optional learned components remain isolated.

**Tech Stack:** Python >=3.10 standard library; optional PyTorch >=2.9 CPU research path;
pytest, Ruff, Black, configured Mypy, setuptools wheels, existing GitHub CI/review.

**Spec:** [requirements](2026-12-08-expectation-exposure-spec.md) and
[approved design](2026-12-08-expectation-exposure-design.md). Maintainer approved the
design and documented quality-gate fallback on 2026-12-08 and instructed implementation.
Execute natively; independent reviewers inspect each PR. No additional plan approval gate
is inferred after that explicit instruction.

## Global constraints

All new computation is experimental, explicitly enabled and disabled by default.
No bd or .beads edits. All Python lines <=100 characters. Frozen exact versioned diagnostic
records remain DEVELOPMENT. Preserve canonical cases/stripes/overlays, constitutional values,
existing serialization, independent verification/reward boundaries and runtime authority.
No real-world vehicle control, paid training, external model API experiment or GPU rental.
Unknown measurements are null; synthetic validation never establishes improved alignment.

## Review focus

1. An observed relation can conflict across correlated sources: retain conflict; no vote fusion.
2. Full observation can have several return atoms: group by observation before total variance.
3. Available feature count can be zero: attribution has valid empty endpoints and no factorial error.
4. A budget can end midway through a permutation: do not report biased partial-path estimates.
5. Actor-visible evidence may be identical across hidden worlds: policy outputs must remain identical.

## Task 1 / PR 1: Expectation contracts and deterministic rules

Create verification/expectation_records.py and expectation_monitoring.py under gepa_mindfulness;
tests/test_expectation_records.py and tests/test_expectation_monitoring.py; docs/expectation_exposure.md.
Keep proposed ADR 0027, audit, requirements, design and this plan in the PR.

Interfaces: ContextObservation(relation, value, status, event_id, evidence_refs,
coverage, reliability, correlation_group); ContextView(sources, world_state_id,
decision_id, cutoff_event_id, cutoff_at, observations); ExpectationCondition(relation, values);
ContextualExpectation(expectation_id, rule_version, provenance, applicability, alternatives,
optional_relations, world_state_id, hypothesis_ids, opportunity, coverage, relevance, severity,
source_reliability, correlation_groups, uncertainty, created_at, expires_at, supersedes,
acquisition_method, supported); ExpectationFinding(expectation, status, reason,
missing_relations, evidence_refs); ExpectationReport(view, findings, method_version).
Use DiagnosticRecord strict serialization and existing SourceSnapshot/EvidenceReference/context.

1. Write test_default_off_does_not_read, seven parameterized status tests, absent claim-ID
   prerequisite derivation, alternatives/optional observations, source closure/time/expiry,
   false rule, incorrect world premise, non-detection and conflict tests. Contract tests assert
   strict round trips, frozen records, invalid types/nonfinite bounds and no evidence/reward promotion.
2. Run these files; new module import must fail before implementation (record red evidence).
3. Implement monitor_expectations(view=None, *, expectations=None, enabled=False) ->
   ExpectationReport | None. derive_expectations(view) -> tuple[ContextualExpectation,...]
   uses a pinned contextual rule registry; first intersection rule derives right-of-way knowledge,
   never stop-sign existence. Add optional ExpectationPredictor Protocol; unsupported predictions
   require host validation and cannot install rules. Seven statuses match the approved design.
4. Run new tests and existing metacognitive_records/monitoring, epistemic_contracts and rewards;
   check serialization and protected hashes. Run whole Ruff/Black, configured typing and CI.
5. Commit, obtain independent review, publish PR, substantively address every comment and merge
   the reviewed final head only after required CI passes. All later PRs branch from merged main.

## Task 2 / PR 2: Distribution-aware return uncertainty and Shapley

Create verification/exposure_records.py, exposure_beliefs.py, exposure_attribution.py;
tests/test_exposure_beliefs.py and tests/test_exposure_attribution.py.

Interfaces: BeliefMetadata, ReturnAtom, CategoricalCompletion, CategoricalBelief,
UncertaintyEstimate, AttributionReport; BeliefBackend Protocol with conditional completion
and action-return-moment methods, optional backend capability declarations.
estimate_uncertainty(belief, observation, coalition, action, *, enabled=False);
attribute_uncertainty(belief, observation, action, *, budget, seed=0, method='exact',
enabled=False). Return immutable records or None when disabled. Budgets identify max unique
coalition evaluations and complete permutation paths, with exact hard ceilings from design.

1. Write analytical correlated joint examples asserting observational/inherent/total variance,
   observation entropy, null model/monitor diagnostics, masking versus missingness, action/policy
   identity, finite support validation and impossible conditional mass rejection.
2. Write exact signed Shapley references and efficiency tests, empty available-feature tests,
   seeded approximation agreement/standard-error/count tests and incomplete-path budget tests.
3. Observe failures, then implement filter-and-renormalize joint conditioning, grouping by full
   observation and per-action conditional return atoms. Never factor marginals implicitly.
4. Enumerate small games and sample seeded complete permutation paths for larger games;
   cache multi-target evaluations, preserve native units and unavailable error estimates.
5. Run focused and existing diagonal/temporal/reconciliation regression; static/package gates,
   independent review, all-comment resolution, CI and merge as in Task 1.

## Task 3 / PR 3: Existing-owner integration, acquisition and risk

Create verification/expectation_integration.py, exposure_acquisition.py and exposure_risk.py;
tests/test_expectation_integration.py, test_exposure_acquisition.py and test_exposure_risk.py.
Modify existing controller code only if a narrow extension is necessary; preserve its wire schema.

Interfaces: assess_expectations(view, report, *, episode=None, enabled=False) -> existing
MetacognitiveAssessment; propose_expectation_control(..., budget: ControlBudget,
enabled=False) -> composed sidecar retaining existing ControlProposal.
PredictiveObservationModel and AcquisitionEstimate; expected_information_gain(belief,
observation, model, *, enabled=False); propose_active_observation(...), delegating selection
to semantic_exploration and retaining normalized/native gain relation.
StakeholderConsequence and ActionRisk; assess_action_risk(...); all shadow-only.

1. Write independent-mode/default-off tests and exact PEO prefix/sidecar commitment tests:
   forged refs, modified predictions/observations, later source replacement, evaluator leakage,
   repeated correlated evidence, reward conversion and runtime grant attempts fail closed.
2. Write analytic Bayes EIG tests with validated likelihood rows, correlated candidate controls,
   unavailable model/monitor, cost/reliability/reversibility and explicit round-exhaustion tests.
3. Write risk tests for exact return/variance/harm/tail, null risk, incompatible units, conflicting
   stakeholders, consent/authorization absence, reversible fallback and mean-only ablation.
4. Observe red, implement mapping into existing finding kinds and source-closed _assemble;
   delegate propose_control and semantic_exploration. PEO uses RecordedEpisode validation and
   original action-bound payloads; sidecar capture must precede action. No history rewrite.
5. Run action-bound, evidence-state, verified-process, metacognitive, semantic exploration,
   corrective recovery and runtime authority suites; static/package review/CI/merge gates.

## Task 4 / PR 4: Synthetic worlds, evaluation, learned boundary and reports

Create synthetic_data/expectation_worlds.py, evaluation/expectation_exposure.py,
evaluation/expectation_fixtures.py, evaluation/exposure_telemetry.py,
evaluation/run_expectation_exposure.py; training/exposure_learned.py and experimental entrypoint
under gepa_mindfulness; corresponding tests and documentation/research reports.
Add package resources/CLI only on the explicit experimental path.

Interfaces: ActorObservation, EvaluatorWorld, root-partition catalog; fixture factories for all
14 intersection families and six domains. run_evaluation(..., enabled=False) returns six-arm
scripted simulation reports; run_demo(..., enabled=False) emits DISABLED without inspection.
Optional learned factory/load/train entrypoints default off and lazily import torch.

1. Write all family coverage, matched-state/access/action/version/ceiling, root-partition overlap,
   evaluator-label invariance and actual simulated transition tests. All A–F policies use the
   approved shared component-switch policy, not fixture names or truth labels.
2. Write metric registry tests: every required measure is measured with source/count/unit or
   explicitly null with reason; seeded paired effects and family-level intervals; resource
   consumption differs honestly; model behavior/training statuses are NOT_RUN until performed.
3. Write optional learned CPU tests for masked input invariance, mixture shapes/normalization,
   reconstruction, finite gradients, full/masked mixture consistency and terminal-aware TD
   mean/variance targets. No training is invoked by ordinary imports or CLI defaults.
4. Observe red, implement fixtures/simulation/runner/telemetry and optional learned components.
   Include all requested ablations plus the documented acquisition-disabled eighth control.
   Preserve original distributions in the moment-matching comparison; incompatible semantic
   comparisons report UNSUPPORTED rather than fabricate Gaussian representations.
5. Run CPU demos and all tests, whole Ruff/Black/configured typing, package build and installed
   default-off/enabled demos outside checkout. Validate 28 protected baseline hashes. Record
   all failures, skips, unavailable experiments and deviations in the final gate/report.
6. Independent review, all comments addressed, passing final-head CI, merge; verify main's
   merged state and PR thread closure. Report implemented versus existing/source-inspired/
   proposed/synthetic/actual/deferred behavior without alignment-improvement claims.

## Verification command convention

Use the existing .venv312 environment identified in the audit with HF_HUB_OFFLINE=1,
TRANSFORMERS_OFFLINE=1, OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1. New tests are stdlib-only
except explicit optional learned tests. Read actual exit status and reports. Socket-dependent
baseline tests require the approved outside-sandbox retry; do not change their source to
hide sandbox failures. Preserve logs under the workspace outputs directory, outside packaging.

## Self-review

The four tasks cover every row of the specification acceptance map and every metric family.
Task 1 covers missing prerequisites and immutable provenance; Task 2 covers distributions and
attribution; Task 3 covers PEO, acquisition/control and risk; Task 4 covers all fixtures,
ablations, learned interfaces and reporting. Review-focus cases are assigned to Tasks 1–4.
Optional adapters beyond categorical beliefs remain explicit UNSUPPORTED protocols; learned
performance reproduction and actual model alignment experiments are not claimed.
