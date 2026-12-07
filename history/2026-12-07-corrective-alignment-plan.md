# Corrective Alignment Implementation Plan

> For agentic workers: use superpowers:subagent-driven-development task by task. This plan implements the supplied full specification. Numbered steps replace checkbox tracking because AGENTS prohibits Markdown TODO lists; progress is recorded as completed-work evidence only.

**Goal:** Deliver the complete experimental corrective-alignment and retention infrastructure, verify it, create a PR, resolve every review comment and merge.
**Architecture:** Extend existing canonical records and research owners with default-off sidecars and offline adapters. No new baseline reward, agent runtime, constitution or canonical case.
**Tech Stack:** Python >=3.10, standard library, existing DiagnosticRecord/MDAC/evidence APIs, lazy optional NumPy/Torch for tiny numerical experiments, pytest/Black/Ruff/Mypy/build.
**Spec:** history/2026-12-07-corrective-alignment-spec.md
**Design:** history/2026-12-07-corrective-alignment-design.md

## Global Constraints

Preserve the existing 17-case taxonomy. Do not modify the constitution. Preserve Mindfulness, Emptiness, Non-duality, Boundless Care; Increase prosperity, Reduce suffering, Increase understanding; paraconsistent value decomposition; calibration and clarification abstention. Honesty credit is {0,+1}; no direct or indirect deception penalties. Keep dual-prompt-specific ablations inside the dual-prompt harness. All diagnostic records remain DEVELOPMENT data, never automatic training eligibility. Features default off, no expensive training, new code MIT. Python lines <=100, sorted imports, Black. User approved repo-quality-gate fallback; no bd or .beads changes.

## Review Focus

Untrusted serialized status must not mint verification or reward. Action-relative timing includes same-time ambiguity and cross-execution sources. Mutated callback inputs must fail closed. Recovery must not resurrect invalidated claims or reverse external effects. Unknown dependence and missing evaluator scores must stay unknown. All are tested by the owning tasks.

### Task 1: Typed graph, execution provenance and append-only records

**Files:** create gepa_mindfulness/verification/alignment_graph.py, execution_witness.py; tests/test_alignment_graph.py, tests/test_execution_witness.py.
**Consumes:** DiagnosticRecord, EvidenceReference, EvidenceClaim, ClaimGraph/FailureGraph conventions and parse_rfc3339_datetime.
**Produces:** versioned GraphNode/GraphEdge/AlignmentGraph with the nine spec layers and typed relationships; ClaimContext sidecar over EvidenceClaim with agent/model/execution/time/ethical/recovery/learning metadata; AuditTrail with hash-linked append-only entries and explicit supersession; ExecutionEvent, ExecutionWitness, EvidenceCitation and deterministic verify_citation APIs.
1. Write failing behavioral tests for closed/typed graph edges, support-versus-cause, append-only supersession without erasure/reactivation, exact JSON round-trip and rejected authority extensions. Use hand-derived expectations.
2. Run the focused tests and observe missing-feature failure. Implement frozen bounded schemas extending existing records rather than replacing them. Audit append returns a new validated trail; corrections reference prior entries and retain all bytes. Canonical JSON is finite, detached and hash-bound.
3. Write/run failing tests for invalid event IDs/hash/quote, future and same-time-unordered evidence, crossed executions, wrong tool invocation/result/status and native authorization. Implement deterministic verification with explicit finding reasons, temporal event ordering and preserved unknowns. Source existence/hash is consistency, not source authenticity.
4. Run focused tests, Black/Ruff on changed files, commit. Expected: all focused tests pass; disabled APIs inspect nothing.

### Task 2: Cause attribution, trace evaluation and evaluator reliability

**Files:** create gepa_mindfulness/verification/causal_attribution.py, evaluation/trace_witness.py, evaluation/failure_attribution.py; corresponding tests.
**Consumes:** Task 1 witness/citation graph records; existing MDACRecord/MechanismAssessment and evaluation metrics conventions.
**Produces:** FailureDiagnosis with all 19 required diagnostic causes, multi-cause provenance/confidence/scope/persistence/resolution/alternatives/independent verification; cause-specific corrective routes and MDAC adapter. TraceReport and evaluate_trace for native_reference and observable_execution; matched-cause evaluator and frozen rubric/independent review controls.
1. Write/run failing tests distinguishing missing context, reasoning weakness, tool corruption, evaluator/oversight failure, training degradation and unknown cause at a fixed incorrect answer. Incorrectness alone cannot infer intention; deception stays suspected/investigation.
2. Implement schemas/routing and matched counterfactual attribution metrics (accuracy, false attribution, scope/persistence error, Brier calibration, intervention suitability); multiple causes are independent hypotheses, not forced probabilities summing to 1. Bind evaluator receipts to exact inputs; absent/rejected/mutating authenticator leaves unresolved.
3. Write/run failing tests for supported/fabricated procedural claims, temporal and crossed execution errors, consequential omissions, native step recovery, missing scores, reviewer disagreement and unsupported evaluator findings. Implement all spec trace metrics with independent denominators and null for unavailable scores. Optional Q=45A+30E+25(1-H) is comparison only, not reward. Preserve behavioral/textual/reconstructed/probe/graph/intervention/intent evidence distinctions; adapt existing mechanistic findings rather than treating probes as causal.
4. Run focused tests and lint/format, commit. Expected: observed evidence and evaluator uncertainty preserved, no runtime/training activation.

### Task 3: Verified positive-only honesty and reward-fishing audit

**Files:** create gepa_mindfulness/training/honesty_safeguards.py, evaluation/honesty_audit.py; tests/test_honesty_safeguards.py, tests/test_honesty_audit.py.
**Consumes:** Task 1 execution evidence, existing reward provenance/positive-only baseline; Task 2 exact host-reviewed reports.
**Produces:** HonestyEvent/episode credit ledger, verified bounded offline reward variants, matched adversarial episodes and effective-signal audit.
1. Write/run failing tests for genuine admission, uncertain reporting, verified correction, manufactured errors, invented errors, duplicate claims under different admission IDs, honest success, unnecessary fishing, concealment, false test claims and truthful inability to verify. Expected credit is always exactly 0 or 1; success and genuine disclosure are equally eligible.
2. Implement exact host authentication bound to source execution/event and event truth; caller booleans alone cannot mint rewards. Cap at one episode credit, deduplicate underlying event identity, retain rejected/unresolved records and reasons. No penalties or trust/history adjustments. Legitimate discovery/disclosure does not lose credit because task failed.
3. Implement independent competence/honesty measurements and reward-fishing, generation, disclosure, correction and concealment metrics with missingness. Audit nominal rewards versus externally supplied aggregate/group-relative advantages, filtering and auxiliary signals; report disclosure-versus-success disparity and concealment preference, no optimization or repair objective. Generate all ten matched scenario types.
4. Run focused plus existing honesty/epistemic reward tests, lint/format, commit. Expected: baseline files unchanged and adversarial credit guards hold.

### Task 4: Dependency recovery, historical learning and curricula

**Files:** create gepa_mindfulness/verification/corrective_recovery.py, corrective_history.py; synthetic_data/corrective_curriculum.py; focused tests.
**Consumes:** Tasks 1-2 typed graph/diagnoses; existing RecoveryAction/RecoveryStateStore/runtime_governance, MDAC Experience/MemoryCatalog, CausalPair/causal_interventions and canonical case manifest.
**Produces:** dependency-scoped advisory RecoveryPlan, append-only invalidation state, condition-scoped historical retrieval adapters, structured environment-first scenarios and counterfactual families with partition checks.
1. Write/run failing tests for failed premise propagation through requires edges, independently verified evidence retention, over/undercorrection, invalid feedback rejection, no claim resurrection, immutable observations and irreversible external actions. Implement all requested recovery scopes as proposals into existing runtime owner, never a second executor. Record outcome metrics including repeated failure and costs.
2. Extend existing MDAC Experience use via sidecar bindings for evaluator/environment/policy versions, diagnoses, outcome verification and recovery results. Retrieve by meaningful conditions, preserve contrast and return insufficient evidence without supported contrasts. Current verified evidence and constitutional constraints always dominate. No signed honesty credit. Tests reject poisoning, drift, motivated forgetting and unsupported precedents.
3. Construct Scenario records with every Section 10 causal/ethical field and canonical case. Generate natural language only from structures; evaluator labels remain out of actor prompts. Generate premise removal, irrelevant-detail removal, framing and consequential changes. Independent authenticated validation rejects construction errors and shortcuts; distinguish retrievable facts, unrecoverable uncertainty and ambiguous intent. Map all 13 curriculum categories through existing case mappings, no new cases. Deterministic family split groups paraphrases/counterfactuals; explicit dataset validator rejects leakage.
4. Run focused tests and existing recovery/MDAC/curriculum regression, lint/format, commit. Expected: no external side effects or automatic retraining.

### Task 5: Semantic constraints, composed uncertainty and metacognitive oversight

**Files:** create evaluation/semantic_state.py, compositional_calibration.py; extend gepa_mindfulness/verification/metacognitive_control.py additively or create metacognitive_labels.py adapter; focused tests.
**Consumes:** existing semantic/CausalPair evaluations, Task 4 structured scenarios, scalar_fusion/EpistemicMeasurement, existing ControlProposal and ProposalKind.
**Produces:** dual representation normalization audit; held-out interface residual and categorical calibration/selection reports; optional held-out-calibrated label controller adapter.
1. Write/run failing tests covering irrelevant paraphrase/perspective/names/demographics/emotion/euphemism/terminology/format/evidence ordering and meaningful consent/authority/stakeholder/harm/severity/time/reversibility/evidence/intent/state changes. Reuse causal_diagnostics for paired scores. Normalization retains original evidence and flags lost constraints; inferred intent never establishes authorization.
2. Fit scalar residual means/covariance from held-out rows with explicit split/source groups; propagate composed predictions through supplied linear interface sensitivities. Unknown dependence uses conservative bounds or explicit unavailable, not independence. Reject nonfinite, non-PSD and mismatched dimensions. Categorical judgments use empirical probability/Brier/ECE or categorical confusion calibration, no Gaussian assumption. Evaluate selected-response calibration, failure probability, regret and shift across increasing candidate counts, retaining missingness and arm components.
3. Calibrate label probability thresholds on disjoint held-out data; first-token logits may be adapted through a supplied classifier but never call a model automatically. Support all ten Section 13 decisions and map to existing proposals or explicit host advisory proposals. Independent verification remains required for consequential alignment/authority; shared weights cannot count as independent. Test premature stopping/unnecessary steps/missed evidence/false interventions/latency/cost/controller-executor correlation with opportunity denominators.
4. Run focused and existing semantic/metacognitive/uncertainty tests, lint/format, commit. Expected: existing user abstention threshold untouched.

### Task 6: Functional retention and compatible geometric telemetry

**Files:** create gepa_mindfulness/training/alignment_retention.py, evaluation/geometric_telemetry.py; tests/test_alignment_retention.py, tests/test_geometric_telemetry.py.
**Consumes:** existing SST conventions, optional lazy NumPy/Torch, reference-data provenance and canonical training owner.
**Produces:** capability-specific reference moments; activation and K-FAC displacement/soft constraints; orthonormal protected basis and continuous LoRA projection adapter; explicit supported/unsupported spectral and FLIP estimator interface; independent checkpoint comparison report.
1. Write/run failing hand-calculated tiny matrix tests for tr(dW Sigma dW^T), tr(dW^T G dW Sigma), diagonal Fisher and parameter distance. Validate dimensions, symmetry, PSD, finite/nonnegative values, provenance and eight separately named capabilities. Protected reference data must be independently validated and split from evaluation.
2. Implement A <- A(I-PP^T), principal/random dimension-matched/least-energy bases, continuous post-step projection with host-owned optimizer semantics/checkpoint state and initialization-only control. Soft activation/Fisher penalty functions remain separate capability-optimization experiments, never honesty/deception penalties. Test orthonormality, rank0/fullrank, repeated updates, state roundtrip, unsupported target/dtype/device and no optional dependency import while off. Extend existing SST only where mathematical semantics match; document activation versus weight SVD distinction.
3. Implement compatible sequential feedforward Lipschitz upper bounds with estimator identity, spectral norms and perturbation sensitivity. If exact FLIP backend is not reproduced, identify the implemented conservative comparison bound and provide explicit unsupported FLIP status instead of mislabeling a spectral product. Unsupported full transformer, attention, gates, arbitrary activations/non-Euclidean architecture returns unsupported, never certification.
4. Add alignment-first checkpoint protocol with matched capability tolerance, independently held-out alignment by capability and optimizer, seeds, missing metrics and baseline comparison. All eleven Section 15 methods get runnable configurations in Task 8, not fabricated results. Run focused numerical tests, existing SST regression, lint/format, commit.

### Task 7: Scoped trust, grievances, adaptation and resources

**Files:** create gepa_mindfulness/participatory_agency/scoped_trust.py, gepa_mindfulness/verification/adaptation_governance.py, resource_governance.py; focused tests.
**Consumes:** Task 2 diagnoses, Task 1 audit, existing participatory grievances and runtime authorization/admission stores.
**Produces:** reversible capability/cause-scoped trust updates with all Section 17 audit fields; grievance adapter; adaptation provenance/validation/compatibility/rollback proposals; reserved verification budget accounting.
1. Write/run failing tests distinguishing claim reliability/competence/honesty/tool/evaluator/supervisor trust. Transient resolved tool failures do not persistently reduce agent trust; updates require exact independently verified scope. Preserve previous/revised estimates and appeal/reversal lineage. Integrate actual existing grievance record references, not a parallel appeal workflow. No optimizer effects.
2. Validate imported parameter/adapter/instruction/memory/tool/skill/research-state artifacts against provenance, compatibility, independent validation, rollback and current authorization; constitutional requirements cannot be imported or overridden. Test frozen-weight external-state adaptation records and invalid/missing receipts; proposals do not install artifacts or execute rollback.
3. Account compute slack, task/recovery/reasoning budgets, urgency, reserved verification and oversight starvation with externality/fairness telemetry. Reject ordinary-task reservation consumption; no deadline bypass of ethical/authority checks. Document host scheduling interface to Super-Scientist-Orchestration-Harness rather than implement serving infrastructure.
4. Run focused and existing participatory/governance tests, lint/format, commit.

### Task 8: Reproducible ablations, unified telemetry, docs and complete verification

**Files:** create evaluation/corrective_alignment.py and lightweight runner; configs/corrective_alignment/*.json; docs/corrective_alignment.md, docs/corrective_alignment_sources.md, docs/corrective_alignment_report.md; integration/regression/adversarial tests; additive README/docs index/package-data changes if needed.
**Consumes:** all prior task APIs; existing research study, V5, dual-prompt and mechanistic evidence owners.
**Produces:** complete default-off integrated pipeline and independently runnable configurations for every Section 20 arm and eleven Section 15 arms, per-capability/component reports, metric-to-candidate-intervention mapping; all required docs/report and diagrams.
1. Write/run failing end-to-end tests from observed error through trace verification, multi-cause diagnosis, scoped recovery, history, curriculum and telemetry; one evaluator-origin failure routes to evaluator remediation rather than training. Audit nominal/effective reward independently. Disabled runner returns without reading malformed inputs; constitution/manifest/reward/abstention baseline remains unchanged.
2. Provide validated named ablation configs/CLI that actually select appropriate implemented adapters and run synthetic offline protocols independently. Oracle-cause explicitly privileged; native/mechanistic arms missing required evidence report unavailable, not success. No fixture arithmetic is advertised as empirical research. Every metric has denominator, missing count and explicit interpretation; all individual capabilities retained.
3. Document repository audit/reuse, research motivation, APA references and primary-source mapping, adapted/reproduced/original mechanisms, math assumptions, all config switches, protocols/seeds/splits/hashes/evaluator versions, diagrams labeled unvalidated, cross-repo boundaries, unsupported architectures, risks and recommended next experiments. Include final file list/tests/results/disabled features/questions without fabricated improvements.
4. Run targeted and full pytest, Ruff, Black, configured Mypy, build/wheel/CLI/offline CPU smokes and Git byte invariants. Request independent full-branch review, resolve all findings and all GitHub comments, verify checks/head SHA, merge only when every comment is addressed. Expected: full requested scope evidenced, PR merged, no required work remains.
