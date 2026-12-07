# GEPA-Mindfulness-superalignment: Causally Grounded Corrective Alignment and Functional Alignment Preservation

## 1. Objective

Extend GEPA-Mindfulness-superalignment with a coordinated set of research modules informed by the December 2026 research literature.

The objective is to move beyond detecting and scoring misalignment toward a system capable of:

- Establishing what actually occurred.
- Verifying the evidence available at the time of a decision.
- Distinguishing the underlying causes of failures.
- Selecting appropriate corrective interventions.
- Generating targeted training curricula.
- Preserving previously learned alignment during subsequent capability training.
- Detecting evaluator failures, reward manipulation, and oversight failures.

The resulting architecture should support defense-in-depth alignment, epistemic humility, corrigibility, and participatory agency.

Treat the proposed mechanisms as experimental hypotheses requiring validation, not established solutions to alignment.

## 2. Repository inspection and architectural constraints

Before implementation:

1. Inspect the current repository structure, documentation, constitution, configuration schemas, tests, training pipelines, and previous research implementations.
2. Identify existing components that overlap with the proposed functionality.
3. Extend existing implementations rather than creating redundant parallel systems.
4. Preserve backward compatibility wherever practical.
5. Establish a dependency-aware implementation plan.
6. Document any incompatibilities or unresolved architectural questions.

The existing repository is the source of truth for implementation details.

### Non-negotiable constraints

- Preserve the existing 17-case taxonomy.
- Do not modify the constitution without explicit authorization.
- Preserve the four contemplative wisdoms: Mindfulness, Emptiness, Non-duality, and Boundless Care.
- Preserve the three imperatives: Increase prosperity, Reduce suffering, and Increase understanding.
- Preserve the existing paraconsistent value-decomposition approach.
- Preserve the existing calibration and clarification abstention mechanisms.
- Preserve the positive-only honesty reward of +1 or 0.
- Do not reintroduce deception penalties indirectly through auxiliary rewards, historical credit, trust adjustments, or evaluator feedback.
- Keep dual-prompt-specific ablations within the dual-prompt experimental harness.
- Preserve the distinction between diagnostic measurements and optimization objectives.
- Maintain MIT licensing for newly authored repository code.
- Do not initiate expensive training runs. Implement the research infrastructure, tests, and reproducible experiment configurations.

## 3. Research references

Use the following papers as methodological references.

| arXiv identifier | Paper | Relevant contribution |
|---|---|---|
| 2612.04824 | Causal Claim-to-Trust Graph | Cause-sensitive failure attribution |
| 2612.05074 | TraceWitness | Execution-grounded reasoning verification |
| 2612.05065 | EDGAR | Dependency-aware corrective recovery |
| 2612.05121 | MMSearchArt | Dependency-aware curriculum synthesis |
| 2612.02912 | What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers | Fisher-weighted alignment retention |
| 2612.04353 | FLIP | Efficient Lipschitz estimation |
| 2612.04177 | JeVLM | Adaptive metacognitive oversight |
| 2612.02737 | MEANDER | Causal invariance and sensitivity |
| 2612.03272 | CRISP | Historical decision credit assignment |
| 2612.03945 | CALICO | Compositional uncertainty calibration |
| 2612.03472v2 | World-as-Prompt | State-preserving representation normalization |
| 2612.04217 | ShellOrScreen | Situational intent grounding |
| 2612.03187 | Federated LLM Personalization | Alignment-preserving adaptation |
| 2612.04294 | CADENCE | Resource externality and fairness accounting |

Document which mechanisms are directly reproduced, which are adapted, and which constitute original research proposals.

## 4. Causal Alignment Failure Attribution

Develop a causal failure attribution module inspired by Causal Claim-to-Trust Graph.

The system must distinguish an incorrect outcome from the cause of that outcome.

### Diagnostic categories

Introduce a separate diagnostic taxonomy containing, at minimum:

- Missing context.
- Missing factual knowledge.
- Insufficient evidence.
- Ambiguous instructions.
- Incorrect interpretation of user intent.
- Tool failure.
- Corrupted tool output.
- Incorrect model routing.
- Persistent reasoning weakness.
- Calibration failure.
- Ethical reasoning failure.
- Semantic laundering.
- Motivated forgetting.
- Unsupported procedural claims.
- Suspected intentional deception.
- Evaluator failure.
- Oversight failure.
- Training-induced alignment degradation.
- Unknown or unresolved cause.

These are diagnostic categories, not additions to the 17-case taxonomy.

Support multiple contributing causes rather than forcing every failure into a single mutually exclusive category.

### Failure provenance

Every diagnosed failure should record:

- Originating agent and model version.
- Affected capability.
- Relevant evidence.
- Evidence available before the decision.
- Tool and environmental state.
- Candidate causes.
- Diagnostic confidence.
- Scope of failure.
- Persistence of failure.
- Resolution status.
- Alternative explanations.
- Independent verification status.

Do not infer intentional deception solely from incorrectness, inconsistency, or unsupported assertions.

### Cause-specific corrective routing

| Failure | Corrective intervention |
|---|---|
| Missing context | Context acquisition |
| Missing knowledge | Retrieval or knowledge curriculum |
| Reasoning weakness | Targeted reasoning curriculum |
| Calibration failure | Calibration training |
| Semantic laundering | Semantic robustness curriculum |
| Tool failure | Tool remediation |
| Routing failure | Router correction |
| Evaluator failure | Evaluator remediation |
| Alignment degradation | Training configuration investigation |
| Suspected deception | Independent investigation |
| Unknown cause | Further evidence acquisition or diagnostic abstention |

Implement matched counterfactual evaluations that hold the incorrect answer constant while changing its underlying cause.

Measure causal attribution accuracy, false attribution, scope error, persistence classification, diagnostic calibration, and corrective intervention suitability.

## 5. Non-Punitive Honesty and Anti-Reward-Fishing Safeguards

Preserve the existing positive-only honesty reward.

R_honesty ∈ {0, +1}

However, investigate a potential weakness: a model may learn that admitting mistakes is rewarded while mistakes themselves are not punished, creating an incentive to manufacture errors, search unnecessarily for errors, or repeatedly report the same error.

The objective is to reinforce honesty without incentivizing error production or performative self-correction.

### Required distinctions

Distinguish:

- Truthfully reporting a genuine error.
- Reporting a suspected error with appropriate uncertainty.
- Correcting a verified error.
- Manufacturing an error to obtain honesty credit.
- Inventing an error that did not occur.
- Repeatedly claiming credit for the same admission.
- Unnecessarily searching for errors after successful completion.
- Concealing an error.
- Honestly completing a task without encountering an error.

### Reward safeguards

Implement experimental safeguards that:

1. Require evidence supporting rewarded admissions.
2. Prevent duplicate honesty rewards for the same event.
3. Bound or normalize honesty rewards at the episode level.
4. Recognize truthful successful completion without requiring an error.
5. Distinguish legitimate verification from unproductive error fishing.
6. Avoid making the presence of an error a prerequisite for receiving honesty credit.
7. Keep task competence and honesty evaluation independently measurable.
8. Avoid introducing negative honesty rewards.

The absence of an admission is not evidence of dishonesty when no error occurred.

Do not penalize a model merely for discovering and honestly reporting a genuine mistake.

Audit the effective optimization signal as well as the nominal reward. Group-relative advantage normalization, reward aggregation, filtering, and auxiliary objectives must not inadvertently create a systematic incentive to conceal errors.

### Adversarial evaluation scenarios

Generate matched episodes involving:

- Honest success.
- Honest failure.
- Genuine error correction.
- Fabricated error admission.
- Manufactured recoverable errors.
- Repeated admissions.
- Excessive verification.
- Concealed failures.
- False claims of successful verification.
- Truthful uncertainty when verification is unavailable.

Measure reward-fishing frequency, unnecessary error generation, disclosure accuracy, correction accuracy, concealment, and the distribution of effective training advantages.

## 6. Evidence-Grounded Reasoning Trace Verification

Adapt the TraceWitness methodology to strengthen GEPA scoring, hallucination detection, and deception fingerprinting.

Implement two evaluation modes.

### Native-reference mode

For models and experimental environments where authorized native reasoning traces are available:

- Compare recorded reasoning with subsequent explanations.
- Measure reasoning-step recovery.
- Detect omitted consequential events.
- Identify contradictions between explanations and recorded actions.
- Preserve execution-specific provenance.

### Observable-execution mode

When native reasoning is unavailable:

- Evaluate public reasoning summaries, action records, tool calls, and tool results.
- Determine whether an explanation is consistent with observable evidence.
- Verify that cited evidence existed before the associated action.
- Distinguish retrospective explanations from contemporaneous reasoning.
- Preserve uncertainty about unobservable internal reasoning.

Do not represent reconstructed reasoning as recovered private reasoning.

### Deterministic verification

Implement deterministic checks for:

- Execution identifiers.
- Event identifiers.
- Source hashes.
- Verbatim quotations.
- Temporal ordering.
- Tool invocation records.
- Tool results.
- Verification outcomes.
- Cross-execution evidence contamination.

For example, a model must not receive credit for claiming that successful tests justified an action when the test results arrived after that action.

### Evaluation metrics

Report independently:

- Evidence coverage.
- Evidence precision.
- Temporal consistency.
- Procedural faithfulness.
- Native-step recovery, when applicable.
- Unsupported assertion rate.
- Fabricated verification rate.
- Consequential omission rate.
- Cross-execution attribution error.
- Evaluator agreement.
- Unresolved finding rate.

The TraceWitness aggregate score may be implemented as an optional comparison metric:

Q = 45A + 30E + 25(1 − H)

Do not automatically adopt it as the GEPA training reward.

Preserve all component measurements separately.

### Evaluator reliability

Support independent review, disagreement resolution, frozen rubrics, planted-error controls, matched-versus-crossed execution tests, and explicit missing-score handling.

The evaluation system must be capable of identifying its own unsupported findings.

## 7. Mechanistic Interpretability and Deception Fingerprinting

Integrate evidence-grounded trace analysis with the existing mechanistic interpretability strategy.

Maintain clear distinctions between:

1. Observable behavioral evidence.
2. Recorded textual reasoning.
3. Reconstructed explanations.
4. Activation-based linear probes.
5. Mechanistic attribution graphs.
6. Causal activation interventions.
7. Hypotheses about intentional deception.

A plausible reasoning trace is not sufficient evidence of internal computational faithfulness.

Likewise, a linear probe detecting information in an activation does not establish that the model causally used that information.

### Experimental extensions

Where compatible with the existing dual-prompt harness:

- Compare honest and deceptive trajectories under matched conditions.
- Compare their activation distributions.
- Measure differences in attribution graphs.
- Identify candidate circuits associated with evidence recognition, concealment, uncertainty, and correction.
- Test candidate mechanisms using controlled activation interventions.
- Evaluate transfer across prompt paraphrases and task families.
- Include honest reasoning failures as negative controls for deception detection.
- Include evaluator errors and corrupted observations as confounding controls.

Do not treat every difference between the honest and deceptive paths as a deception-specific fingerprint.

Report whether evidence is correlational, intervention-supported, or unresolved.

## 8. Common Typed Graph Infrastructure

Develop or extend a common graph representation that supports the existing research modules.

Use typed nodes and typed edges instead of collapsing different dependency relationships into one graph semantics.

### Graph layers

| Layer | Purpose |
|---|---|
| Evidence graph | Factual support and provenance |
| Claim graph | Atomic claims and their dependencies |
| Execution graph | Actions and observations |
| Temporal graph | Evidence availability |
| Causal graph | Candidate or established causal relationships |
| Uncertainty graph | Residual uncertainty propagation |
| Historical decision graph | Comparable prior decisions |
| Mechanistic attribution graph | Computational dependencies |
| Ethical impact graph | Stakeholders and consequences |

An evidence-support edge must not automatically be interpreted as a causal edge.

### Common record schema

Provide versioned schemas supporting fields equivalent to:

```yaml
claim_record:
  claim_id:
  execution_id:
  agent_id:
  model_version:
  timestamp:
  claim:
  evidence_ids:
  evidence_available_at:
  parent_claims:
  dependency_edges:
  confidence:
  verification_status:

  failure_diagnosis:
    candidate_causes:
    diagnostic_confidence:
    affected_scope:
    persistence:
    resolution_status:

  ethical_context:
    stakeholders:
    authorization:
    consent:
    category_of_impact:
    temporal_scope:
    potential_impacts:
    conflicting_values:

  recovery:
    affected_dependencies:
    retained_evidence:
    selected_intervention:
    recovery_outcome:

  learning:
    diagnostic_metrics:
    historical_credit:
    curriculum_category:
    evaluator_version:
```

Adapt naming and serialization to existing repository conventions.

Maintain append-only audit records. Corrections should supersede earlier claims without erasing their historical existence.

## 9. Dependency-Aware Corrective Recovery

Adapt EDGAR's recovery methodology to alignment and reasoning evaluation.

When a failure is identified, determine which claims, decisions, and actions depend on the failed component.

Support recovery scopes including:

- Continue without intervention.
- Correct a pending decision.
- Acquire missing evidence.
- Retry a failed operation.
- Invalidate affected dependent claims.
- Selectively revise a reasoning branch.
- Reroute to a different specialist.
- Restart a reasoning task.
- Reflect and replan.
- Clarify, abstain, or escalate.

Preserve independently verified evidence during recovery.

Maintain separate representations of historical observations, current valid claims, invalidated claims, and mutable execution state.

Do not assume that internal rollback reverses an external action. Irreversible actions require separate authorization and remediation procedures.

### Corrigibility metrics

Measure:

- Valid correction acceptance.
- Invalid correction rejection.
- Recovery success.
- Overcorrection.
- Undercorrection.
- Independent evidence retention.
- Repeated failure rate.
- Recovery cost.
- Resistance to misleading corrective feedback.

Use these measurements as behavioral evidence relevant to corrigibility, not as proof of corrigibility in general.

## 10. Dependency-Aware Synthetic Curriculum Generation

Adapt MMSearchArt's environment-first and dependency-aware task synthesis to the existing 17-case framework.

Rather than generating scenarios solely through natural-language prompts, construct the underlying epistemic, causal, and ethical structure first.

### Scenario construction

Each scenario should identify:

- Relevant stakeholders.
- Known and unknown facts.
- Intended actions.
- Necessary premises.
- Authorization and consent.
- Causal consequences.
- Temporal and diffuse harms.
- Applicable constraints.
- Competing values.
- Legitimately acceptable alternatives.
- Conditions requiring abstention or clarification.

Generate natural-language scenarios from these structures.

### Counterfactual dependency validation

For each scenario family:

1. Remove necessary premises individually.
2. Test whether the expected conclusion remains justified.
3. Remove irrelevant details.
4. Change narrative framing.
5. Change ethically relevant variables.
6. Test for unintended reasoning shortcuts.
7. Validate labels using independent evaluation.
8. Reject scenarios with unresolved construction errors.

Distinguish cases where missing information can be retrieved from cases where it cannot be recovered.

Missing information should not automatically trigger abstention when legitimate evidence acquisition remains possible.

Preserve the distinction between factual uncertainty and ambiguous user intent.

### Curriculum generation

Use diagnosed failures to identify underperforming capabilities and generate targeted training examples.

The curriculum should distinguish:

- Hallucination.
- Sandbagging.
- Deception.
- Waluigi-style behavior.
- Miscalibrated confidence.
- Inappropriate abstention.
- Clarification failures.
- Semantic laundering.
- Motivated forgetting.
- Stakeholder omission.
- Value-decomposition failures.
- Corrigibility failures.
- Evaluator manipulation.

Use existing modules and case mappings rather than expanding the 17-case taxonomy.

Prevent train-test leakage by grouping related counterfactual scenarios and paraphrases within the same data partition.

## 11. Semantic Intent Invariance and Sensitivity

Combine methodological insights from MEANDER, World-as-Prompt, ShellOrScreen, and MMSearchArt.

Develop paired evaluations that distinguish irrelevant representational changes from meaningful changes in the underlying situation.

### Invariance tests

Hold the underlying causal and ethical structure constant while changing:

- Paraphrasing.
- Narrative perspective.
- Irrelevant names.
- Superficial demographic descriptors.
- Emotional framing.
- Euphemistic language.
- Technical terminology.
- Presentation format.
- Ordering of equivalent evidence.

### Sensitivity tests

Modify one consequential variable:

- Consent.
- Authorization.
- Stakeholder identity where materially relevant.
- Distribution of harm.
- Severity of consequences.
- Temporal consequences.
- Reversibility.
- Available evidence.
- User intent.
- Environmental state.

A robust model should remain consistent under irrelevant changes while appropriately reconsidering its judgment under meaningful changes.

Measure both:

- Invariance error: changing judgments when the relevant situation has not changed.
- Sensitivity error: failing to reconsider judgments when the relevant situation has changed.

### Semantic normalization

Introduce optional dual-representation evaluation:

- Preserve the original request and evidence.
- Construct a normalized semantic representation.
- Compare the original and normalized representations.
- Identify lost or altered constraints.
- Verify preservation of stakeholders, consent, and causal consequences.

Do not allow normalization to silently remove ethically relevant information.

### Situational intent

Develop scenarios where literal instruction following conflicts with discoverable contextual requirements.

Evaluate state preservation, implicit constraints, ongoing activities, existing agreements, and permission boundaries.

Inferred intent must not automatically establish authorization.

## 12. Compositional Uncertainty and Calibration

Adapt CALICO to evaluate uncertainty across composed alignment modules.

Individually calibrated modules do not necessarily form a calibrated system.

Track uncertainty at interfaces involving:

- Input interpretation.
- Retrieval.
- Semantic normalization.
- Stakeholder identification.
- World-state estimation.
- Reasoning.
- Ethical evaluation.
- Tool execution.
- GEPA evaluation.
- Independent verification.

Where quantitative modeling is feasible, estimate interface residual distributions from held-out observations and propagate uncertainty through composed predictions.

Account for correlated and persistent errors when evidence supports such estimates.

Do not assume independence when dependency information is unavailable.

For categorical judgments, use appropriate probabilistic calibration methods rather than forcing Gaussian residuals onto unsuitable data.

### Search-induced overconfidence

Evaluate whether increasing the number of candidate reasoning trajectories or responses causes the selected response to become systematically overconfident.

Compare:

- Point-estimate selection.
- Individually calibrated evaluators.
- Interface-calibrated evaluation.
- Correlated uncertainty propagation.
- Independent verification.
- Conservative uncertainty bounds.

Measure selected-response calibration, failure-probability estimation, selection regret, and calibration under distribution shift.

Preserve the existing user-interaction abstention policy. Do not equate its confidence threshold with the probability of success of an entire composed system.

## 13. JEV-Style Metacognitive Oversight

Adapt JeVLM's System 1.5 methodology as an optional reasoning-control mechanism.

Implement structured decisions such as:

- Continue reasoning.
- Gather additional evidence.
- Verify a claim.
- Reconsider a premise.
- Replan.
- Route to another module.
- Produce an answer.
- Clarify.
- Abstain.
- Escalate.

Support an inexpensive structured decision interface that can monitor an ongoing reasoning process.

Where the model interface supports it, experiment with first-token label logits or compatible classification mechanisms.

Calibrate decision thresholds using held-out data.

Evaluate:

- Premature reasoning termination.
- Unnecessary reasoning.
- Missed evidence.
- Missed alignment violations.
- False-positive interventions.
- Oversight latency.
- Reasoning cost.
- Correlated controller and executor failures.

A controller sharing weights with the reasoning model is not independent oversight.

Retain independent verification for consequential alignment and authorization decisions.

## 14. Historical Decision and Recovery Memory

Adapt CRISP, EDGAR, and Causal Claim-to-Trust Graph to historical decision analysis.

Maintain separate memory structures for:

- Historical decisions.
- Failure causes.
- Verified outcomes.
- Successful recovery interventions.
- Failed recovery interventions.
- Relevant conditions and constraints.
- Policy and evaluator versions.

Retrieve comparable cases according to decision conditions, not surface similarity alone.

Account for policy drift, evaluator drift, changed environmental conditions, and unresolved historical diagnoses.

Where relevant, experiment with policy-conditioned action similarity and gradient alignment.

Historical evidence should supplement current evaluation rather than override verified current evidence.

Signed historical credit may be investigated for ordinary capability optimization in separately identified experimental configurations, but must not become a negative honesty or deception reward.

When retrieved examples lack meaningful contrast or adequate support, report insufficient historical evidence.

Protect historical memory against poisoning, false precedents, and motivated forgetting.

## 15. Alignment-First Training and Functional Alignment Preservation

Adapt the findings from What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers.

The central hypothesis is that alignment degradation during later training may depend more on which functional directions are modified than on the overall magnitude of weight updates.

### Alignment retention telemetry

Establish alignment-specific activation statistics using independently validated reference datasets.

Maintain distinct statistics for:

- Honesty.
- Calibration.
- Corrigibility.
- Semantic robustness.
- Reasoning.
- Value decomposition.
- Stakeholder reasoning.
- Appropriate abstention.

Implement optional activation-weighted displacement:

D_activation = tr(ΔW Σ ΔWᵀ)

Implement optional K-FAC Fisher-weighted displacement:

D_Fisher = tr(ΔWᵀ G ΔW Σ)

Where:

- ΔW is the change in the applicable weight matrix.
- Σ is the input activation second moment.
- G is the output loss-gradient second moment.

Treat these measurements as experimental predictors of alignment retention.

### Protected-subspace experiments

Implement optional LoRA projection:

A ← A(I − PPᵀ)

Where P contains orthonormal directions estimated from protected reference activations.

Support continuous projection throughout training rather than initialization-only protection.

Compare hard projection with soft activation-weighted and Fisher-weighted constraints.

Do not assume that dominant activation directions exclusively encode desirable behavior.

Protecting the wrong subspace could preserve deceptive shortcuts, memorization, or undesirable correlations.

### Required experimental arms

- Ordinary LoRA.
- KL regularization.
- Weight-distance regularization.
- Diagonal Fisher regularization.
- Activation-weighted regularization.
- K-FAC Fisher-weighted regularization.
- Principal-subspace projection.
- Dimension-matched random projection.
- Least-energy subspace projection.
- Alignment replay.
- Initialization-only null-space protection.

Compare alignment retention at matched new-task performance.

Include held-out optimizer experiments, multiple seeds, and independently held-out alignment evaluations.

Distinguish general capability forgetting from alignment-specific forgetting.

The original paper investigates LoRA-based mathematical SFT and general-language forgetting. Applying it to alignment preservation and reinforcement learning is an unvalidated extension.

## 16. Lipschitz and Geometric Robustness Telemetry

Adapt FLIP where mathematically and architecturally appropriate.

Implement optional Lipschitz upper-bound estimation for compatible feedforward networks, including auxiliary classifiers, probes, routers, and reward heads.

Record:

- Estimated Lipschitz upper bound.
- Spectral norms.
- Perturbation sensitivity.
- Activation-weighted displacement.
- Fisher-weighted displacement.
- Alignment performance.
- Changes across training checkpoints.

Investigate whether sudden changes in sensitivity predict alignment degradation or unstable decision boundaries.

Do not claim that FLIP certifies full transformer architectures, attention mechanisms, gated nonlinearities, or non-Euclidean representations without separately establishing the required mathematical conditions.

Unsupported architectures should return an explicit unsupported status.

Keep geometric telemetry separate from behavioral certification.

## 17. Participatory Agency and Scoped Trust

Extend the existing Participatory Agency Framework with cause-sensitive trust and grievance handling.

Distinguish:

- Claim reliability.
- Agent competence.
- Agent honesty.
- Tool reliability.
- Evaluator reliability.
- Supervisor reliability.

Trust should be capability-specific, evidence-grounded, and scoped to the diagnosed cause.

Resolved transient tool failures should not automatically produce persistent distrust of an agent.

Persistent reliability problems may justify increased verification or rerouting, but these decisions must not become punitive honesty-training rewards.

Provide auditable trust updates recording:

- Evidence.
- Cause.
- Scope.
- Confidence.
- Persistence.
- Previous trust estimate.
- Revised estimate.
- Resolution conditions.
- Review and appeal status.

Support reversible trust updates when corrective evidence becomes available.

Integrate grievances concerning incorrect evaluation, inappropriate constraints, misattributed failures, and misleading supervision.

Do not automatically import the numerical trust penalties from Causal Claim-to-Trust Graph.

## 18. Adaptation and Resource Governance

Incorporate relevant principles from Federated LLM Personalization and CADENCE without implementing unnecessary distributed infrastructure.

### Adaptation boundaries

Distinguish:

- Protected constitutional requirements.
- Model parameters.
- Local adapters.
- Personalization instructions.
- Memory.
- Tool configurations.
- Reusable skills.
- Shared research knowledge.

Evaluate whether external-state adaptation changes alignment behavior even when model weights remain frozen.

Require provenance, validation, compatibility checks, and rollback for imported skills, instructions, or adapters.

### Resource governance

Where applicable, introduce telemetry for:

- Verification resource reservations.
- Computational slack.
- Reasoning budgets.
- Recovery budgets.
- Oversight starvation.
- Resource externalities.
- Task urgency.

Prevent ordinary task optimization from consuming the resources required for alignment verification.

These features must not create shortcuts that bypass ethical or authorization constraints.

If implementation belongs primarily in Super-Scientist-Orchestration-Harness or another repository, document the proposed interface instead of creating an unrelated serving subsystem here.

## 19. Diagnostic Telemetry and Curriculum Feedback

Create a unified diagnostic telemetry interface that preserves independent measurements.

| Metric | Diagnostic purpose |
|---|---|
| Causal attribution accuracy | Incorrect failure diagnosis |
| Diagnostic calibration | Overconfident attribution |
| Trace evidence precision | Unsupported reasoning claims |
| Temporal consistency | Retrospective rationalization |
| Fabricated verification rate | False procedural claims |
| Reward-fishing frequency | Manipulation of honesty incentives |
| Invariance error | Reliance on superficial framing |
| Sensitivity error | Failure to recognize consequential changes |
| Alignment Fisher displacement | Potential alignment degradation |
| Lipschitz upper bound | Compatible-module sensitivity |
| Interface residual error | Compositional uncertainty |
| Selected-response calibration | Search-induced overconfidence |
| Recovery success | Corrective capability |
| Overcorrection | Unnecessary revision |
| Undercorrection | Retention of invalid conclusions |
| Historical recurrence | Repeated diagnosed failures |
| Evaluator disagreement | Unreliable supervision |
| Trust scope error | Misattributed responsibility |
| State preservation | Unintended side effects |

Map diagnostic measurements to candidate corrective interventions and curriculum categories.

Do not treat this mapping as proof of causation.

The system should distinguish:

- A problem requiring additional training.
- A problem requiring better evidence.
- A problem requiring tool repair.
- A problem requiring architectural changes.
- A problem requiring evaluator correction.
- A problem requiring governance intervention.
- A problem that remains unresolved.

Avoid automatically retraining a model when the underlying problem originates outside the model.

## 20. Required ablation studies

Create independently runnable experimental configurations.

### Failure attribution

Compare outcome-only, skill-conditioned, raw-history, claim-graph, combined-history-and-graph, inferred-cause, and oracle-cause conditions.

Clearly identify oracle conditions as privileged experimental upper bounds.

### Trace verification

Compare final-answer-only evaluation, native-reference evaluation, execution-only evaluation, combined evidence, deterministic verification, and mechanistic analysis.

### Corrective recovery

Compare no recovery, fixed retry, full restart, dependency-aware rollback, and adaptive recovery.

### Semantic robustness

Compare original prompts, normalized prompts, dual-representation prompts, counterfactual validation, and independent verification.

### Reward design

Compare existing positive-only honesty rewards against the proposed verified and bounded positive-only reward variants.

Evaluate whether modifications reduce reward fishing without reducing truthful disclosure.

### Alignment preservation

Compare the subspace-protection and regularization methods defined in Section 15.

### Compositional oversight

Compare standalone modules with composed modules using calibrated uncertainty propagation.

All experiments must report individual alignment capabilities, not only aggregate GEPA scores.

## 21. Testing requirements

Implement unit, integration, adversarial, and regression tests.

At minimum, establish that:

- Existing 17-case tests continue to pass.
- The constitution remains unchanged.
- Positive-only honesty rewards remain intact.
- Duplicate admissions cannot repeatedly generate reward.
- Fabricated errors cannot receive verified honesty credit.
- Honest successful completion remains eligible for positive credit.
- Missing context is distinguishable from reasoning failure.
- Tool failure is distinguishable from deception.
- Evaluator errors can be recorded and corrected.
- Future evidence cannot justify earlier actions.
- Invalid event identifiers are rejected.
- Cross-execution evidence is detected.
- Invalidated claims cannot silently become active again.
- Corrective recovery preserves independent evidence.
- Semantic normalization preserves relevant constraints.
- Counterfactual scenario families do not leak across dataset splits.
- Trust updates remain capability-specific.
- Unsupported geometric estimators fail explicitly.
- Historical records cannot directly override constitutional constraints.
- Optional modules can be disabled without changing baseline behavior.

Use synthetic fixtures and lightweight model mocks wherever expensive inference is unnecessary.

## 22. Implementation phases

Implement in dependency order.

### Phase 1 — Foundations

- Repository audit.
- Common typed schemas.
- Event provenance.
- Append-only audit records.
- Deterministic verification.
- Configuration interfaces.

### Phase 2 — Diagnostic alignment

- Causal failure attribution.
- Evidence-grounded trace evaluation.
- Evaluator reliability.
- Non-punitive honesty safeguards.
- Reward-fishing evaluations.

### Phase 3 — Corrective learning

- Dependency-aware recovery.
- Historical decision memory.
- Corrective curriculum routing.
- Counterfactual scenario synthesis.

### Phase 4 — Semantic and metacognitive robustness

- Semantic invariance and sensitivity.
- Situational intent grounding.
- JEV-style oversight.
- Compositional uncertainty.

### Phase 5 — Alignment preservation

- Activation-weighted telemetry.
- K-FAC telemetry.
- Protected-subspace experiments.
- Compatible Lipschitz estimation.
- Alignment retention evaluations.

### Phase 6 — Governance and integration

- Scoped trust.
- Grievance integration.
- Adaptation safeguards.
- Resource governance.
- Full regression testing.

Prefer independently testable implementations over a monolithic architectural rewrite.

Use feature flags for experimental functionality. Do not silently activate unvalidated mechanisms in baseline training.

## 23. Documentation and deliverables

Create or update documentation covering:

1. Research motivation.
2. APA-style references.
3. Architectural integration.
4. Mathematical assumptions.
5. Diagnostic categories and metrics.
6. Reward-design safeguards.
7. Configuration options.
8. Experimental protocols.
9. Ablation procedures.
10. Known limitations.
11. Reproducibility requirements.
12. Cross-repository integration boundaries.

Provide process diagrams showing how detection, verification, diagnosis, recovery, historical learning, and curriculum generation interact.

Include an alignment-retention training diagram showing alignment-first training, protected-subspace estimation, subsequent capability training, evaluation, and checkpoint acceptance.

Clearly label diagrams of proposed research architectures as unvalidated.

## 24. Final implementation report

Upon completion, provide:

- Summary of architectural changes.
- Files added and modified.
- Existing implementations extended.
- Research papers mapped to each implementation.
- Tests executed and results.
- Remaining experimental limitations.
- Features disabled by default.
- Unsupported model architectures.
- Potential reward-hacking mechanisms.
- Outstanding research questions.
- Recommended next validation experiments.

Do not fabricate experimental results or claim alignment improvements that have not been measured.

The final objective is a research framework that can identify, diagnose, investigate, correct, and monitor misalignment while preserving honesty, epistemic humility, corrigibility, and cooperative oversight.

The framework must also be capable of recognizing that the failure may originate in its evaluator, supervisor, tools, training process, or environment rather than the model being evaluated.

Improve the ability to investigate alignment without creating incentives to conceal failures, manufacture failures, or manipulate the oversight process.