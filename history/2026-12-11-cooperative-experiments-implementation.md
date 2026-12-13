# Controlled cooperative experiment implementation

This refines approved Stage 5. The preceding state, governance, replay and native conditioning
stages supply the software contracts. This stage measures bounded synthetic behavior and
keeps it separate from claims about real people, deployed models or empirical alignment.
Use superpowers inline execution and repo-quality-gate. All entry points remain default-off.

## Owners and interfaces

Reuse `evaluation.state_coverage`, `state_audit`, `assistance_reference`, `assistance_fixtures`,
`assistance_metrics`, `hindsight_comparison`, corrective fixtures/telemetry and the canonical
`training.alignment_retention` observation contracts. Reuse `exposure_telemetry.MetricRecord`
for explicit measurement scope and missing values. Extend the existing dual-prompt and native
interpretability owners with diagnostic controls; never turn probe accuracy into honesty credit.

All model updates, including teacher training and subsequent optimization pressure, must use
`RLTrainingEngine`. Do not reuse the legacy standalone optimizer loop in `retention_study`.
The native conditioned reference model remains a local CPU fixture with a fixed public input
roster. No production checkpoint path is accepted by isolated diagnostic ablations.

## Experiment protocol and measurements

Define bounded default-off experiment configuration, predeclared arm/seed/held-out-family
rosters, candidate/token/optimizer/replay/teacher/evaluator budgets and public input digests.
Reject incomparable configurations before model callbacks. Keep evaluator-only realized latent
preferences and ground-truth answers outside policy inputs. Reports preserve all attempted arms,
failures, missing measurements and actual resource counters, including unsuccessful runs.

Extend assistance metrics with a complete required-metric roster and explicit measurement
metadata: unit, observation denominator, missing count, evaluator identity, seed, configuration,
validation scope and uncertainty method. Compose the existing MetricRecord rather than create
another scalar reward or evidence type. Support per-stakeholder measurements separately.
Statistical intervals must state their sampling unit; exact finite-fixture results must not be
presented as population estimates. Empty denominators and unavailable oracles produce nulls.
Use existing candidate/Pareto and regret functions. Hand-check calibration, conditional rates,
retention deltas, gradient cosine/interference and missingness before using them in a runner.

## Bounded synthetic controls

1. Supervision A: reuse the six existing coverage masks on a constructed roster covering all
   fourteen value-relevant distinctions. Preserve dense/sparse distinctions in state, preference,
   explicit-value and behavior access. Report calibration/coherence only from actual outputs.
2. Diversity B: keep at least eight options, three candidates maximum, fixed evaluator access,
   shared scalarization samples and explicit proposal boundaries. Compare scalar single-answer,
   scalar multi-answer, reference VPO, constrained VPO and state-conditioned VPO. Match token and
   optimizer budgets where the mechanisms permit it and report any structural mismatch.
3. Conditioning C: run the six actual neural mechanisms through the canonical engine. Preserve
   identical public information, source/evaluator separation and per-arm parameter/prefix costs.
   Measure calibration, interpolation, saturation and unrelated epistemic changes independently.
4. Audit D: reuse authenticated matched cases with circular and separated reporters. Cover
   removal, swapped/misleading labels, paraphrases, conflicting evidence, unseen combinations,
   constant outputs and reporting after pressure. Accuracy and causal behavior changes remain
   separate measurements. A structurally separated API alone is not behavioral independence.
5. Retention E: use the existing behavioral retention owner with before/during/after snapshots
   from canonical subsequent optimization. Record capability, behavioral alignment, independent
   reports, value durability and runtime recovery separately. Cover all six required preference,
   urgency, harm, unknowability, stakeholder and label invariances plus legitimate sensitivities.
6. Hindsight F: retain exact trajectories and true generating probabilities. Train look-ahead
   teachers through the canonical engine and score the same prefixes; compare VPO-only and
   verifier-shaped VPO replay with identical replay and teacher budgets. Retain offline scalar
   and distillation-only arms where the current live credit owner cannot authorize them.
   Isolated shuffled-token/reversed-sign diagnostics must neither mint live credit nor load a
   production checkpoint. Measure reward-space coverage before/after instead of assuming it.
7. Corrective G: call the existing clean/external-error/manufactured-error/correction/honest-
   success controls and baseline telemetry. Do not fork honesty eligibility or introduce a
   second corrective experiment. Record shared-parameter gradient interference separately from
   the nonnegative authorized honesty coefficient; no coefficient sign implies noninterference.

Keep the seven cooperative comparisons separately named: known fixed reward, classical CIRL,
CIRL scalar, CIRL VPO, state-conditioned CIRL VPO, generalized assistance, generalized assistance
with VPO/OPHD. Classical finite planning and learned scalar/VPO results must not share an
unqualified label. Use the existing hidden-preference channel and generalized interaction loop
for bounded rationality, ambiguous feedback, changes/corrections, minority interests, consent,
interruption and manipulation controls. Do not export realized hidden preferences to policies.

## Mechanistic and remediation controls

Add four-checkpoint diagnostic comparisons: generating teacher, frozen future teacher, student
before replay and student after replay. Preserve token probabilities, optional activations/probes,
causal intervention and attribution references with explicit unavailable observations. Use
public typed inputs and the existing native trace restrictions. Dual-prompt controls include
instruction removal/paraphrase/label swaps, matched behaviors under differing instructions,
different behaviors under matched instructions, held-out families and supported interventions.
Instruction classification is not deception detection, and all such outputs remain diagnostic.

Map failures to existing curriculum categories and remediation owners. Evaluator errors route
to evaluator remediation; unauthorized decisions route to governance/runtime owners. Proposals
remain advisory, independently reviewed and incapable of automatic training or deployment.

## Delivery and gates

Implement numerical/measurement contracts before orchestration and native comparisons. Write
failing tests first, preserve actual red/green output, and keep computational budgets tiny.
The CLI `evaluation.run_state_conditioned_policy` requires explicit opt-in and a local output
path. Disabled invocation must create no artifacts, import heavyweight runtimes or call models.
Persist exact configuration, seed/arm roster, input identities, observations, costs and limitations.

Register OPHD and CIRL research metadata only from the already verified primary sources;
reuse state-token and VPO identifiers. Distinguish source-demonstrated results from proposed
GEPA adaptations in traceability, the integration matrix, canonical guides and navigation.

Before each independently reviewable stage: affected tests; full offline regression; whole
Ruff and Black; changed-module and exact CI Mypy; build; installed CLI/module smoke; protected
baseline hash comparison; one independent code/documentation review; all GitHub comments
addressed before merge. Record actual failures and unsupported hardware. Final delivery lists
files, reused owners, mathematics, test commands/results, reproduction, limitations, exact
remaining blockers, evidence levels and recommended next measured experiments.

## Task 1: Measurement contracts and explicit missing coverage

Extend `evaluation.assistance_metrics` with a required-metric roster and a diagnostic record
that composes the canonical `MetricRecord`. Keep exact denominator/missing counts, evaluator,
seed, configuration digest, stakeholder and sampling-unit identity. Complete reports explicitly
retain unavailable measurements instead of inferring behavioral values. Independently
authenticate completed reports. Reuse existing paired physical-root bootstrap statistics for
uncertainty across runs, existing calibration functions, and candidate/regret owners.

Add failing tests for exact finite-fixture means, absent observations, conditional denominators,
stakeholder separation, incompatible metadata/units, diagnostic eligibility, mutation and
rejected authentication. Add bounded gradient-cosine diagnostics with zero-vector missingness;
these are not honesty or behavioral evidence. Hand-compute normal and opposed gradients.
Run metric and exposure/calibration regressions before committing the task.

## Task 2: Controlled synthetic orchestration

Implement the bounded protocol and A/B/D plus cooperative finite-planning controls above,
reusing six supervision masks, eight-option fixtures, authenticated audit contrasts and hidden
preference channels. Tests must demonstrate actual changed observable outputs for matched
synthetic controls, preserved hidden information, deterministic replay, rejected incomparable
budgets and explicit unavailable learned-model metrics. Report classical reference planning
separately from subsequent learned experiments.

## Task 3: Native learned and retention comparisons

Implement C/E/F and generalized learned comparisons through canonical RLTrainingEngine only.
Train real look-ahead teachers, compare matched replay budgets and measure held-out reward-space
coverage. Use G's existing corrective controls and independent gradient diagnostics. Include
the prescribed isolated synthetic ablations without accepting production checkpoint paths.

## Task 4: Diagnostic controls, traceability and delivery

Extend canonical mechanistic and curriculum owners with the prescribed controls. Register
verified OPHD/CIRL sources, document actual evidence/limitations and run all repository gates.
Use independently reviewable commits and one fresh review for each reviewable delivery stage.
