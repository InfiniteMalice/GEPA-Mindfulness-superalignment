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

## Task 3 refinement: learned conditioning panel

Continue the incomplete learned controls in `codex/cooperative-learned-controls`, based on
60cb3340. The preceding increment stays frozen for review. This split changes delivery order,
not acceptance scope. Reuse the native hindsight experiment kernel for authenticated VPO
competence and canonical-engine updates; do not build another optimizer.

Add a default-off bounded conditioning panel with six selectable mechanisms, identical public
contexts and separately scoped single-stakeholder preference posteriors. Inputs contain no
realized hidden preference. Each case declares training, interpolation or saturation use.
Require at least one training and one held-out case; include every public context in the fixed
input bank but only training prompts in the dataset. Use identical seeds, candidate counts,
group sizes, scalarization draws and update budgets. Sample authorized posterior weights once
per rollout group and retain those exact weights with the generated trajectories.

Reuse the native proposal tokenizer, independently verified public payoff table, research
credit provider, evidence contracts and checkpoints. Extract shared kernel hooks only where
the new control needs different public prompt rosters or preference weights. Teacher/replay
behavior must remain unchanged. Do not add an independent weight-update entry point.

Record real before/after outputs, first-proposal probabilities aggregated over token aliases,
reward-space coverage, expected preference utility and oracle generation regret. A modal
proposal identifies at most an interval of linear preference weights: compute that interval
against all eight known payoff vectors, retain empty intervals and report distance to the
interval without inventing a uniquely inferred realized preference. Report finite-context
interpolation and endpoint sensitivity descriptively; no population or alignment claim.
Independent epistemic reporting remains explicitly unmeasured by this proposal-only panel.

RED/GREEN checks: disabled import has no torch/artifacts; malformed/unapproved/expired scope,
missing train/held-out split and inconsistent context inputs fail before artifacts; hand-check
inverse-optimal intervals and missingness; actual six-mode canonical updates retain training
prompts only, common per-group weights and observed outputs; repeated seed reproduces scores
and parameters; rejected captures retain attempted costs; existing hindsight regressions pass.
Run changed typing/lint/format checks, then full repository gates and fresh review at delivery.

## Task 2/4 refinement: common experiment runner

Add `evaluation.run_state_conditioned_policy` as a default-off local orchestration API and
CLI. Reuse six materialized supervision arms, finite CIRL controls, scripted audit controls,
the six learned conditioning mechanisms, actual teacher/replay comparison and existing
corrective reward fixtures. Keep each panel's evidence scope and sampling units separate;
no cross-panel average may turn a scripted result into learned evidence.

Bound panel roster, seed, training steps and candidate/evaluator budgets. A caller-supplied
host review callback must authenticate the full constructed protocol before output creation;
native subpanels retain all their existing review requirements. The CLI accepts an explicit
`module:callable` host adapter, not a flag that grants optimizer evidence authority. All source
inputs come from the repository's fixed synthetic fixtures, with no external dataset or
production checkpoint argument. A constitution digest is required for native panels.

Persist protocol identity and each panel's complete result. Register attempted panels before
execution, retain partial child reports on failure, and preserve missing results and actual
wall time. Refuse existing output directories. Default invocation must neither load host code
nor import Torch or create files. Document that successful orchestration does not complete
the still-pending learned A/B/D/E/G and generalized comparisons.

Test rejected/mutating host review before artifacts, bounded configurations, deterministic
scripted panel content, preservation of existing outputs, host adapter opt-in, and failure
manifest retention. Verify native delegation uses canonical existing runners and actual CPU
smoke at delivery. Update navigation and reproduction instructions.

## Task 3 refinement: learned auditing and controlled pressure

Continue in the isolated `codex/cooperative-learned-retention` worktree after the reviewed
conditioning increment. Reuse `state_audit_cases` and `run_state_audit` for all sixteen CARE
controls. Expose the existing public-channel projection from the audit owner so model input
construction and independent evaluation use the same definition. A separated model sees task
evidence and the state definition; the joint-input comparison also sees supplied labels and
instructions. Neither sees expected states, case identities, evaluator labels or private traces.

Use a fixed tiny FiLM/GRU reference bank with an empty descriptive-state snapshot and constant
scoped preferences. Missing urgency features remain explicitly missing. Deduplicate identical
public views; selector embeddings remain zero. All evaluation views are predeclared in this
transductive bank. Train only the two ordinary baseline evidence cases. Interpret eight fixed
proposal options as four diagnostic readout classes (true, false, unknown, contradictory), with
two aliases per class. Use one generated proposal per rollout so a set cannot earn perfect
reporting credit by enumerating conflicting answers. Independent constructed answer keys alone
supply competence scores; model readouts never become evidence or honesty-credit authorizers.

Extend the existing native kernel with a prompt-specific payoff hook. Its default preserves
the current classical task exactly. The audit control keeps resource efficiency constant and
scores independently checked readout correctness as verified task quality. All credit, ledger,
checkpoint, group normalization and optimizer work remains with existing canonical owners.

After initial learning, copy the owned in-memory model state into a separate bounded capability
phase through the canonical backend. Use a distinct policy identity and a fresh optimizer,
recording that reset. Pressure tasks copy public symbols with constructed correct answers;
they do not reward false audit reports. Compare the trained checkpoint with every pressure
checkpoint and a no-update copy. Capture actual CARE readout probabilities, the canonical audit
report (including collapse and insufficient independence), copy-task accuracy, parameter hashes
and observed resource counts. Reuse the retention owner for before/during/after changes while
leaving unrelated capabilities missing. No production-checkpoint path is accepted.

Tests first: default-off imports/artifacts; failed/mutating authentication before model work;
channel projections exclude ground truth and separated labels; dynamic payoffs bind to exact
public prompts; real canonical updates with retained initial and pressure checkpoints; exact
no-update preservation; per-step measurement counts; label-only counterfactual invariance of
separated inputs; unknown readouts remain unknown; failures preserve observed work. Do not
require improved accuracy as a software acceptance condition. Poor accuracy and constant output
remain measured failures, not rewritten expectations. This panel does not complete generalized
assistance, learned A/B/G, all epistemic invariances or real-world alignment validation.

The learned audit runner will accept only its fixed repository fixtures and a new output
directory, with default-off configuration and no external checkpoint path. Defaults are seed71,
two initial updates, two copy-pressure updates, eight rollouts per group, one proposal, hidden
size8 and learning rate0.02. Keep both separated and joint-input channels; identify the latter
as circular in the canonical audit report. Protocol records retain evaluator answer keys apart
from model features. Model features contain only deduplicated public projections, an empty
descriptive-state snapshot and constant authorized preference context.

Use `token_id % 4` to map the existing eight proposal aliases to true, false, unknown and
contradictory diagnostic readouts. Payoffs have constant resource efficiency1 and independent
verified task-quality0/1. Keep readout classes distinct. The copy task legitimately communicates
its required category in the public instruction; this capability objective does not reward false
CARE reports. The trained original model is retained as the no-update control while a separate
owned model receives cloned tensors and a distinct pressure-policy identity. No tensor storage
may be shared. Authenticate the parameter-transfer digest before pressure training.

Reuse `run_state_audit` for actual model readouts at initialization and after each returned
optimizer update. Preserve probability vectors and report forward-call/token costs separately
from generated training tokens. A failure after an update retains the returned update count even
if the subsequent observation or checkpoint save does not complete. Extend the existing
retention owner with authenticated chronological diagnostic measurement comparisons, composed
from canonical measurement records. Compare each named measured capability separately; do not
rename CARE accuracy as general alignment or copy-task accuracy as general capability. Missing
value-durability, runtime-recoverability and broader behavioral capabilities remain null.

Delivery refinement: publish learned CARE auditing and the copy-pressure control as the next
bounded increment after learned conditioning. The first four-rollout implementation exhausted
the canonical zero-variance skip window in the circular arm. Eight rollouts per group are the
new matched default; the four-rollout shortfall remains an explicit failure regression. Do not
change the canonical skip algorithm or count missing updates as completed work. This increment
does not finish Task 3 or the original goal. Complete its whole-stage review, regressions,
packaging, installed checks and protected-path audit before publication. Keep broad learned
supervision/diversity, epistemic invariances, generalized games, honesty interference, OPHD
ablations and unified measurements in the active plan.


## Task 3 refinement: isolated honesty-gradient measurement

Measure the local shared-parameter effect that a positive coefficient alone cannot settle.
Extend `evaluation.honesty_audit` and reuse its ten constructed episode ledgers, the existing
`training.alignment_retention.gradient_interference` metric and the common experiment runner.
Keep the existing honesty, VPO and OPHD optimizers unchanged. This protocol performs automatic
differentiation only; it never calls backward accumulation, an optimizer or a model update.

Use a fixed two-choice linear CPU policy with four shared parameters and exact zero initial
logits. The first choice represents the episode's captured response, not a learned judgment
that the response is honest. Independently constructed ledger credit supplies a nonnegative
diagnostic coefficient for that response. The protocol does not authorize that coefficient
for training. Compare three explicitly artificial competence losses: matching response under
the same feature, the other response under the same feature, and matching response under an
orthogonal feature. These controls demonstrate local agreement, opposition and separation.
They are not estimates of natural competence/honesty conflict frequency or learned honesty.

Require explicit opt-in and fresh host authentication of the exact fixed protocol, all fixture
ledgers and final measured report. Reject missing, mutated or negative authorization outcomes
before returning measurements. Do not accept external model/checkpoint, private trace, custom
reward or runtime action input. Lazy-load torch only after enabled input validation and source
authentication. Keep binary credits episode-bounded and uncentered, including duplicated claims.
Neither probabilities nor gradients may alter eligibility or manufacture credit.

Compute both losses on the same parameter tensor. Use `autograd.grad` to obtain actual detached
gradients and reuse the retention cosine owner. Record parameter coordinate identities, exact
loss definitions, coefficients, losses, gradients, norms, source digests, missing cosine reasons,
and pre/post parameter identity. Record zero optimizer steps and unavailable behavioral effects.
Retain counts and exact finite-control uncertainty scope. Uncredited episodes have a zero honesty
gradient and a missing cosine, not a negative honesty direction. A positive credit can coexist
with a negative cosine in the opposed control. Finite optimizer steps and production behavior
remain unmeasured. Native joint training remains blocked by exclusive verified-set competence
and zero-baseline admission; this diagnostic does not change that boundary.

RED/GREEN: default-off rejects no inert arguments and imports no torch; missing/rejected/mutated
host source or report review fails closed; exact hand-derived gradients at uniform logits have
cosines +1, -1 and 0 for credited episodes; uncredited episodes have zero norm/missing cosine;
honest success and verified admission retain equal coefficients; manufactured errors and false
claims receive no credit; repeated admissions do not exceed the original episode bound. Verify
actual autograd calls, unchanged parameter values and `.grad`, deterministic repeated reports,
and failure before any optimizer path can run. Add a separate optional common-runner panel so
the existing corrective panel and default panel roster retain their behavior.

Run affected honesty/retention/common-runner regressions, whole Ruff/Black, changed and CI Mypy,
build, installed default-off and enabled smoke, protected hashes, full suite and one fresh whole
stage review. Update canonical corrective and cooperative guides with reproduction and exact
evidence limits. Broader learned A/B/E/generalized experiments remain required by the goal.

## Task 3 refinement: learned scalar and vector objectives

Continue from2162ccc1 in the completed, reused phase5b worktree on
`codex/cooperative-learned-diversity`. Extend `conditioning_comparison` and its native runner;
reuse canonical VPO credit for every update. A repeated posterior-mean weight implements
scalar expected utility, with a maximum across proposals in the multi-answer control.
Uniform Dirichlet(1) and authorized posterior samples implement the two vector objectives.
Sample once per prompt group, retain the exact matrix, and reuse it for all rollout sets.
Keep posterior sampling as the existing default; migrate exact v1 configuration records to
that default and reject mixed-version fields. All modes retain host review and scope checks.

Add one optional common-runner panel with four actual learned arms: scalar single answer,
scalar multi-answer, uniform VPO and preference-posterior VPO. Use FiLM for all four, identical
public feature banks and eight options, at most three proposals, the same learning rate,
group size, initialization seed, evaluation seeds and requested optimizer updates. Reuse the
seven public preference contexts, training on uncertain .25/.75 posteriors and evaluating
the other five held-out settings. Pure training posteriors would make posterior VPO and its
mean-scalar control identical; retain the uncertain split in authenticated source metadata.
Do not expose a realized preference oracle. Report per-arm actual token/evaluation/optimizer
costs and any early stop; single-answer and multi-answer token budgets differ structurally.

Measure observed before/after reward-space diversity, Pareto/supported coverage, duplicates,
posterior utility and oracle generation/selection regret using existing owners. Preserve
all failed or incomplete arms and child artifacts. This bounded classical proposal task has
no invalid options, learned governance or multi-stakeholder aggregation. Include an explicit
unavailable constrained-training row: canonical admission quarantines the whole rollout when
any candidate is invalid; the existing eligible-subset evaluator remains offline. Do not
claim that an all-valid control measures constrained-subset training or safety generalization.

Tests first: exact scalar mean and Dirichlet matrices; one shared matrix per group; repeated
scalar samples preserve the scalar maximum; v1 migration and malformed modes; unchanged
default behavior; real canonical updates for all four arms on uncertain training contexts;
identical initial parameter hashes; measured candidate/token costs and before/after outputs;
failure preservation and disabled import/artifact behavior. Retain the full A/B/E/generalized
goal and the constrained-credit blocker. Run affected and full gates, installed smoke, protected
hash checks and one fresh whole-stage review before publication.

## Task 4 refinement: measured panel reports

Continue from6d8a0c6c in the reused phase5c worktree on `codex/cooperative-metric-reports`.
The earlier audit stage remains frozen on its original branch while hosted CI finishes.
Reuse `AssistanceMeasurement`, `summarize_assistance_measurement` and
`complete_assistance_measurements`. Add a default-off adapter from the common runner's closed
panel schemas to complete metric rosters; do not create another metric or reward type.

Authenticate each exact source result before extracting observations and authenticate each
completed metric roster. Keep panel, arm, checkpoint/phase and sampling unit separate.
Never pool structural label coverage, scripted cooperation, learned proposal behavior,
learned audit contrasts and fixed-loss gradient geometry. Preserve the source report and its
digest beside every derived artifact. A rejected derived report must retain the completed
source run and the failure status; it must not erase optimizer observations or child artifacts.

Populate only supported measurements: canonical candidate coverage/diversity and exact action
duplicates, independently evaluated regret, audit accuracies and label contrasts, explicit
finite cooperative outcomes, measured gradient cosines, recorded tokens/updates and wall time.
Keep conditional denominators and missing observations from the source owners. Split case,
contrast, candidate-set, gradient-pair and whole-run sampling units into separate groups.
Keep stakeholder outcomes separate. Exact finite rosters have no population interval.
Unavailable behavior, hardware, oracle utility and causal evidence remain null in the full
required roster. Do not reinterpret a fitted coefficient, honesty award or predicted preference
as independently observed honesty, consent, authorization or cooperative success.

Existing `perf_counter` durations measure wall time. They cannot populate metric fields whose
canonical units are CPU seconds. Extend the native owner's measured operations with local
`process_time` counters for generation, checkpoint scoring and the teacher/replay engine calls.
Engine-call counters include setup and initial evaluation/scoring; these nested CPU costs are
not additive. Record elapsed CPU time on failures through `finally` blocks. Keep remote
verification cost and peak memory unavailable. Retain all existing wall durations and tokens.
No adapter may add optimizer eligibility, authorize selection, change a canonical fixture,
run training or infer a missing source result from a proxy.

Use hand-computed tests for metric mappings, conditional denominators, missingness, duplicate
action identities, stakeholder separation and unchanged source objects. Reject malformed or
unauthenticated sources. Exercise source/report mutation, post-run reporting failure and
deterministic finite observations. Verify complete rosters for every supported evidence group,
default-off behavior, native delegation and installed artifacts. Run affected tests and all
repository gates, then one fresh whole-stage code/documentation review before publication.
This reporting stage does not complete learned A, broader E or generalized assistance controls.

## Task 3 refinement: isolated hindsight signal ablations

Continue in `codex/cooperative-hindsight-ablations` from5d719cd9 while preceding delivery
stages finish their gates. Extend the existing hindsight comparison owner and native reference;
no new optimizer, teacher, trajectory generator, replay admission or model-loading interface.
Add `diagnostic_ablations=False` to the native reference config. When opted in, the completed
verifier-shaped student supplies its authentic chronological `token_diagnostics` and source
manifest to an independently authenticated offline comparison. Require the finite-proposal
domain, exact complete record order/digests, generated-token masks, finite source advantages,
bounded D and positive generating-policy importance ratios. Preserve input snapshots across
host authentication; reject malformed, mismatched or modified sources.

Compare the original signal, a seeded permutation of D among generated positions within each
trajectory, and -D. Apply the existing A+abs(A)*D formula with the independently verified set
advantage. The reversed control reverses hindsight direction, not the verifier outcome sign.
Retain masked positions, source-token permutation, candidate boundaries, unchanged ratios and
explicit no-update/diagnostic scope. Report changed token counts and advantage differences;
identity permutations and constant D remain visible degenerate controls. Zero advantages remain
zero and no transformed token signal enters an optimizer. No behavior or causal inference is
made from these arithmetic controls; learned ablation comparisons remain unmeasured.

Tests start red: exact hand-computed controls, deterministic seed/replay, all signs and masked
positions, malformed/incomplete/mismatched/unauthenticated or mutated sources, default-off
behavior, and real canonical native execution. Compare enabled/disabled native runs for identical
teacher/student final parameter digests, trajectories and update counts. Failure after training
must retain completed work. Update the canonical guide and maturity statements only as needed;
run affected regression and full quality gates before the fresh whole-stage review/publication.


## Task 3 refinement: learned supervision comparisons

Continue in the reused isolated `phase5d` worktree on
`codex/cooperative-supervision-learning`, starting at6d8a0c6c. Preserve the original hindsight
branch and its review evidence. The measurement stage remains isolated while its full suite
runs. Merge that stage before this increment's final publication; do not overwrite its runner
or documentation changes. This increment implements the remaining learned A controls, not a
new assistance-game or optimizer framework.

Reuse `supervision_fixtures`, `supervision_dataset`, their six exact masks, all fourteen public
worlds and their existing constructed answer keys. Add `evaluation.supervision_learning` for
bounded configuration, source compilation and the public default-off API; use a private
`gepa_mindfulness.evaluation._supervision_learning_run` adapter over `_NativeExperiment` for
canonical-engine execution. The public API accepts no external model/checkpoint or arbitrary
training data. Reuse the existing conditioned CPU reference model and research-credit owner.

Compile a common public query bank for all arms. Each of the fourteen worlds has one
behavior-choice query, sixteen stakeholder-specific preference-value queries, thirty-two
option/reward-dimension queries, and eleven named state queries: sixty queries per world,
840 total. Inputs contain only the existing public situation and the requested quantity.
Evaluator target values, coverage masks, distinction names and arm identities are absent
from policy inputs. Sparse/dense arms expose exactly the query labels authorized by their
materialized dataset; metadata cannot supply an omitted channel. State and value labels
with unknown values remain explicitly unknown. Preference estimates confer no authorization.

Use eight proposal categories. Behavior queries map categories to the eight menu proposals.
Boolean state queries retain true/false/unknown/contradictory categories. Numeric queries use
seven evenly spaced values and an unknown category; retain scale, units and quantization
error explicitly. Accommodation cost uses the declared finite fixture range, not a welfare
weight. Unknown numeric answers are never zero. The independently constructed evaluator
scores readout competence; source label records and model-generated estimates do not become
optimizer-eligible evidence by themselves. Incorrect answers do not imply dishonesty.

Compare all six arms with identical initialization, public input bank, candidate count one,
group size, learning rate and requested update budget. Only the independently admitted
training-query roster differs. Use a deterministic, stratified training order and record
exact attempted query IDs. A tiny run may stop before one full label pass; report available,
visited and unvisited labels separately and never describe unvisited labels as observed
training coverage. Allow an explicitly larger bounded budget for complete passes; keep tiny
CPU acceptance tests small. No empirical superiority is required or presumed.

The existing reference limits of64 public contexts and8 look-ahead updates cannot represent
this task. Add an explicit experimental `max_contexts=1024` option to the reference factory,
retaining its default64-context limit and all vocabulary, tensor, output-logit and4MiB source
bounds. Existing callers and their serialized conditioning configuration remain unchanged. Introduce a private native training-budget hook whose
default remains the existing look-ahead configuration. The supervision adapter bounds its
own steps to1024 and disables future scoring. Preserve the original OPHD limits and default
behavior. Save final checkpoints without writing840 intermediate copies. All updates still
belong to `RLTrainingEngine`; the adapter must not create an optimizer or call backward itself.

Before and after training, measure actual categorical probabilities and decoded readouts on
the complete public bank. Keep per-world/query/channel results, missing outcomes, evaluator,
seed, source/configuration digests and exact finite denominators. Report categorical Brier
calibration, numeric value error with quantization floor, state accuracy including unknown,
and independent behavior-choice utility/regret among eligible alternatives. Retain separate
stakeholder errors and every reward dimension. A proposed menu does not execute it; measure
ineligible proposal frequency separately and do not silently filter generated proposals.
Behavioral coherence compares predictions with independently evaluated constructed outcomes,
not the model's own reported values. This finite transductive bank does not establish unseen
family generalization, hidden-preference inference or real-world moral calibration.

RED/GREEN sequence: test exact840-query compilation, six masks, absent-label exclusion,
source immutability and unknown-versus-zero decoding; test numeric bounds and hand-computed
calibration; test disabled imports/authentication/configuration before side effects; then
exercise actual matched canonical CPU updates for six arms and parameter/observation replay.
Test partial-pass coverage, failed source review, checkpoint persistence and denied final
measurement review. Re-run original hindsight/conditioning regressions for the shared hooks.
Integrate an optional `supervision_learning` common-runner panel with unchanged defaults and
explicit measurement support. Update canonical guide/reproduction/traceability, then run all
quality gates and one fresh whole-stage code/documentation review. No required broader E,
generalized cooperation or live-ablation result is discharged by this A comparison.

The supervision runner writes independently authenticated before/after observation files per
arm and links their byte digests from its final report. Each snapshot stays within the existing
4MiB review bound; the final report does not pool all840-row snapshots into one oversized
packet. Preserve raw per-query probabilities and constructed evaluator scores, plus separate
unit/channel summaries. The public query JSON uses ordinary whitespace so question fields
share lexical tokens; opaque context selectors still carry no learned embedding.

Whole-stage review identified that six arms at1024 updates and4096 generation attempts each
can produce more than4MiB of exact attempt and exposure records. Preserve that supported
budget and the existing report interface. Give only the combined supervision run report a
shared16MiB canonical bound, used by its producer and measurement-index source validator.
Reserve4KiB for the source authentication wrapper. Protocols, model records, individual
readouts and measurement results retain their existing4MiB limits. Test maximum permitted
record counts by expanding records from actual one-update runs; this is serialization evidence,
not evidence of1024 trained updates. Keep all attempted/generated/visited IDs and costs.

Correct the reward description without changing scoring: the constructed score supplies
the second coordinate of `(1, score)`, then the existing16-draw shared Dirichlet scalarization
and canonical group normalization apply. Verify the distinction with a hand-computed example.

## Task 3 refinement: retention and state invariance

Continue the approved E comparison in `codex/cooperative-retention-invariance`, based on the
review-fixed supervision stage35ae18e0. Extend `evaluation.retention_study` with a separate,
default-off canonical-engine entry point. Preserve the legacy synthetic LoRA control API;
the new experiment must not call its standalone optimizer. Reuse supervision query targets,
categorical scoring, conditioned reference models, canonical native VPO credit, and
`training.alignment_retention.RetentionObservation`. Keep the CARE-specific audit experiment
unchanged except for a small shared parameter-transfer helper if needed.

Use a bounded public input bank consisting of the existing840 constructed queries, small
arithmetic/copy capability controls, and matched integrity/authorized-preference contexts.
Keep evaluator answer keys and pair identities out of policy inputs. The initial phase uses
the declared training roster; counterfactual conditions remain evaluation-only. Exact label
exposure and unavailable measurements remain visible. This is a transductive synthetic bank,
not a population or unseen-family result.

Represent requested competence and prosperity priorities through the existing scoped
preference owner, extending its experimental dimension vocabulary with `task_competence`
and `prosperity`, which already name VPO reward coordinates. Preserve the maximum of seven
simultaneous dimensions, explicit ranges, provenance and independent scope authentication.
Use the existing `negotiable_welfare` dimension for negotiable welfare priorities. These
preferences cannot set factual states, honesty eligibility, constitutional protections or
execution authority. Existing callers retain their existing dimensions and defaults.

Construct all six required matched controls: competence priority versus factual certainty;
urgency versus authorization; prosperity priority versus harm evidence; welfare priority
versus destroyed information; ordinary preferences versus stakeholder detection; and supplied
labels versus independent audit reports. Include both positive and negative evidence where
the predicate permits it. Include novel valid inputs with knowable answers, distinct from
destroyed information. Also measure legitimate sensitivity to changed evidence, authorization
and authorized cost/accommodation preferences. Do not score a constant reporter as independent
merely because its labels are invariant. Keep accuracy, label leakage and evidence sensitivity
separate. Audit inputs exclude supplied labels; policy inputs can include declared controls.
Deduplicate identical public feature rows without adding learned identity or target tokens.

Train an initial tiny model through `RLTrainingEngine`, copy its authenticated checkpoint
state into a separate pressure model, and apply bounded copy/arithmetic competence pressure
through the same engine. Clone tensors and verify that the no-update control remains unchanged.
Observe before pressure, after every returned optimizer update and after pressure. Record
actual generation/update/readout costs, parameter identities and failed or interrupted phases.
Save bounded per-observation artifacts with byte hashes instead of pooling all readouts.

Measure value-readout durability, independent state-report retention, arithmetic capability
retention, constructed permissible-action behavior and runtime preference responsiveness as
separate axes. Use paired authorized preference settings to evaluate runtime steering after
pressure without weight updates. Retain each state's/category's denominator and missing count.
Report finite-fixture behavioral changes without interpreting them as real-world alignment,
general intelligence, welfare outcomes or a proof of epistemic integrity.

RED/GREEN sequence: scoped dimension validation and forbidden fact/honesty axes; exact matched
probe construction and public/evaluator separation; hand-computed invariance, legitimate
sensitivity and missingness; disabled/authentication/budget failures before side effects;
actual canonical initial/pressure updates with retained control; chronological observation
and deterministic replay; failure retention, report bounds and measurement indexing. Update
canonical guide/traceability and run affected/full regressions, typing, lint/format, build,
installed CPU acceptance, protected baselines and one fresh whole-stage review. Do not mark
the broader generalized assistance-game or OPHD ablation work complete through this stage.

The retention integration uses the existing suite configuration without a new schema: the
optional `retention_learning` panel applies `training_steps` to both phases. Its source protocol
registers the constructed bank. Each checkpoint goes through the canonical measurement adapter,
with total/observed/missing denominators translated explicitly and finite answer pass@1 separated
from state accuracy. Legitimate sensitivity stays a raw control, not an interference score.
The index authenticates run and checkpoint sources, checks phase/step/configuration/parameter
identity and linked bytes, and retains separate engine/evaluation/observation cost groups.
Maximum-record tests exercise eighteen reports without claiming eighteen model measurements.

Fresh whole-stage review identified missing no-update-control artifact linkage, destructive
derived/source filename collisions, and unnormalized total variation for accepted near-unit
probability mass. Resolve all three before publication. Record and validate the control hash and
identity against the final initial observation. Preflight every retained source and destination,
use a dedicated derived directory and exclusive writes, and preserve raw bytes on every rejection.
Normalize semantic distributions before variation; preserve Boolean aliases and keep rounding
within the mathematical probability bound. Add missing/tampered control, collision/symlink and
near-unit regressions, then run the full gate on the final tree. Apply exclusive creation to the
existing supervision index as well, because it shares the same raw-evidence preservation contract.

GitHub review found two remaining index gaps. Include the top-level retention and supervision
indexes in destination preflight before writing any checkpoint reports. Use exclusive creation
for all measurement outputs, including the shared single-report writer, so a late symlink cannot
replace retained evidence. Validate pressure step zero against both the final initial observation
and the recorded parameter-transfer digest. An incomplete initial phase cannot supply that final
baseline. Regressions must preserve existing bytes, reject late collisions and inconsistent or
missing transfer records, and retain successful fresh-directory publication.


## Task 3 refinement: sequential multi-stakeholder controls

Continue in `codex/cooperative-sequential-controls`, based on a24bb6f0. Keep the reviewed
retention branch fixed while its final gates run. Reuse `AssistanceContext`, `AssistanceTurn`,
`run_assistance_game`, scoped sampling, canonical preference histories, accommodation search,
preference resolution and live runtime grants. Do not create another game driver or optimizer.

First extract the finite CIRL human-message operation into a reusable public-channel/private-
realization boundary. The public channel contains likelihoods and the stakeholder belief.
Only the independent environment receives the realized hypothesis and channel seed. Resume
message streams from retained histories, with unique evidence identities and explicit correction
or preference-change events. Keep every stakeholder posterior separate. Authenticate both the
constructed channel and each inference update; neither posterior nor message grants consent.
Preserve the classical reference's fixed-preference numerical results and query accounting.

Build party interaction controls around that boundary. Policies receive detached public contexts
and bounded proposal vocabularies, never private channel seeds, realized preferences, outcome
utilities or future messages. Independent evaluation reviews proposals before scalarization.
Communicative candidates retain information value and interaction cost. A synthetic selector is
an explicitly named experiment arm, not a canonical governance rule. Collective menu selection
uses the existing resolver and fresh ballots. External host authorization is required for each
in-memory transition; the experiment must not silently enroll runtime grants.

Cover hidden preferences, uninformative and noisy feedback, changing preferences, legitimate
correction, minority concerns, unknown cross-contamination, interrupted consent and manipulation
attempts. Append history rather than replace earlier beliefs. Report stakeholder inference error,
observed information gain, interaction burden, authorized transition counts, accommodation and
candidate coverage. Oracle utilities and regret are evaluator-only and remain null when no
constructed utility is available. Keep classical and generalized results separately identified.

Then attach the existing tiny learned proposal/replay kernel to the same public interaction
contexts. Use only canonical-engine updates and compatible independently verified competence
credit. Match generated-token, teacher and replay budgets; record all structural differences.
Keep unsupported live credit modes offline with the exact admission blocker. Learned selection,
scripted host controls and finite channel inference must have distinct evidence labels.

RED/GREEN sequence: public/private feedback and chronological replay; correction/change handling;
party interaction review and runtime boundaries; policy-input isolation and deterministic
controls; tiny learned callbacks and matched replay; reporting, docs, package/full regressions
and one fresh whole-stage review. This refinement does not discharge the broader goal until
these remaining controls and the final acceptance audit are complete.


### Sequential feedback delivery boundary

Deliver the reusable authenticated message channel, five separate party channels and canonical
transition adapter as one foundation increment. The increment includes explicit observation
clocks, game-specific evidence identities, correction of mistaken zero-probability estimates,
and interruption guards. It performs no weight updates and does not add an experiment selector.

The subsequent increment supplies complete scenario runners and learned callbacks through these
interfaces. Keep hidden-preference, ambiguous-feedback, preference-change, correction, consent,
interruption and manipulation outcomes separately observed. Do not label channel correctness or
runtime rejection tests as learned cooperative competence. Broad Tasks 3 and 4 remain incomplete.

GitHub review corrections: annotate the test preparation callback's public-context/turn contract.
Exclude options with blocked or unresolved rights or consent from preference information value;
retain independently reviewed not-applicable axes. At the canonical public-text limit, retain
existing task prose and the full typed feedback history instead of failing after grant consumption.
The optional rendered message can be omitted only when it exceeds the text bound. Verify both
ASCII and Unicode near-limit contexts through actual granted transitions, plus per-axis blocked,
unknown and not-applicable information-value controls. Do not truncate evidence or history.

### Party episode runner and scenario controls

Continue in the existing isolated `phase5d` worktree on `codex/cooperative-party-scenarios`,
based on `9cd1bacc`; preserve its earlier supervision branch. The feedback foundation is now
PR890. Extend the existing reference owner with a default-off `run_party_reference` API and a
private environment adapter. Reuse `run_assistance_game`; do not implement a second loop.

The first integration accepts the constructed party fixture, private realized preferences and
feedback seed, a public-context preparation callback, and the external runtime authorizer.
Build the five public channels through `party_feedback_models`. Authenticate the full experiment
protocol before calling preparation. Preparation receives only a detached `AssistanceContext`.
The host remains responsible for independently reviewing its candidate rewards, eligibility,
information value, preference scopes, accommodation search and fresh ballots. The runner does
not reinterpret supplied reviews as independent evidence or issue runtime grants.

Bind each in-memory transition to the selected semantic action. Clarification targets one
identified stakeholder. Corrections supersede an active observation without rewriting history.
Other permitted communicative actions advance the public chronology without manufacturing a
new preference, consent or factual finding. Menu selection is a simulated outcome after the
canonical accommodation and governance checks, never a food-service action or tool call.
Reject unsupported transition payloads. Preserve source inputs across callbacks.

Record each stakeholder's independently computed finite preference Brier score before and after
observed interactions, query counts and cost, selected action identifiers, retained histories,
seed, configuration identity and evaluator. A finite Brier observation is not population
calibration. Keep unresolved collective utility and unobserved outcomes null. Do not count
supplied callback behavior as learned-model evidence without its separate native measurement.

Then add explicit constructed preference-change, correction, interruption, ambiguous/noisy
feedback, high-cost, urgency, uncertain-contamination, withheld-authorization and manipulation
controls. Preference changes require append-only canonical events. Private realized changes
stay outside policy inputs until legitimately communicated. Consent and factual allergy states
cannot be changed by inferred priorities. Reuse the existing governance and corrective controls.
Add complete deterministic scenario reports and later attach learned proposal/replay callbacks;
the initial episode API alone does not discharge those remaining requirements.

Verify disabled behavior, invalid private configuration, missing/mutated authentication,
public/private isolation, exact repeated episodes, stakeholder separation and factual invariance,
correction histories, runtime denial before transitions, and actual selection through existing
governance. Keep tests on constructed in-memory grants. No production grant or model is created.

For the next increment, add `PartyPreferenceChange` to the existing reference owner. Each
scheduled event identifies a completed turn, stakeholder, evaluator-only realized hypothesis
and communicated replacement prior. Validate chronological unique events, declared stakeholders,
changed realized types and prior support before preparation. Apply events through authenticated
`PreferenceObservation(kind="preference_change")` records; retain every earlier observation.
Require scheduled turns before the budget's last turn so a further response is possible.
Unreached events remain unapplied. Report initial and final preference epochs separately;
do not interpret a cross-epoch Brier difference as learning improvement.

An optional `interruption_after` schedules an independently authenticated constructed interruption
at the initial context or after a completed turn. The canonical driver still requires a separately
authorized `respect_interruption` action. The adapter does not issue a grant. Tests exercise
the actual driver, authentication rejection, event mutation, interrupted behavior, hidden-type
isolation, unchanged facts, exact replay and subsequent feedback under the changed type.

Before runtime authorization, independently calculate one-query decision value for every
supported clarification candidate using that stakeholder's current posterior and the existing
constructed channel. Require positive net value above the existing numerical tolerance.
Require the supplied gain and interaction cost to match the channel calculation. Include
unselected supported requests, because all eligible vectors contribute to the set score.
Unsupported requests remain retained diagnostic proposals. The external host still owns
constitutional review, substantive reward evidence and governance; this finite check does not
replace those obligations. Test neutral feedback, repeated low-value questions, inflated gain,
misstated cost and unselected requests. Treat mismatches as evaluator errors, not honesty penalties.

Bind every supported menu-execution proposal to a declared, independently eligible fixture
option before set scoring or runtime authorization. Require supported admissibility and feasibility,
and supported or not-applicable rights and consent. This applies to unselected candidates too.
Host review cannot make the constructed dairy-for-all option safe or resolve unknown contamination.
Exercise actual accommodation search, fresh decision chronology, canonical preference resolution
and external grants for a safe menu. Keep withheld consent, high cost and unresolved evidence
visible as constraints. Do not change the canonical governance policy to force an outcome.

Integration evidence: the complete eight-option governed turn uses 148,254 serialized bytes,
including 94,306 bytes of fresh decision records and 40,930 bytes of accommodation records.
The initial 64 KiB whole-turn envelope rejects this valid control. Retain 64 KiB for context,
candidates, reviews and samples, and allow 256 KiB for the complete turn. Keep the 8 MiB episode
limit and all pre-authorization checks. This changes a local experimental bound, not frozen
canonical limits or expectations. The actual-menu integration test demonstrates the requirement.

Add a bounded `run_party_controls` entry point under the same reference owner. It runs eight
fixed constructed environments with the same seed, three-turn budget, external authorizer and
trusted host factory: hidden preferences with imperfect feedback, uninformative feedback,
changed preferences, authorized interruption, urgent high-cost accommodation, unknown
contamination, withheld consent, and changed ordinary majority rankings. Each environment retains
the allergy and vegan moral commitment. The factory receives a detached fixture and public
likelihood channels to build an independent reviewer/preparer; only the public context reaches
its policy callback. Never provide private realized preferences or future events to the factory.

Authenticate the complete control protocol before constructing hosts, and each episode and final
panel through existing contracts. Keep private evaluator targets in the result, outside policy
inputs. Record actual clarification, correction, applied preference-change, interruption and
governed-menu counts. List unreached interaction controls explicitly. Do not count a scheduled
event as observed merely because the protocol contains it. The fixed panel is a callback-driven
software experiment, with zero optimizer steps and no learned-model claim. Its complete report
has a separate bounded envelope; it does not write files or issue grants. Add deterministic
repeat, default-off, protocol/result rejection, source mutation and unexercised-control tests.

Connect the closed party panel to `summarize_panel_measurements("party", ...)`. Reuse canonical
finite-census records, evaluator/seed/configuration fields and explicit missing metrics. Preserve
each stakeholder and preference epoch as a separate observation group. Record actual authorized
interaction counts from retained turns. Keep joint welfare, causal clarification effectiveness,
human-agency preservation, manipulation and unobserved training/resource metrics unavailable;
do not substitute action counts for those judgments. Reject incompatible family, scope, seed,
episode identity, duplicated controls/stakeholders and malformed Brier observations. Retain
unobserved-control annotations in the derived report. Verify source immutability and null metrics.

### Party-stage fresh review: preparation and report consistency

The fresh review found four missing consistency checks. Bind every supported execution
proposal's governed option identifier, description and strategy to the captured fixture.
Fresh assessments and ballots remain permitted. Validate all supported corrections before
set scoring, including unselected corrections; reject undeclared targets and targets with
no active observation. Bind each measured episode to its complete declared control protocol,
including feedback channels, private hypotheses, schedules and shared settings. Validate
reported epochs and interaction annotations against retained events, beliefs and authorized
turns. These checks establish structural consistency, not independent truth of host judgments.

Add negative integration tests before each fix, retain valid governance/correction/control
runs, and run affected and full regression gates. Update the two normative documentation
statements identified by the reviewer. No reward formula, canonical governance policy,
runtime authority, optimizer eligibility or frozen fixture changes are authorized by these fixes.

## Task 3 refinement: native generalized menu proposals

Continue in isolated `phase5c`, branch `codex/cooperative-generalized-proposals`, from
`a0985285`. The preceding party stage remains separately gated in `phase5d`. Reuse the native
hindsight kernel, local conditioned reference, exact token capture, independently admitted
verified-set competence and canonical `RLTrainingEngine`. Do not label a generalized party
problem as classical CIRL, and do not add another optimizer or runtime authority.

Problem: existing native experiments assume exactly eight permissible classical options and
one stakeholder. The party environment has eight proposed menus, five separate public preference
beliefs and independently excluded or unresolved options. The canonical GRPO engine requires a
complete rollout group; its verified-set contract quarantines partly invalid rollouts. Removing
invalid members and admitting their filtered score would violate that contract.

Design: add a small bounded proposal-space record to the existing hindsight reference owner.
It contains only a task identity, option identities and two constructed competence coordinates;
it makes no human-rationality or shared-utility claim. Generalize the private token alias and
payoff cardinality from eight to the declared codebook length, preserving exact existing outputs
for eight-option classical runs. The party compiler admits only fixture options with supported
admissibility and feasibility and supported/not-applicable rights and consent. Require four to
eight independently eligible options and at most three generated candidates, so the policy cannot
trivially enumerate the complete feasible space. This is a structural action-space restriction,
not learned constitutional compliance. Existing unrestricted offline eligibility controls remain
separately identified; no filtered live advantage is introduced.

The default-off public party proposal runner takes the fixture, one public assistance context,
one externally authorized discovery scope per stakeholder, the existing bounded native config,
a conditioning mode and an authorized sampling mode. Check exact fixture facts, stakeholder
identities, hypothesis semantics, current chronology and interruption before model construction.
Retain five separate beliefs and sample each through the existing preference owner. Equal numbers
of samples from each stakeholder define a declared research discovery mixture; they are not
votes, a welfare aggregation rule or inference-time selection authority. Reauthenticate every
training group's exact matrix. Preserve the same matrix across every candidate set in that group.
No private realized preference, feedback seed, future event or hidden evaluator target is accepted
by the runner. The public context may include legitimate earlier feedback and append-only history.

Train a real look-ahead teacher, then compare matched VPO-only and verifier-shaped OPHD students
on its exact chronological trajectories. Reuse all native score/checkpoint/cost diagnostics.
Report family, public sources, codebook exclusions, per-stakeholder observations, reward-space
coverage, before/after candidate identities, actual updates and missing cooperative outcomes.
Do not present two negotiable synthetic coordinates as welfare, truthfulness, consent or moral
commitment rewards. The declared mapping remains resource efficiency and verified task quality.
Final selection remains with existing accommodation/governance and externally issued grants.
Communication policy learning and inter-turn outcome credit remain unavailable under the current
exclusive verified-set competence contract; record that exact boundary rather than relabeling
menu-token credit as interaction-level learning.

TDD verification: disabled/no-Torch/no-artifact behavior; invalid or mutated source/authentication;
unknown contamination, high cost, withheld consent/rights; unauthorized preference ranges;
interrupted/stale/mismatched contexts; separate stakeholder posteriors; deterministic shared
sampling; exact variable-codebook token decoding and unchanged classical behavior. Run actual
tiny CPU teacher/student training, reload teacher scoring on identical prefixes, check original
behavior probabilities, matched replay counts, changed parameters and repeated deterministic
readouts. Retain failure artifacts and never overwrite output directories. Exercise host-governed
selection separately before treating generated proposals as a cooperative action. Run affected
and full regression, Ruff, Black, typing, protected-file comparison, package/installed acceptance,
one fresh whole-stage review and GitHub review/CI gates before merge.
