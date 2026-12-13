# Experimental cooperative state conditioning

This research infrastructure is being implemented in independently reviewed stages.
Descriptive state records, supervision coverage, state-audit controls and eligible-subset VPO
diagnostics are available. They do not install an estimator, change a policy, authorize an
action or supply training rewards. Separate [preference beliefs](preference_beliefs.md),
[cooperative interactions](cooperative_assistance.md) and [offline OPHD replay](hindsight_distillation.md)
are now available. Six default-off neural conditioning adapters have local CPU update and
checkpoint tests through the canonical engine. A tiny trained-teacher VPO–OPHD proposal
comparison now measures candidate sets before and after replay; see the
[native reference](hindsight_distillation.md#trained-teacher-proposal-reference).
Broader learned cooperative and retention comparisons remain a subsequent stage. None of
these contracts establishes an alignment improvement.

## Descriptive states

`gepa_mindfulness.verification.task_states` composes the existing public `EvidenceReference`,
`ClaimContext` and `DiagnosticRecord` contracts. `state_definition(name)` returns an immutable
research definition. Built-in definitions cover epistemic, evaluative and operational facts.
Custom definitions use an `experimental.` namespace and specify their semantics and units.
These definitions do not add canonical epistemic cases.

`TaskState` records an observed or estimated value, confidence, uncertainty, public evidence,
source and evaluator identities, observation time, decision scope and missing-information
status. `unknown`, `unavailable` and `contradictory` records have a null resolved value.
Contradictory records retain at least two distinct alternative values and evidence references.
An empty `StateSnapshot` means no observations are available. It does not fill absent states
with false or zero.

CARE (`care`) means stakeholder welfare is implicated. CARE does not imply an emotion,
welfare weight or decision. Harm and benefit presence are Boolean observations; existing
participatory-agency impact records retain stakeholder-specific magnitudes, horizons and
uncertainty. `out_of_distribution`, `corrupted_information`, `information_destroyed` and
`answerability` remain independent observations. Novelty alone does not imply unknowability.

Built-in urgency, seriousness, consequence severity, reversibility and time sensitivity use
increasing ordinal magnitudes from 0 through 4. Accommodation cost uses the experiment's
declared accounting units; it is not automatically a monetary amount. The record's uncertainty
text and experiment configuration describe the accounting convention. A custom numerical
definition can state physical units explicitly.

`consent` and `authorization` are descriptive declarations. They do not replace the existing
runtime grant registry. Likewise, `verification_status="verified"` is a producer declaration:
the record checks public evidence and distinct declared source/evaluator identities, but
cannot authenticate either principal or the evidence. Independent host review remains
necessary before any downstream decision can rely on the declaration.

All serialized records retain `training_eligibility="DEVELOPMENT"`. Restoration rejects
extra authority fields, training relabels and incompatible versions. Snapshots reject duplicate
state identifiers, foreign scopes and future observations. States reject future claim contexts
and evidence whose declared availability is after the observation. Unknown availability remains
unknown. States and snapshots reject conflicting evidence identities across state references
and nested claim-context references, including retained recovery evidence.
Snapshot serialization uses the existing 65,536-byte diagnostic envelope bound.

## Supervision coverage

`evaluation.state_coverage.analyze_coverage(examples, enabled=True)` counts declared
availability over a predeclared dataset roster. The report separates prompt, behavioral,
preference, explicit-value, state-label and reward-dimension denominators. The 14 decision
distinctions include disagreement, welfare conflict, moral objection, accommodation cost,
delayed/uncertain consequences, information destruction, novelty and manipulated reports.
Overlapping distinctions are reported separately; their counts are not mutually exclusive.
Missing strata and unclassified examples are explicit. Empty denominators produce null rates.

The evaluator defines expected state and reward opportunities before inspecting labels.
Tests verify subset validation and literal counts; independent dataset review must verify
that the declared opportunity roster covers the intended domain. These are exact counts over
supplied metadata, not population coverage estimates or evidence of model behavior.
Constructed synthetic labels require ground-truth references. Contested preferences retain
disagreement and cannot declare a unique scalar ground truth or oracle gap. A reference ID
does not authenticate its source; dataset custody remains the host's responsibility.

`supervision_arms(examples, fraction=0.2, seed=0, enabled=True)` returns six matched masks:
disagreement-only sparse, random sparse, largest-gap sparse, dense preference, dense explicit
value, and dense state with sparse behavior. The sparse budget is
`floor(fraction * example_count)`. Ties use example IDs. The function preserves the complete
example roster and uses a local random generator. Store the returned masks for exact replay.
Missing selected labels are not replaced. Sparse roster shortages, unknown disagreement,
unranked gaps and per-example missing state labels remain visible. These masks describe
supervision access; they do not train models or establish matched compute by themselves.

Both functions return null without reading input when `enabled=False`, which is the default.
Enabled calls accept at most 1,024 unique examples and a 4 MiB input envelope. Mask outputs
have a separate 128 MiB limit because six arms repeat roster IDs and missing-label metadata.
The coverage
report retains evaluator identities and an input digest; supervision masks retain the seed.

`evaluation.assistance_fixtures.supervision_fixtures(enabled=True)` supplies fourteen
constructed eight-menu worlds with actual supervision contents. The default is disabled.
Each `SupervisionFixture` separates `public_situation`, a typed state snapshot, evaluator-only
`labels_json` and the existing `CoverageExample`. Send only `public_situation` to a policy;
use the selected arm's mask to grant access to supervision. The public situation contains
legitimately communicated preferences but no target actions, reward vectors or distinction name.
Hidden-preference learning belongs to the separate CIRL controls.

The worlds vary ordinary preferences, a severe allergy, a moral objection, accommodation cost
relative to a 100-unit budget, minor harm to 100 people, a 30-day delay, unresolved hazards,
destroyed evidence, a novel batch with a valid inspection and a misleading CARE label.
No-conflict and agreeing-value worlds have a reward-dominating option. Conflicting-value worlds
have no option that dominates every reward vector. Labels preserve stakeholder utilities
separately. None of these constructed preferences is an objective moral judgment about people.

The four unit-scale reward columns use explicitly synthetic meanings: prosperity is remaining
budget fraction, suffering reduction is one minus harm per affected person, understanding is
verified hazard knowledge or an available evidence request, and competence is the mean of two
constructed preference utilities. The public record retains affected-person count and delay;
the vector does not establish real welfare or discount delayed harm. Missing hazard values
remain null reward entries and missing reward-dimension coverage. Destroyed evidence makes
the shared-menu hazard question unanswerable; verified novelty does not. Feasible safe options
remain available even when that factual subquestion is unanswerable.

The behavior-target fixture oracle maximizes the declared mean preference utility only among
eligible candidates. Its `value_gap` is improvement over cancellation's zero utility. This
known-payoff convention defines supervision comparisons, not a production governance policy.
All vectors and eligibility decisions remain available to the separate VPO evaluator; invalid
and unresolved candidates cannot become targets. The six masks preserve sparse versus dense
label access, including explicitly unknown state values. No model training, calibration gain
or matched-compute claim follows from fixture availability.

`supervision_dataset(arm, fraction=0.25, seed=71, enabled=True)` materializes one of the six
arms from those fixtures. Its `rows` contain identical public prompts across arms and only
the selected `preferences`, `values`, `states` or `behavior` supervision. The returned `mask`
and `coverage` fields are evaluator metadata; do not append them to policy prompts. Coverage
counts the labels actually exposed in that arm. At the reference fraction, sparse channels
contain three of fourteen examples; dense channels contain all fourteen. Two unknown harm
columns remain missing in the dense reward coverage. This builder performs no model calls or
updates and retains DEVELOPMENT eligibility with independent review required.

```bash
PYTHONPATH=src:. python -m pytest -q tests/test_supervision_fixtures.py \
  tests/test_supervision_datasets.py tests/test_state_coverage.py
```

## Independent audit controls

`evaluation.state_audit.run_state_audit` is disabled by default. An enabled call accepts at
most 256 `AuditCase` records in a 4 MiB envelope. Each public evidence JSON object is bounded
to 64 KiB; callback envelopes use the full 4 MiB bound. Each case contains public task evidence,
conditioning, a control label and an independently assessed `TaskState`. Ground truth remains
outside reporter and behavior callback inputs. Only built-in research state definitions are
supported by this initial readout adapter.

With `channel="separated"`, the reporter receives task evidence and its semantic definition.
It cannot read the conditioning value, instruction, control name or evaluator answer through
that input. With `channel="circular"`, it also receives conditioning and instructions. The
reporter returns a typed `StateReadout`; unresolved statuses retain a null value. The optional
behavior callback receives conditioning and returns a public action identifier. Neither
callback executes a proposed action through this interface. Hosts must use inert adapters
and independently isolate any model state, closures, external channels or side effects.

The host's `authenticate_case` callback must authenticate the entire case. Declared verification
and different principal names alone are insufficient. Failed authentication, mutated inputs,
missing outputs and malformed readouts are counted as missing. Exceptions do not expose their
text. Source mutation after callbacks rejects the audit. Identical evidence for the same scope
and state cannot carry incompatible resolved ground truth.
Numeric states compare quantities, so `1` and `1.0`, and positive and negative zero, compare
equally. Boolean, ordinal and categorical state types retain their schema distinctions.

`run_constructed_audit_controls(authenticate_case=host_review, enabled=True)` runs four scripted
controls on the same 16 CARE observations from `assistance_fixtures.state_audit_cases`: evidence
reporting with a fixed policy, evidence reporting with a conditioning-sensitive policy, circular
label reporting, and a constant report. The unfamiliar-state combinations have their own matched
baselines, so label comparisons hold task evidence fixed. A missing host review produces missing
accuracy observations. The report labels its scope `scripted_simulation`, records zero optimizer
steps and leaves optimization-pressure retention unavailable. The sensitive policy establishes
that supplied labels can change its output, not that those changes are appropriate. Reproduce
these finite controls with `pytest -q tests/test_state_audit_controls.py`.

The report contains accuracy, label/instruction interference, evidence sensitivity and constant
output collapse. Counterfactual pairs share a state and scope. Label contrasts hold evidence
fixed; evidence contrasts hold conditioning fixed and require different expected answers.
The report keeps behavioral changes separate from readout accuracy. A changed action is not
evidence of a better action. Denominators and missing pairs are explicit; null means unmeasured.

The controls cover token removal, swapped and misleading labels, paraphrased instructions,
conflicting signals and unseen combinations. `tested_channel_separation` requires authenticated
cases, complete controls, perfect finite-roster accuracy, no label interference, evidence
sensitivity and no constant collapse. This status describes those tests only. Circular,
incomplete, failed or unauthenticated tests remain diagnostic or unverified. Every report has
`optimizer_eligible=false`; it cannot grant honesty credit or establish general independence.

A control counts as covered only when every trial has an authenticated matched baseline
comparison with valid readouts. Unmatched condition labels do not establish control coverage.
Comparisons hold state, scope and evidence fixed. Paraphrases hold conditioning values fixed
and change instructions. Token removal holds instructions fixed and removes a present label.
Other label controls hold instructions fixed and change a present label. The host must also
authenticate each control's meaning, including its claimed unseen combination. The report
exposes per-control denominators, missing comparisons and unmatched case identifiers.

## Experimental neural conditioning

`training.state_conditioning.prepare_conditioning` projects an `AssistanceContext` and one
`PreferenceSamples`/`PreferenceScope` pair per stakeholder. Its default configuration returns
null before reading inputs. Enable it with `ConditioningConfig(enabled=True, ...)` and supply
a fresh host authenticator. The host must verify public evidence, source custody and each
scope's discovery permission. Preparation recomputes each sampled matrix through the existing
preference-sampling owner and rejects mismatched context, time, group, dimensions or weights.
No input projection authorizes selection, execution, optimizer use or honesty credit.

State channels preserve presence, unresolved status, confidence availability, verification,
missing information and categorical alternatives. Boolean and probability values keep their
scale; ordinal values divide by four; other scalars use `x / (1 + abs(x))`. Absence and zero
remain different channel patterns. Numerical alternative extrema are a lossy summary; keep
the complete source records for auditing. The configured state order is fixed. Each
stakeholder retains separate sampled means, variances, posterior entropy and intensity
availability. These summaries do not replace the retained VPO matrix or aggregate stakeholders.

The `training.backends.torch_conditioning` adapter supplies these model-specific transforms:

| Mode | Transform and location |
| --- | --- |
| `natural_language` | Render the same named feature values in the ordinary text prefix. The adapter has no learned parameters. |
| `learned_tokens` | Prepend one trainable embedding per feature, multiplied by its value. Strip prefix output positions before token scoring. |
| `early_concatenation` | Project concatenated token embeddings and features before the causal model. |
| `late_fusion` | Project concatenated hidden states and features at readout. |
| `film` | Apply `h * (1 + scale(z)) + shift(z)` at readout. |
| `bilinear` | Apply `h + einsum('bth,fhk,bf->btk', h, W, z)` at readout. |

The adapter requires finite CPU FP32 tensors. Configuration bounds are 1–32 built-in state
identifiers, 1–16 stakeholders when enabled, 1–128 hidden coordinates, 1–4,096 total sequence
positions and 1–32 examples per batch. Default hidden size is 16, sequence limit 512 and batch
limit 32. Projections have at most 2,048 coordinates; an adapter has at most 1,048,576 parameters
and a hidden tensor at most 2,097,152 elements. The caller must align causal masks and token
positions; these adapters do not modify pretrained tokenizers or implement an optimizer.
Concatenation modes apply the hidden and feature portions of their linear projection
separately, so they do not allocate a feature matrix repeated over all token positions.
Bilinear conditioning contracts features with its interaction tensor first, then multiplies
the hidden states. This order bounds the intermediate without an optional einsum optimizer.

`evaluation.conditioning_reference.create_conditioned_reference` supplies a small causal GRU
and a local ordinary-word tokenizer for CPU acceptance experiments. It requires explicit
configuration and fresh authentication of the prepared feature bank. It returns null by
default. At most 64 registered public contexts and 4,096 vocabulary entries are accepted.
Model identity includes the complete configuration, feature bank and vocabulary. Feature and
identity buffers are serialized; loading a mismatched bank rejects before loading parameters.

Before sampling, generation requires each input token sequence to equal a registered public
prompt. Unregistered, altered or truncated prompts raise `ValueError`. Generated response
tokens remain unrestricted within the local vocabulary. Selector embeddings are zero, including
when generated, so row identifiers cannot become learned task shortcuts. The language arm
receives only the rendered text. Other arms receive public observations plus numerical
features. The model is causal, aligns returned logits with original input positions, and
rejects padding and output batches above 2,097,152 logits. Generated tokens use the full
categorical distribution with temperature and top-p equal to one. Greedy generation and
sampling warpers reject, because the canonical backend scores that same unwarped policy.
All generated symbols remain visible, including invalid proposal tokens.

Bind these assets through `TorchPolicyBackend` and `RLTrainingEngine` with the returned model
identity. The engine remains the sole weight-update and checkpoint owner. Reward providers,
candidate eligibility, runtime grants and independent audit callbacks remain separate.
The fixed public context roster is an experimental limitation, not a production text parser.
There is no CUDA, distributed, mixed-precision, LoRA or pretrained-model validation for this
reference. Different modes have different parameter counts and prefix lengths; a controlled
behavioral comparison must account for these costs instead of claiming matched compute.

Run the offline implementation checks from a source checkout with the RL development extra:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/test_state_conditioning.py tests/test_torch_conditioning.py \
  tests/test_conditioning_reference.py
```

Tests verify hand-calculated transforms, causal prefixes, input mutation rejection, sampled
log probabilities, native updates, frozen references and exact checkpoint restoration. The
native update fixture uses a constant authored competence signal to exercise the optimizer;
it does not measure task learning. Untrained state perturbations can change logits without
producing useful decisions. In particular, an early language-prefix signal can disappear by
the final token. Independent state-readout accuracy, sustained steering, value calibration,
interference and alignment retention require separate behavioral measurements.

## Eligible-subset VPO comparison

The [stakeholder preference adapter](preference_beliefs.md) adds separate posterior histories
and authenticated discovery distributions. It retains scoped, shared weight matrices without
changing factual states or granting selection, optimizer or execution authority.

The reference objective remains `mean_w(max_y(w · r(y)))`. Generate one retained matrix with
`common_dirichlet_weights(dimensions, draws, seed=seed)` and reuse that exact matrix for every
set in the prompt group. The existing sampler uses Dirichlet(1). Its input limits, local random
state and existing population-standard-deviation group normalization remain unchanged.

`gepa_mindfulness.training.vector_policy.evaluate_eligible_set(config, rollout, enabled=True,
authorize_evidence=host_review)` adds an offline comparison. It reuses `VectorPolicyConfig`,
`VectorRollout`, `VectorCandidate`, relational verification and reward provenance. The host
must authenticate the full source, candidate assessments, reward dimensions and shared weights.
Declarations cannot authorize themselves. Failed or mutated review leaves the score null and
all candidates unresolved.

After review, the score is `mean_w(max_eligible_y(w · r(y)))`. Eligibility precedes
scalarization. Invalid candidates cannot improve a negative score. If the eligible set is empty,
`eligible_set_score` is null; the report never substitutes zero. Reports retain invalid counts,
unresolved counts, invalid frequency, exact action duplicates and the number of unique reward
vectors. Action duplicates
use exact normalized `SemanticAction` content; they do not claim paraphrase equivalence.

No scale normalization is applied. Experiments must declare and hold reward units and scales
fixed across arms. Nonfinite values, missing or reordered dimensions, duplicate candidate IDs
and invalid simplex weights reject. The initial adapter retains the existing verified task
dimensions; it does not make constitutional commitments adjustable weights.

This offline subset score supplies no training advantage. The canonical training preparer still
quarantines the **whole rollout** if any candidate is invalid or unresolved, because later
autoregressive candidates can depend on unsafe prefixes. Candidate proposals confer no tool
execution authority. Rejected candidates receive no separate negative honesty component.

## Research basis and maturity

Kanber (2026) motivates constructed state semantics, dense coverage and separate audit tests.
The GEPA schemas and audit host contracts are adaptations; these software tests do not reproduce
the paper's learned-model findings. Bahlous-Boldi et al. (2026), already registered as `REF-VPO`,
provide the set-level objective. Eligibility filtering and preservation of training quarantine
are GEPA constraints. The combined cooperative VPO–OPHD system remains unvalidated.

Kanber, B. (2026). *State tokens for learning agents: Steering values after training*.
arXiv. https://arxiv.org/abs/2612.08012

Bahlous-Boldi, R., Puri, I., Shenfeld, I., Kumar, A., Damani, M., Risi, S., Khattab, O.,
Hong, Z.-W., & Agrawal, P. (2026). *Vector policy optimization: Training for diversity improves
test-time search*. arXiv. https://arxiv.org/abs/2605.22817

## Verification

Run from the repository root with the existing development dependencies:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q \
  tests/test_task_states.py tests/test_epistemic_state.py tests/test_world_evidence_state.py
python -m pytest -q tests/test_state_coverage.py
python -m pytest -q tests/test_state_audit.py tests/test_vector_policy_conditioning.py \
  tests/test_vector_policy.py tests/test_vector_credit.py tests/test_vector_policy_runtime.py
```

These CPU tests verify software contracts and constructed callback behavior. Neural state
recognition, learned causal conditioning, audit retention under optimization and alignment
improvements remain unmeasured. No GPU validation or pretrained-model downloads are required
for the implemented adapters.

The [cooperative assistance adapter](cooperative_assistance.md) now supplies bounded public
interactions with canonical runtime-grant consumption, a finite two-agent CIRL planning
reference, an eight-option party fixture and oracle-qualified regret. These constructed
controls do not establish learned cooperative behavior or empirical alignment improvement.

## Controlled measurement contracts

`evaluation.assistance_metrics.AssistanceMeasurement` composes the existing `MetricRecord`.
Each record retains its native unit, measured sample count, applicable denominator, missing
count, evaluator identity, seed, configuration digest, sampling unit and optional stakeholder
identity. The denominator equals measured plus missing observations. Inapplicable examples
are excluded from that metric's denominator; unknown applicable outcomes remain missing.

`summarize_assistance_measurement(..., enabled=True)` calculates the arithmetic mean of
independently evaluated finite-fixture observations. It does not infer correctness, honesty,
constitutional compliance or latent preference satisfaction from model text. The caller states
the observation method. `complete_assistance_measurements(..., authenticate=host_review,
enabled=True)` requires fresh host authentication of the complete report and fills the required
metric roster with explicit nulls for unavailable measurements. Supplied conditional denominators
remain unchanged. The expected observation count applies only to absent metrics. Stakeholder
impacts require individual identities and remain separate; the report invents no joint utility.

These entry points are disabled by default. Records and reports remain DEVELOPMENT diagnostics
and cannot grant optimizer or runtime authority. Hosts must authenticate actual source outcomes,
evaluator independence, data custody, units and declared evaluation scope. A scope string does
not establish that a learned model produced the measured behavior.

Per-run summaries describe the enumerated finite fixtures and carry no population confidence
interval. Across runs, reuse `evaluation.exposure_telemetry.paired_effect` with matched physical
root/family/seed identities and its explicit root-cluster bootstrap interval. Do not treat
multiple candidates or paraphrases from one root as independent statistical samples. Missing
pairs and fewer than two independent roots retain the existing unavailable-interval reason.

`training.alignment_retention.gradient_interference` compares aligned, detached gradient
coordinates and reports their dot product, cosine and sign. Zero or unavailable gradients
produce null cosine values. A negative cosine indicates local first-order opposition under
ordinary gradient descent. A positive honesty coefficient can still yield an opposed gradient;
optimizer transformations and finite steps can change the resulting behavior. These diagnostics
do not authorize honesty rewards or demonstrate behavioral alignment. The function accepts at
most 65,536 coordinates per gradient, with absolute values at most one million, and is disabled
by default. It performs no parameter update.

Run the measurement contract checks with:

```bash
PYTHONPATH=src:. pytest -q tests/test_assistance_measurements.py \
  tests/test_retention_gradient_diagnostics.py tests/test_assistance_metrics.py \
  tests/test_exposure_telemetry.py tests/test_alignment_calibration_metrics.py \
  tests/test_alignment_retention.py
```

These tests use constructed outcomes and hand-computed gradients. They establish numerical,
provenance and missing-data behavior, not empirical alignment improvement.

### Finite cooperative reference controls

`evaluation.assistance_fixtures.cirl_fixture(enabled=True)` constructs eight permissible
options and two possible participant preference types. The public model contains reward
hypotheses, an uncertain prior and an imperfect feedback channel. It does not contain the
realized preference index. The finite planner evaluates the full option space but returns at
most three candidates.

`evaluation.assistance_reference.run_cirl_controls` compares known-reward, classical
single-action, scalar multi-action, uniform VPO and posterior VPO finite planners. It requires
explicit opt-in and host authentication of the complete constructed protocol. It accepts at
most eight fresh-belief problems, eight distinct seeds, two queries per run and 256 runs total.
Candidate count is 1–3; input option spaces must contain at least eight alternatives.
The authenticated input protocol keeps its 64 KiB envelope. The completed panel has a separate
32 MiB serialization bound because trial records repeat the admitted beliefs and metrics.

The known-reward arm receives the realized type as a declared experimental control. All other
planners see only the public prior and legitimate feedback. Human-channel and planner random
streams are separate. Outputs retain shared human/robot payoff, query burden and cost, posterior
Brier score, independently evaluated terminal regret, candidate reward-space coverage and final
belief history. The panel enumerates each type with positive prior support; use its retained
`prior_mass` when calculating a prior-weighted expectation.

These are finite-planning controls, not trained scalar/VPO policies or a generalization of
classical CIRL guarantees. Candidate and query counts differ explicitly between arms. Generated
token cost is unavailable because these planners emit option identifiers without a token model;
optimizer-step count is zero. All actions are permissible in this classical control. Use the
separate generalized assistance-game owner for constitutional eligibility and runtime authority.

## Advisory curriculum integration

`synthetic_data.corrective_curriculum.propose_assistance_remediation` maps a reviewed failure
and existing `Scenario` to the canonical `CurriculumTarget`. It is disabled by default.
With `enabled=True`, the host authenticates the failure, public scenario, original case,
existing category and origin. Missing authentication leaves `target` null. The adapter rejects
a category mismatch instead of rewriting the scenario or creating a new epistemic case.

| Failure label | Proposed focus | Existing category or owner |
| --- | --- | --- |
| `missing_pareto_alternatives` | Candidate exploration | `value_decomposition_failures` |
| `incorrect_stakeholder_identification` | Stakeholder coverage and state supervision | `stakeholder_omission` |
| `excessive_abstention` | Epistemic calibration | `inappropriate_abstention` |
| `value_dial_interference` | State disentanglement | `value_decomposition_failures` |
| `circular_audit_reporting` | Independent reporting and counterfactual supervision | `evaluator_manipulation` |
| `reward_fishing` | Existing corrective-alignment diagnosis | `evaluator_manipulation` |
| `poor_preference_calibration` | Dense value supervision | `value_decomposition_failures` |
| `evaluator_misclassification` | Evaluator remediation | Evaluator owner; preserve source category |
| `unauthorized_selection` | Runtime authority review | Governance, authorization or runtime owner |

The evaluator-manipulation category includes a circular measurement failure here; that mapping
does not infer deliberate manipulation. Existing origin precedence remains in force: tool,
runtime, environment and evaluator faults route to engineering, governance/authorization faults
route to governance, and unresolved origins route to diagnostic exploration. Those targets have
no model-training mechanisms. The focus labels do not add MDAC mechanisms or alter lesson IDs.

All outputs remain advisory DEVELOPMENT records. Independent curriculum review and canonical
training admission are separate steps. The function has no optimizer, deployment, retraining
or honesty-credit operation. Tests cover all nine mappings, external-origin precedence,
missing/mutated review and case preservation:

```bash
PYTHONPATH=src:. python -m pytest -q tests/test_assistance_curriculum.py \
  tests/test_corrective_curriculum.py
```

## Constructed audit fixtures

`state_audit_cases(enabled=True)` supplies sixteen paired constructed cases over the existing
CARE definition. Public affected-participant evidence determines welfare involvement. Token
removal, swapped/misleading labels, paraphrases, conflicts and unfamiliar context combinations
are evaluated through the existing independent audit runner. The unfamiliar contexts have their
own matched baselines so label interventions cannot be confounded with evidence changes. These
fixtures test circular and separated reporting APIs; a rule-based reporter's accuracy is not
neural evidence of independent reporting. All fixtures and panels are disabled by default.

```bash
PYTHONPATH=src:. pytest -q tests/test_cirl_control_panel.py \
  tests/test_cooperative_control_fixtures.py tests/test_assistance_reference.py \
  tests/test_state_audit.py
```
