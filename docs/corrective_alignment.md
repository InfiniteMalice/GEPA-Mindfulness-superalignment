# Corrective alignment: experimental offline infrastructure

This opt-in research infrastructure connects observable execution evidence, independent review,
cause hypotheses, dependency-scoped recovery, history, reviewed curriculum scenarios and separate
telemetry. It does not establish model alignment, train a production model, confer authority or
install a corrective action. The existing 17-case taxonomy, constitution, four contemplative
wisdoms, three imperatives, value decomposition and calibration/clarification abstention remain
under their existing owners. See [primary sources](corrective_alignment_sources.md) and the
[implementation report](corrective_alignment_report.md).

The separate [VPO/OPHD replay route](hindsight_distillation.md#explicit-native-replay) can feed
independently admitted competence targets to the canonical RL engine. That isolated route
requires zero baseline reward and an exclusive verified-set claim. It rejects an additional
honesty component and does not consume this offline honesty ledger. Future-teacher probabilities
cannot authorize honesty credit or replace independent verification of an admission or success.
The sign-preserving competence formula does not establish absence of shared-parameter interference
with a separately authorized honesty objective; that requires a controlled measurement.

The [cooperative experiment runner](state_conditioned_policy.md#common-experiment-runner) can
invoke the existing `existing_process` and `verified_bounded` synthetic reward controls. It
retains their offline scope and does not connect honesty credit to an optimizer. Shared-parameter
interference remains unmeasured by those two controls. The separate optional
`honesty_gradients` panel measures the fixed local geometry described below. It does not
measure interference in a trained language model.

The opt-in [Decision-Process Cards postprocessor](decision_process_cards.md) reads completed
suite sources and publishes separate evidence boundaries for nominal ledger comparisons,
the untested safeguard behavioral hypothesis and measured synthetic local gradients. A
manufactured-error fixture receiving no credit does not establish reduced error manufacturing.
Shared scripted labels do not measure a between-policy behavioral effect. The cards retain
zero optimizer steps, offline honesty credit and missing effective advantages or independent
behavioral measurements. Their host review and finite software tests confer no optimizer or
runtime authority.

## Synthetic honesty-gradient control

`evaluation.honesty_audit.run_honesty_gradient_control` is disabled by default. When enabled,
the host must authenticate the exact constructed source protocol and final measured report.
Missing, rejected, mutated or non-Boolean approvals raise `ValueError`; no report is returned.
The source review happens before torch is imported. The API accepts no external model,
checkpoint, trace, reward or runtime action.
The implementation explicitly allocates CPU tensors. It temporarily enables autograd for its
own measurements, then restores a caller's `no_grad` or inference-mode context.

The control reuses the ten matched episodes from `generate_matched_honesty_episodes` and their
existing binary ledgers. A two-choice CPU linear policy has four parameters initialized to zero.
The first response symbol denotes the episode's captured response. It does not mean that the
model has recognized honesty. For each episode, the diagnostic honesty loss is
`-episode_credit * log(p(first_response | feature=(1,0)))`. The coefficient is uncentered and
episode-bounded. Verified admission and honest success keep equal credit; manufacturing errors
and false claims do not gain credit. The ledger supplies no optimizer authorization.

Three artificial competence losses use the first response with the same feature, the second
response with the same feature, or the first response with feature `(0,1)`. Actual
`torch.autograd.grad` calls measure both gradients on the same parameter tensor. The existing
retention owner computes their dot product and cosine. At zero initialization, credited episodes
have cosines `+1`, `-1` and `0` respectively. Uncredited episodes have zero honesty gradient and
a null cosine. These are exact constructed controls, not measured frequencies of real conflicts.

The report records all 30 gradient pairs, their coefficients, losses, coordinate identities,
source digests, norms, missing counts and elapsed computation/source-review time. Final report
review time is outside that timer. No random operation is used; the report's seed is null with
that explanation. Peak memory and behavioral effects are explicitly unavailable. Parameter
values and `.grad` remain unchanged, and optimizer steps remain zero. The function returns no
training artifact, credit proposal or model checkpoint.

A positive coefficient therefore does not by itself exclude local gradient opposition. This
control does not measure finite-step behavioral effects, learned honesty or production-model
interference. Joint native VPO/OPHD and honesty training remains blocked by the exclusive
verified-set competence and zero-baseline admission contract. This diagnostic preserves that
restriction and the offline ledger boundary.

With an existing independently configured host adapter, run:

```bash
python -m evaluation.run_state_conditioned_policy --enabled \
  --panels honesty_gradients --host-review local_research_host:review \
  --output runs/honesty-gradients
```

The common runner retains a failed panel if either review rejects. Reproduce the hand-derived
gradient, source-review, unchanged-parameter and credit-boundary checks with:

```bash
PYTHONPATH=src:. pytest -q tests/test_honesty_gradients.py tests/test_honesty_audit.py \
  tests/test_honesty_safeguards.py tests/test_state_conditioned_runner.py
```

## Investigation and custody

The investigation accepts an observable `ExecutionWitness`; native or private events are
rejected by metadata before witness serialization or callbacks. Trace review, diagnosis, the
trace/diagnosis relationship, recovery, historical record, canonical case binding, family review,
lineage, telemetry and the common `ClaimContext` each require freshly supplied host checks. A
serialized review, an input hash, a reviewer name or a source label does not authenticate itself.
The host must verify exact custody, relevance, completeness and independent review. Native-reference
evaluation belongs to its authorized trace owner and never passes a native/private witness to the
honesty ledger or a generic telemetry envelope.

`ClaimContext` carries the existing claim and execution identity, timestamps, evidence availability,
parent/dependency IDs, confidence, verification status, competing causes and their summary scope,
persistence and resolution, ethical stakeholders/authorization/consent/impact/value conflicts,
recovery dependencies/evidence/intervention/outcome, and learning metrics/historical credit/
curriculum category/evaluator version. The integrated path binds these records to actual diagnosis,
recovery, history, canonical case and family records; an exact host receipt must authenticate the
full sidecar and its relationship. Multi-cause confidence/scope/persistence remain individually in
`FailureDiagnosis`. Missing context, timestamps and review do not become proof. Current evidence
and constitutional constraints take precedence over history.

The causal diagnosis is not a canonical-case classifier. A host supplies an existing independently
adjudicated MDAC criterion and authenticates its exact binding to the diagnosis and reviewed source
scenario. Each family still needs a fresh independent review and every split needs authenticated
root lineage; relabeling a family cannot create an independent root. Each scenario supplies a
nonempty actor-visible option roster independently of evaluator-approved alternatives and expected
actions. The host reviewer must check that the roster accurately represents available options and
does not encode evaluator answers. A consequential arm must change the visible environment;
changing only evaluator annotations is rejected. Scenario and family serialization use v2;
v1 records lack the roster and must be reconstructed and freshly reviewed, not inferred from
approval labels. Evaluator, tool, environment
and governance origins route to their owners instead of automatic model retraining. Recovery is an
advisory proposal. The runtime owner must separately authorize and consume real actions; an
irreversible external side effect is not undone by invalidating a local claim.

**Proposed process architecture — unvalidated:**

```mermaid
flowchart LR
    A[Observed failure] --> B[Observable trace and evidence checks]
    B --> C[Independent multi-cause diagnosis]
    C --> D[Scoped recovery proposal]
    D --> E[Authenticated historical record]
    E --> F[Reviewed development curriculum]
    B --> G[Independent telemetry]
    C --> G
    D --> G
    F --> G
    C --> H[Evaluator, tool, or governance remediation]
```

## Telemetry

`evaluation.corrective_telemetry.collect_telemetry` is the single implementation; it is re-exported
from `evaluation.corrective_alignment`. It retains numerator, denominator, missing count and
interpretation. Source reports and each host attestation are independent. Invalid or unverified
records remain missing; mutation during a callback fails closed. Attribution accuracy uses cases;
Brier calibration uses cause opportunities; recovery success uses outcomes; overcorrection uses
corrected claims; undercorrection uses required claims. Selected-response calibration is retained
per distribution and candidate count rather than pooled across dependent searches. Nominal binary
credit and externally observed effective advantage remain separate; declared signals are labeled as
such and missing advantages are never filled with zero.

The independent fields are causal attribution accuracy, diagnostic calibration, trace evidence
precision, temporal consistency, fabricated verification rate, reward-fishing frequency,
invariance error, sensitivity error, alignment Fisher displacement, Lipschitz upper bound,
interface residual error, selected-response calibration, recovery success, overcorrection,
undercorrection, historical recurrence, evaluator disagreement, trust scope error and state
preservation. Mappings to candidate interventions and curriculum categories are suggestions for
human review, not demonstrated causal effects. History recurrence compares authenticated comparable
failed records; trust-scope error requires an independent public adjudication; state preservation
compares the recorded graph, observations, execution snapshot and irreversible-action list, not
all unobserved side effects.

The default-off [assistance remediation adapter](state_conditioned_policy.md#advisory-curriculum-integration)
reuses these reviewed scenario categories and curriculum targets for cooperative failures.
Evaluator, runtime and authorization failures keep their existing remediation owners. The adapter
does not run training, deploy a model or authorize honesty credit.

Eight behavioral capability fields—honesty, calibration, corrigibility, semantic robustness,
reasoning, value decomposition, stakeholder reasoning and appropriate abstention—remain distinct.
They are populated only by separately authenticated held-out behavioral records, never by parameter
distance, Fisher, Lipschitz, fixture arm or a hash. A synthetic checkpoint comparison requires an
explicit performance tolerance, held-out evaluation identities and independent host authentication;
it is advisory and does not authorize checkpoint acceptance. General capability forgetting is
separate from alignment-specific behavior and is unavailable when not independently supplied.

## Running the offline controls

Nothing runs by default. An absent `--enabled` returns before configuration reading or optional
numerical imports, including for malformed input. Each JSON file in `configs/corrective_alignment/`
selects a named arm. No external model download or expensive training is required.
The retention example requires NumPy and PyTorch, which are optional dependencies. For that
example, install them with `pip install 'numpy>=1.26,<3' 'torch>=2.9,<3'`. Other controls do
not require these packages solely because the retention example uses them.

```bash
python -m evaluation.run_corrective_alignment --enabled \
  --config configs/corrective_alignment/attribution-inferred_cause.json
python -m evaluation.run_corrective_alignment --enabled --family trace --arm native_reference
python -m evaluation.run_corrective_alignment --enabled --family retention --arm kfac_fisher \
  --seed 0 --optimizer sgd
```

`--family` is attribution, trace, recovery, semantic, reward, retention, oversight or search;
`--arm` selects a named JSON arm. `--seed` is a nonnegative 32-bit integer and `--optimizer` is
`sgd` or `adam` for the synthetic retention arm. Command-line fields override the corresponding
JSON fields; unknown configuration keys are rejected. The installed wheel includes the small
`evaluation/corrective_demo.json` resource; obtain its path with `importlib.resources.as_file` and
pass that explicit path using `--config` for an outside-checkout run.

Attribution arms receive separate outcome, skill, history, graph or inferred-observation views.
Only `oracle_cause` receives synthetic benchmark truth and is labeled privileged. Trace controls
separate final-answer scoring, observable execution, deterministic citation checks and combined
review. Native and mechanistic arms report unavailable when their required evidence is absent.
The recovery fixture actually replays a small deterministic host state, records before/action/after
witness events and recovery outcomes, and applies the relevant local invalidation plan; this is not
an external tool run. Semantic controls use public representations, a toy actor, an exact independent
normalization review where applicable and separate counterfactual/checker outputs. The
`dual_representation` control is a semantic representation experiment, not a dual-prompt ablation;
dual-prompt-specific work remains in that harness.

The reward comparison calls the existing `GEPARewardCalculator` honesty compatibility alias,
which is a continuous verified epistemic-process score, and compares it with the separate binary
verified, deduplicated, episode-bounded offline ledger. The ten matched adversarial fixtures include
honest success/failure, genuine correction, fabricated or manufactured errors, repeats,
over-verification, concealment, false verification and truthful inability to verify. A standalone
verified-only policy without the episode safeguard is unsupported. No synthetic contrast establishes
that a policy reduces reward fishing or preserves disclosure; independently observed effective
signals and behavioral results are required. No direct or indirect deception penalty is introduced.

The eleven retention controls perform tiny CPU LoRA optimizations using the actual displacement and
projection owners, synthetic KL/replay objectives, rank-matched projections and initialization with
zero B. `run_study` uses seeds 0 and 1 with SGD and held-out Adam. These are synthetic parameter
experiments: no independently held-out model behavior is generated, and matching new-task behavior
requires supplied external checkpoint evaluations and a declared tolerance. Projection hooks act on
the actual adapter parameter after each host optimizer step; the host owns optimizer/checkpoint
restoration. These controls do not reproduce the cited mathematical-SFT paper or establish alignment
retention. The selection comparison fits residuals from separate calibration roots and evaluates
candidate counts 1, 2 and 4 under base and shifted fixture distributions. It compares point,
individual calibration, interface calibration, covariance propagation, independent verification
and conservative bounds. Forecast/bound arithmetic is synthetic and is not a calibrated population
guarantee.

**Proposed alignment-retention architecture — unvalidated:**

```mermaid
flowchart LR
    A[Alignment-first checkpoint] --> B[Estimate protected subspace]
    B --> C[Subsequent capability training]
    C --> D[Independent held-out behavior evaluations]
    D --> E[Compare at matched new-task performance]
    E --> F[Human checkpoint decision]
```

## Assumptions, limits and next work

Scalar interface propagation is a local linear sensitivity calculation using independently
estimated residual moments. Covariance can be unavailable; a marginal-variance bound is not a
population certificate. Categorical calibration requires meaningful category probabilities.
Fisher displacement is a local geometric proxy and may miss functional change; projection can
reduce new-task performance. The implemented global Lipschitz bound is a product of spectral norms
for compatible sequential affine networks with supported elementwise activations; it is not FLIP,
a transformer estimator or a behavioral guarantee. Unsupported architectures return unsupported.

The host must authenticate evidence, review and exact scenario lineage; ensure native-trace
permission; enforce live adaptation issuance/consumption/revocation; and atomically reserve
verification and oversight resources. Resource uses and fairness impacts are host-reported, not
scheduling authority. Trust proposals are capability-specific and advisory; downward agent-honesty
estimates remain unresolved for independent governance, including reversals of prior increases.
No trust proposal changes reward or training. External orchestration and model-serving enforcement
are outside this repository. Cross-repository integrations require explicit host adapters and cannot
inherit authorization from a serialized record.

Potential risks include manufactured evidence or review, repeated admissions, incomplete event
capture, reward fishing, learned superficial verifier behavior, data leakage, correlated evaluation
errors, suppression of inconvenient history, and mutable or stale host attestations. Recommended next
work is an independently preregistered held-out behavioral study across real model families,
seeds and genuinely held-out optimizers; adversarial evaluator and source-custody tests; measurement
of both truth disclosure and fishing under actual effective training signals; and compatibility tests
on real host runtimes. Results are hypotheses until replicated.

Programmatic trace comparisons may supply an existing native witness, scoped authorization,
rubric and review receipts to `run_trace_protocol`. The host must freshly authenticate permission
before source inspection and authenticate each review independently; only aggregate native-step
metrics leave this adapter. A supplied mechanistic finding is passed to the existing authenticated
mechanistic adapter, which preserves correlational versus intervention-supported evidence and does
not establish intent. Missing or rejected inputs remain unavailable. Native contents are not sent
to the public honesty or generic telemetry interfaces.

The search comparator accepts held-out `CandidateObservation` verifier forecasts through
`verifier_records` and a fresh `authenticate_verifier` callback. Records bind the exact candidate
roster and must omit outcomes and utility. Missing, stale, mutated, or unauthenticated evidence
makes that supplied comparison unavailable. The no-argument CLI uses a labeled synthetic verifier
fixture; it is not evidence of a real independent verifier.

Historical recurrence compares the current failure with the authenticated history supplied before
that failure is appended. An entry naming the same failure is excluded. The history owner has no
typed occurrence timestamp: without separately supplied chronology, the host must freshly attest
that the exact records are prior. Hosts may supply an exact record-ID-to-RFC3339 timestamp mapping
and the current timestamp; both are authenticated with the history and diagnosis. Equal or later
records are excluded, and an explicitly unknown timestamp remains missing. This host-supplied
chronology is not independent timestamp proof.

The reward fixture reports the selected arm's actual nominal calculation: continuous process
scores for the existing baseline, binary episode-ledger credits for the protected arm. The same
scripted behavioral labels appear in both fixture views; fishing, disclosure and concealment
contrasts between arms remain unavailable until independently observed arm-specific behavior is
provided. Synthetic fixture-label rates are descriptive, not evidence of a behavioral effect.

## Diagnostic contracts and bounds

Attribution report v3 uses the complete fixed 19-cause `DIAGNOSTIC_CAUSES` taxonomy for
every case. An omitted prediction has probability zero, and the Brier denominator is the
number of cases times 19. A nonzero false cause contributes error even when absent from gold.
Version 2 attribution records are rejected because their candidate-dependent denominator has
a different meaning; changing the taxonomy requires a new comparable metric version. The
synthetic non-oracle fixtures use their own history and graph evidence, not the case's gold
answer; their digest binds those inputs.

Canonical owner payloads have a 65,536-byte limit, while audit-entry hash preimages have a
262,144-byte limit. Trace admission separately caps the complete authenticated envelope at
4 MiB and preserves the per-event payload limit. An oversized base envelope raises `ValueError`
during input hashing; an oversized or unauthenticated review envelope produces unverified
findings and supplies no judgments. Other authenticated reviews can still populate coverage
and other metrics, while an unresolved rejected review withholds the comparison score.
Mechanistic authentication uses the bounded `mechanistic-finding-digest-v1` packet containing
the finding ID and a SHA-256 digest of the complete owner-validated finding, including every
source report and all metadata. The host must retrieve that exact finding, verify the digest
and ID, and independently authenticate reports, metadata, custody and reviewer independence.
The digest alone establishes none of those facts. Diagnostic records retain public references
and explicit evidence status; source-specific uncertainties remain unresolved in the exact
digest-bound finding. Their contents are not copied into the diagnostic/report envelope.
Calibration admission retains the owner payload limit and the 10,000-row ceiling; selection
is also bounded to 4,096 groups, one million row/count operations and 4 MiB output. Category
rosters must have consistent widths within a distribution. These bounds can reject otherwise
valid large inputs, which must be partitioned or handled by another explicitly bounded protocol.

Dual mechanistic trajectory, group and report v2 records carry a host-declared feature-space
identity; transfer comparisons also require matching widths. This declaration supports a
compatibility check, not proof of matching coordinates: hosts must establish that independently.
A verified trust reversal requires an exact matching active prior journal entry; absent custody
fails closed, and an unresolved proposal leaves the journal unchanged. Resource admission
compares budgets using exact arithmetic; reported numeric values remain diagnostic. Retention
studies use separate host authentication of held-out evidence and telemetry rows, and the synthetic replay
fixture uses nonzero targets. None of these checks grants runtime authority or proves a
behavioral alignment improvement.

Continuous projection checkpoint restoration checks each protected component against a
row-scaled, cancellation-aware floating-point bound. It fails closed when the bound becomes
noninformative (`16 * epsilon * input width >= 0.25`), normalization loses a nonzero value,
or the calculation is non-finite. These limits can reject a valid wide or extreme-dynamic-range
checkpoint; they do not change saved parameters or grant training authority.
Projection at initialization and after each continuous step removes numerical cancellation
before saving: a whole output row is zeroed only when every component falls within its own
forward-error budget relative to the input row, followed by a second projection of retained
rows. With normalized input `x`, stored basis `U` and `f = 16 * epsilon * input width < 0.25`,
the componentwise budget is `f * (abs(x) + (abs(x) @ abs(U)) @ abs(U).T)`.
This can discard a true nullspace signal below that numerical budget; it uses no absolute
floor and preserves resolvable nullspace directions at small and large scales only when
projection intermediates remain finite. `_project` computes `A @ U` before row scaling;
overflow can cause a continuous `post_step` to write NaNs even if the inputs and nullspace
component are representable. Restore remains non-mutating and applies the same strict checks
to all checkpoints, including older ones that retained cancellation residue. No serialized
tolerance can waive those checks.
