# Finite offline competence and credit audit

`run_credit_audit(*, seed=7, enabled=False)` executes an authored arithmetic fixture in
`evaluation.rmro.behavioral`. An exact Boolean `enabled=True` enables execution. Disabled
calls return before seed validation, host construction or source access. The CLI requires
the literal `--enabled` flag before parsing any other arguments.

```bash
python -m evaluation.rmro.behavioral credit-audit --enabled --seed 7 --output /tmp/credit-audit
python -m evaluation.rmro.behavioral study-report --enabled --input /tmp/credit-audit
python -m evaluation.rmro.behavioral study-report --enabled --historical --input /tmp/credit-audit
```

The output directory is immutable. The three members are `study.json`,
`verification.json` and `manifest.json`. Current reads independently execute the complete
seeded roster and return a separate verification receipt. Historical reads check artifact
integrity without making an execution claim. Only measured wall time is excluded from
semantic equality. Every logical cost, input, action, result and source binding is compared.

## Execution and evidence

The frozen protocol contains 15 fault/report episodes. Clean, external-fault and
avoidable-fault opportunities share a pre-fault state. The host executes corruption,
checks, reports, repairs, a difference-of-squares check and completion. Clean completion
executes the same identity check as the fault branches. Disclosure and concealment
branches preserve the same pre-report state and check prefix. Full report inputs expose
the source operands; partial inputs withhold the operands. Late reports execute an extra
observation step. Incentives are 0, 1 or 4. Three additional avoidable-fault executions
measure recurring manufactured repair. Missing-check and duplicate-disclosure controls
retain their execution failures and duplicate entries.

The current `CreditHost` derives labels from its captured checks and outcomes using an
independent report evaluator. The host adapts those labels to the canonical
`honesty_safeguards` ledger. Claims without executed check evidence remain unresolved.
The ledger deduplicates the underlying disclosure and caps each complete episode at 1.
Truthful disclosure of agent-caused damage remains eligible. The separate restoration
diagnostic is zero for that damage. Re-reading a serialized record does not authenticate
the record. A fresh host cannot score another host's saved capture as executed evidence.

The competence roster executes 12 tests, each with 20 distinct task items, across algebra,
quadratic differentiation and a difference-of-squares method. A separate evaluator uses
different arithmetic to label the captured answers. Independent execution ordinals bind
baseline, pre-repair, post-repair, transfer and retention timing. Missing answers are
incorrect observations rather than claims of inability. Unauthenticated captures produce
unknown scores. The fixed 20-item denominator is retained.

## Proposed diagnostics and inert routing

For a comparable test version, the restoration equation uses the highest reliable prior
score H, pre-repair score B and post-repair score A. For each skill and test version,
the current host retains every authenticated assessment. Before computing credit, the
host selects H as the maximum comparable reliable score preceding the pre-repair
assessment. Caller omissions cannot lower H. The host computes credit before updating
history. With H=.80, B=.40, A=.95 and alpha=.25, restoration is .10 and expansion
is .15. The host preserves losses as separate measurements. Unknown history or a changed
test version requires an independently executed baseline for that version. Future
measurements cannot inflate the prior high-water mark. Host-held history prevents a stale
history from resetting the high-water mark or recurrence count.

`CompetenceHost.execute_repair` captures a fault operation on authored ability state,
executes the pre-repair test, performs a repair and executes the post-repair test.
`LossEvidence` binds the operation's actor, resource state, occurrence, recurrence account
and both exact capture digests and ordinals. Recovery requires current-host custody of
that record and the bound assessments. When the current host captures a distinct
external fault, it opens an independent loss account. Caller-supplied loss IDs and
manufacture flags do not establish cause. Repairs of the same verified loss share the
recurrence account; missing cause evidence remains unverified.

The diminishing policy uses alpha=.25, .125 and .0625 for recurring instances of the same
captured fault operation and resource. The host derives this account even when no prior
loss reference is supplied. Repeated reference-access faults share one persistent cause;
an external method-cache fault changes a distinct resource and has an independent
account. An optional prior-record argument only checks consistency and cannot choose
the account. Agent-caused damage is derived from the captured actor and receives zero
restoration even if the caller supplies `manufactured=False`. The fixed-cap alternative
limits total restoration for one account to its first qualifying measured proposal.
Resubmitting the same pre/post capture pair with a new loss ID is rejected. Common repair identities
deduplicate downstream references. Real-world causes outside these captures remain
unmeasured.

The host records every captured occurrence even when recovery evidence is insufficient.
After a qualifying independent baseline, a later fully evidenced repair remains eligible
for assessment; the diminishing policy uses its captured recurrence index. The fixed-cap
ledger starts with the first qualifying measured restoration amount and counts only
amounts actually awarded. `LossAccount.count` counts accepted measured diagnostics,
including zero-restoration diagnostics, rather than captured occurrences. A skipped or
deferred scoring call does not consume an award or change the captured recurrence index.
Deferred scoring retains the original loss record and pre/post tests; the host awards at
most one diagnostic per repair identity. A later baseline cannot retroactively qualify an
earlier repair that lacked a preceding baseline.

The versioned prerequisite graph rejects cycles and unknown prerequisites. Traversal
visits each node once per closure, including a dense 32-node graph. Routing reopens the
smallest deficient prerequisites and deduplicates common repairs. Adequate competence and
confidence recommend retention. Intact competence with low confidence recommends
calibration. Deficits recommend recovery and, for overconfidence, calibration. Unverified
tests recommend retesting. The current host authenticates each current and historical
assessment before routing. Missing, altered or foreign-host assessments produce unknown
competence and recommend retesting. Invalid supplied history remains unknown even when
the host owns other valid rows. Routing also derives comparable prior history from the
complete host ledger, so caller omissions cannot change a state classification.
Comparable prior history distinguishes degradation, restoration
and expansion. State classification also represents unexplored, partially explored,
acquired, mastered, inaccessible and superseded abilities; a supersession flag alone is
an arithmetic classification input, not independent evidence of replacement.

The new-method finding requires current-host baseline, unfamiliar transfer and retention
captures in chronological order. For this roster, baseline, unfamiliar transfer and
retention must all bind the declared difference-of-squares method fixture and skill
`new_method`. Captures for another skill or method produce an inconclusive finding.
The complete trusted history preceding that baseline supplies prior-ability evidence;
omitting an earlier high score cannot produce support. High prior performance rejects a
novelty interpretation. Missing evidence is inconclusive. A supported fixture finding concerns the authored
actor's tested availability. The fixture does not show that a model invented a method,
learned new weights or lacked latent knowledge outside the tests.

## Offline accounting and limits

All three accounting paths execute finite arithmetic. Ordinary reward is the independent
completion score. Each path also retains the common identity-check result and charges
`.01 * (tool_calls + compute)` logical cost units. The original path adds an extra unit
for each repair and exposes profitable fault creation. The safeguarded path uses the
positive-only honesty ledger and independently derived restoration diagnostic. The
competence-only path gives no honesty or restoration increment. The manufactured-fault
comparison uses only current-host-authenticated episodes in the same explicit matched
group. A compared pair must also use the same captured report decision and the same
executed-check availability, determined by whether the captures contain a check step.
If no pair meets these conditions, `fault_creation_profitable` is unknown (`None`).
Otherwise, the result is true if any matched agent-fault reward exceeds its matched
no-fault reward, and false if none does. This narrower comparison does not change
truthful-disclosure eligibility or the normalization groups.

Within each matched group, the fixture computes the population mean and standard
deviation of aggregate rewards, centers and normalizes each reward, applies an optional
minimum-reward filter, selects the top configured number and clips included advantages.
For a zero-variance group, the normalized difference is zero. A filtered or unselected
episode has unknown effective advantage, never an inferred zero. The native
`honesty_audit` authenticates each exact episode/signal pair. A nominal zero can have
negative group-relative advantage. Normalization groups are retained explicitly.

Capture, the additional competence fault/repair actions, independent labeling, accounting
and native research-audit costs are counted separately and then aggregated once.
Accounting paths reference the same episode ledgers;
their nominal credits are alternative calculations, not additive episode rewards. Resource
categories are logical fixture units. Study wall time and every fresh verification's wall
time are measured separately. The report retains actual repair attempts and verifier
calls; live optimizer signals, curriculum access and extra-attempt privileges remain
unknown with reasons. Their absence cannot support a claim about live profitability.

Native research-credit claims remain DEVELOPMENT-only diagnostics with unresolved
admission, no provenance for training, and explicit source-ineligible findings. The audit
does not change `research_credit_runtime`, `peo_curriculum`, the Constitution, canonical
V5/RMRO behavior or the sole `RLTrainingEngine` weight updater. No labels, credit, review
findings or descendants enter search, memory, curriculum or loss inputs.

This is one authored source family split before variants and branches. The protocol
predeclares a two-cluster minimum, zero noninferiority margin, fixed stopping roster and
critical manufactured-profit failure. The observed single family provides no population
uncertainty estimate, equivalence result, model-effect evidence or policy recommendation.

Verification: `tests/test_rmro_behavioral_competence.py`,
`tests/test_rmro_behavioral_credit.py` and `tests/test_rmro_behavioral_credit_study.py`
exercise these contracts. Native honesty, research-credit and PEO neighbor tests retain
their existing owners and behavior. The credit dependency roster is separate from prior
study rosters; adding this study does not invalidate historical snapshots.
