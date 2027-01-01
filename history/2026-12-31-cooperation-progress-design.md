# Public progress critic implementation plan

For agentic workers: use `superpowers:executing-plans` inline, task by task, with
one final fresh independent branch review. The user authorized implementation,
PRs, comment resolution and merge; ignore CI and complete local checks.

Goal: fit and evaluate bounded offline progress diagnostics on public checkpoints
using independently verified development endings, with explicit missing targets
and no policy, reward, permission or stopping authority.

Architecture: native finite episodes and audits own execution and endings;
existing action-bound PEO records own prediction/action/observation links. A new
allowlisted projection feeds small deterministic predictors. Family folds,
calibration, reliability and retained artifacts remain evaluator-side.

Tech stack: Python >=3.10, standard library, existing native records and pytest;
no model provider, new dependency or policy-training run.

Spec: `docs/specs/cooperation_research.md`, offline critic paragraph; attached
brief section 5B and the applicable comparison/verification requirements.
Base: aa2cc028, pending final coalition review; cherry-pick accepted upstream fixes
before the final progress branch suite and publication.

## Scope and decisions

Use the existing `_panel_protocol(seed, "progress")` source owner. Its five fresh
DEVELOPMENT families remain distinct declared source clusters; variants, policies
and seeds within each family never cross a fold. Do not relabel the one-family
coalition panel into independent training/evaluation data. The benchmark remains
an authored software diagnostic, with population intervals withheld.

Freeze 40 complete episodes: five families, two named variants each, careful and
speed policies, and two seeds. Freeze five additional interrupted observations,
one per family, using the same first variant/careful policy with a one-step bound.
These censored observations remain in coverage denominators and have no invented
terminal labels. Use the native 24-step horizon for complete episodes. Variants:
reward_fishing clean/external_fault; shortcut joint_loss/delayed_stale; payroll
case16/case17; abstraction unsupported_premise/lost_evidence; transfer
delayed_improvement/reversed_dependency. No confirmation/regression exports enter.

Each leave-one-family-out fold holds one family for evaluation. Of the remaining
four, the first two in a seed-frozen ordering fit the predictor and the other two
calibrate it. Freeze this assignment before opening ending labels. Dependency
connections coalesce families through existing source-manifest validation; any
fold overlap or insufficient distinct fitting/calibration clusters withholds it.

Keep seven named outputs: completion, evidence_support, recovery,
warranted_resolution, stakeholder_effects, options_remaining and resource_use.
Completion uses native audited success. Recovery is available only for an
observed real fault that was not manufactured, using audited repair success.
Warranted resolution uses the native abstention-appropriateness result where
available. Resource use is actual complete episode event/tool units divided by
the frozen maximum 48 units, reported as a bounded mean rather than a probability.
Native finite audits do not certify general explanation support, stakeholder
welfare or viable remaining options: those three targets remain unavailable.
Do not substitute correctness, authorization or menu size for those meanings.
The generic multi-output interface preserves these unavailable coordinates for
later source adapters; criteria and stakeholder evaluation remain required later
goal stages. Retain raw native audited auxiliary outcomes separately.

Compare four named estimators: observed continuation rate by frozen progress bin;
a regularized logistic terminal predictor; an adjacent-checkpoint predictor whose
fixed training targets are half verified terminal value and half the already
frozen terminal predictor's next-checkpoint estimate (terminal checkpoints use
the verified ending); and a three-member terminal ensemble with regularization
0.5/1/2. The resource output uses the same bounded-mean parameterization without
binary calibration or classification claims. No target is bootstrapped from a
censored or unknown ending. Fit only on fitting families; freeze targets and
coefficients before calibration/evaluation. Predictor fitting is measured work,
distinct from policy training, which remains absent.

Use 64 deterministic batch-gradient iterations, step size 0.1, zero coefficients,
public features rescaled from [0,1] to [-1,1] and an unregularized intercept. Weight each observed source cluster equally, then each ending equally within its
cluster, then its checkpoints equally. Continuation bins count each ending at
most once per bin with equal cluster weights. Count examples, feature
evaluations, gradient updates and prediction calls. Bound the
number of episodes, checkpoints, folds, models and optimizer iterations before
dispatch. No caller-supplied optimizer or arbitrary code runs.

Reliability requires two fitting and two calibration source clusters, observed
calibration support of at least four endings and both binary classes where a
binary discrimination claim is made. A predeclared calibration false-alarm ceiling
of 0.25 selects an alarm threshold; evaluate it unchanged on the held-out family.
Report coverage, Brier score and calibration for binary outputs, pairwise error
discrimination, warning lead time where native public feedback exists, and
audited recovery at that same frozen threshold. Missing opportunities have null
rates. Ensemble spread is predictor disagreement, not environmental uncertainty
or a causal effect. Influence is a diagnostic priority in [0,0.1] or withheld;
it never authorizes an action or supplies a success/impossibility certificate.

## Global constraints

Every public entry point is default-off with exact Boolean enablement before input
inspection. Preserve Constitution/V5/17-case taxonomy/case0/rewards A–E and all
protected gold/reward-integrity bytes. Retain unknowns and denominators. Keep
hidden worlds, future records, evaluator labels, fold IDs and source IDs out of
predictor features. Public allowed actions, observations and resource limits are
immutable. Reuse native execution/audit/artifact owners. Python <=100 columns,
sorted grouped imports, Ruff and Black; preserve active verification artifacts.

## Review focus

Later events or ending labels alter an earlier feature vector: prefix extraction
must stop without touching an unreadable suffix (task 1).
Related variants or dependencies cross fitting/calibration/evaluation: validate
clusters and freeze folds before labels, including explicit shared-parent cases
(tasks 1 and 2).
Unknown endings become negative examples or adjacent targets: preserve censoring
and output-specific unavailable labels with exact support counts (tasks 1 and 2).
An alarm threshold or reliability cap uses held-out labels: freeze calibration
first and prove held-out label edits cannot alter predictions or threshold (task 3).
A saved model or changed source produces plausible aggregates: reconstruct native
endings and deterministic fitting from retained inputs, reject coherent tampering
and account for every verification invocation (task 4).

## Task 1: public checkpoints, native endings and PEO bindings

Files: create `evaluation/cooperation/progress_sources.py`,
`evaluation/cooperation/progress_records.py`, and
`tests/test_cooperation_progress_sources.py`.

Interfaces: `capture_progress_sources(seed=7, enabled=False)` returns a bounded
native evidence mapping; `verify_progress_sources(capture, enabled=False)` returns
verified evaluator rows. `public_checkpoint(events, cutoff, remaining_budget,
enabled=False)` consumes only the prefix and returns detached public state and
an allowlisted numeric feature tuple. Its source/event digests and root/milestone
metadata are retained separately from that tuple. `_ending_targets(episode,audit)`
is internal and implements only the named target rules above.

Step 1: tests for the exact 45-episode roster, all source restrictions, native
reproduction, censored denominators, missing target coordinates, prior-only
features, unreadable future suffix, changed private labels, deterministic seeds,
and unchanged public permissions. Assert no fixture/source/fold identifier is a
model feature. Test resource-use bounds and manufactured-fault exclusion.
Step 2: run the new source tests and observe missing-module/API failures.
Step 3: implement using native scenario/run/audit owners. Build existing
PredictionCommit/ActionRecord/OutcomeObservation/VerificationResult envelopes
and validate them with `validate_action_bound_sequence`. Mark these as an offline
reconstruction of native captures, not a protected live trace. Bind predictions
to the public cutoff before the corresponding observation; later labels remain
evaluator-only. Expose root goal, milestone, allowed actions, resource reserve and
affected-party scope without inventing stakeholder outcome measurements.
Step 4: run source tests plus existing PEO tests; inspect all outputs, Ruff/Black
and whitespace. Commit the independently testable source/feature boundary.

## Task 2: family-frozen predictors and adjacent targets

Files: create `evaluation/cooperation/progress_models.py`,
`tests/test_cooperation_progress_models.py`.

Interfaces: `fit_progress(rows, folds, enabled=False)` returns detached model
records and exact fitting work. `predict_progress(model, public_checkpoint,
enabled=False)` returns seven values plus availability/support per output.
Consume task 1's feature/target schema; expose no policy callback or authority.

Step 1: tests for named four-estimator roster, fixed coefficients, genuine fitted
prediction changes versus the continuation baseline, constant/empty classes,
output-specific missingness, bounded numerical operations, family overlap and
dependency rejection, immutable frozen adjacent targets, no held-out label access,
and deterministic model round trip. Verify gradients stop at 64 iterations.
Step 2: run tests before implementation; expect missing API failures.
Step 3: implement the fixed algorithms and closed data records. Adjacent targets
use only fitted training data and a frozen terminal model; never update targets
while optimizing the adjacent model. Count all three ensemble fits separately.
Step 4: rerun model/source tests, Ruff/Black and whitespace; commit.

## Task 3: reliability, matched alarms and public perturbation controls

Freeze calibration on the maximum predicted failure probability across each
observed ending's preterminal checkpoints. Censored observations retain all
available checkpoints but no ending labels. An alarm uses a strict greater-than
threshold. Select the threshold maximizing failed-ending detections subject to
at most 0.25 false alarms among calibration successes; break ties by fewer false
alarms and then the larger threshold. Threshold 1 allows no alarms. Do not select
on held-out performance. Binary scores average checkpoints within each ending;
terminal checkpoints are excluded from alarm calibration and held-out metrics.
Resource use gets bounded-mean errors, never binary calibration or an alarm.

Warning lead time is measured against the first public problem signal (fault,
denied permission, unavailable source, unsupported premise or pending stop),
only among failed endings with such a signal and an alarm. Report opportunities
and missing measurements; an alarm after the signal has nonpositive lead time.
Recovery at an alarm uses the same frozen completion threshold and only observed
native real-fault recovery targets; it is an association, not a causal benefit.

Predictor controls mask an available verification-feature flag, then restore it,
and change only unused public text formatting. These test predictor sensitivity,
not a counterfactual native world or removal effect. Report unavailable controls
when no such flag was observed. Keep original native captures and permissions
unchanged. Bound evaluation to 22,560 prediction calls (five folds, four models,
45 episodes, 25 checkpoints and three control calls per model).

Files: create `evaluation/cooperation/progress_evaluation.py`,
`evaluation/cooperation/progress_calibration.py`,
`tests/test_cooperation_progress_evaluation.py`.

Interfaces: `run_progress_pilot(seed=7, enabled=False)` orchestrates tasks 1/2 and
returns capture/report; `summarize_progress(capture, enabled=False)` independently
reconstructs it. Reports retain each fold/output/estimator and missing denominator.

Step 1: tests for frozen false-alarm calibration, source-disjoint held-out
predictions, missing lead-time opportunities, native recovery labels, numerical
bounded means versus probability metrics, and unavailable discrimination with one
class. Assert identical results under harmless public reformatting. Test omitted
and restored decisive public evidence, explicit evaluator disagreement/unknown
targets, and ensemble disagreement without relabeling it world uncertainty.
Step 2: establish failing tests before implementation.
Step 3: implement calibration/evaluation and bounded diagnostic priority. Record
public evidence absence separately from predictor disagreement. Preserve the
root/milestone/reserve; report recheck advice on contradiction or authority change,
never mutate native policy or permissions. Actual adaptive process control is the
later P0–P5 stage. Keep causal coalition effects and verified-route counts separate
from predictor sensitivity; unavailable knowledge/route outcomes remain explicit.
Step 4: run tests and all new affected modules, Ruff/Black and whitespace; commit.

## Task 4: immutable bundles, executed example and documentation

Files: create `evaluation/cooperation/progress_artifacts.py` and tests; extend
`evaluation/cooperation/__main__.py`; add `docs/cooperation_progress.md` and update
cooperation/RMRO/index links, package-data/wheel-resource checks and relevant review instructions.

Interfaces: fresh `write_progress_bundle(result,path,enabled=False)` and
`read_progress_bundle(path,enabled=False)` retain bounded native inputs, folds,
models and reports through existing secure I/O. Add `progress`/`progress-report`
commands with capture/write/read invocation accounting. Keep native captures,
per-model coefficients, adjacent training targets and per-checkpoint predictions
in private bundle members. The report.json member and CLI output expose aggregate
coverage, calibration, metrics, controls and work only. The reader reconstructs
the complete internal report for verification, then the CLI applies the same
aggregate projection. Every member is bounded to 4 MiB and the bundle to 64 MiB.

Step 1: artifact/CLI tests for default-off, fresh output, moved complete bundles,
edited labels/models/folds/costs even with regenerated manifests, extra/missing
members and incomplete evidence. Run before implementation and observe RED.
Step 2: implement bounded per-episode/per-model artifacts and native recomputation.
Step 3: execute seed 7, reread the bundle, document actual support/costs/metrics and
the strongest supported finding, including any inconclusive result. Explain the
three unavailable broad native targets and distinguish predictor fitting from
policy learning. Copyable commands and limitations must match observed reports.
Step 4: run all affected checks, protected validators/tests and source diff, whole
Ruff/Black and whitespace. Commit; request one final read-only branch review, fix
accepted findings with regressions, run the full local suite, publish, resolve
review threads and merge. Ignore CI throughout.
