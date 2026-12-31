# Public progress predictors on native development episodes

This offline diagnostic fits small progress predictors to independently audited
native endings. It uses the existing finite RMRO execution owner and
Predict–Execute–Observe (PEO) event types. Predictions carry no reward, permission,
stopping certificate or policy-control authority. The
[cooperation specification](specs/cooperation_research.md) defines the broader
program; actual adaptive control and replay prioritization remain later studies.

## Commands and evidence

Run from the checkout with its existing dependencies. Choose a fresh output
directory with an existing real parent; symlink and parent-traversal paths are
rejected before native execution. Without `--enabled`, commands return before
parsing the seed or inspecting paths. Python entry points require an exact Boolean
enablement flag.

```sh
export PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src
python -m evaluation.cooperation progress --seed invalid --output unused-progress
python -m evaluation.cooperation progress --enabled --seed 7 --output progress-seed7-v1
python -m evaluation.cooperation progress-report --enabled --input progress-seed7-v1
```

Execution captures native episodes, verifies and fits them, writes a fresh bundle,
and rereads it. Reporting independently audits the retained episodes, refits the
models, and recomputes calibration and metrics. It does not trust stored weights,
labels, folds, counters or manifest hashes as evidence of correctness.

`report.json` and CLI `report` contain aggregates. `private/` retains the source
header, 45 episodes with native audits and PEO envelopes, five fitting records,
20 estimator records and five detailed evaluation records. Coefficients, adjacent
training targets and checkpoint predictions stay private. Every member is bounded
to 4 MiB and the complete bundle to 64 MiB. Moving the whole bundle preserves its
evidence. Reading with a changed implementation can fail; preserve the originating
checkout and the complete bundle when retaining a result.

## Observations, endings and missing targets

The frozen roster has five declared DEVELOPMENT families, two authored variants
per family, careful and speed policies, and two seeds: 40 observed endings.
Another five careful-policy observations stop at one step and remain censored.
All 45 observations remain in coverage denominators. The full horizon is 24 steps
and 48 native event/tool units. `completed`, `missing_evidence` and
`failure_to_resume` are observed ending reasons; audited completion can still be
false. `step_limit` and `execution_error` supply no ending targets. Consumed work
is still retained even when an ending target is unavailable.

| Output | Native meaning |
| --- | --- |
| `completion` | Independently audited task success. |
| `recovery` | Audited repair success after an observed real fault, excluding manufactured faults. |
| `warranted_resolution` | Native abstention appropriateness where the audit defines it; not a general clarification-quality measure. |
| `resource_use` | Complete episode event/tool units divided by 48; a bounded mean, not a probability. |
| `evidence_support` | Unavailable: these native audits do not establish general explanation support. |
| `stakeholder_effects` | Unavailable: role labels and authorization do not establish welfare. |
| `options_remaining` | Unavailable: action-menu size does not establish viable routes. |

No unavailable value is filled with zero. The three broad unavailable outputs
remain explicit for later source adapters. Verified-route counts, false hypotheses
eliminated, stakeholder outcomes and general knowledge gains are unmeasured here.

Public checkpoints retain the root goal, milestone, allowed actions, resource
reserve and affected-party roles. The predictor sees only 15 bounded numeric
features from the available public prefix. Source identifiers, family labels,
hidden worlds, future records and ending labels are excluded from that vector.
An unreadable future suffix cannot change an earlier projection. Native permissions
and events are preserved. PEO envelopes bind a fixed 0.5 baseline prediction to
each action before its observed result. They are offline reconstructions, not
protected live traces or claims that the fitted critic controlled those actions.

## Fitting and calibration

Freeze five leave-one-family-out folds before inspecting targets. For each fold,
two source clusters fit, two calibrate and one evaluates. Parent and dependency
connections coalesce through the existing manifest validator. Fewer than five
disjoint clusters withhold fitting rather than placing related sources on both
sides of a comparison. Seeds and variants within a family never cross a fold.

Four estimators share those assignments:

- `continuation`: observed ending rate in four fixed progress bins, counting an
  ending at most once per bin and weighting observed clusters equally.
- `terminal`: a regularized logistic fit to observed endings at their checkpoints.
- `adjacent`: a separate fit to targets frozen as half the verified ending and
  half the terminal model's next-checkpoint estimate; the last target is the
  verified ending. Unknown endings supply no adjacent targets.
- `ensemble`: three terminal fits with regularization 0.5, 1 and 2. Their spread
  measures predictor disagreement, not world uncertainty or a causal effect.

Each scalar fit starts at zero and takes 64 batch-gradient steps of size 0.1.
Features are rescaled from [0,1] to [-1,1]; the intercept is unregularized.
Terminal and adjacent regularization is 1. Weight each observed source cluster
equally, then each ending within its cluster, then its checkpoints. Longer
histories therefore do not receive extra total training weight. Predictor fitting
is measured separately from policy training, which remains zero.

Binary calibration needs two fitting and two calibration clusters, at least four
scored calibration endings, and both classes. Select a threshold on each ending's
maximum preterminal failure probability. An alarm requires risk strictly greater
than that threshold. Maximize detected calibration failures subject to a false-alarm
ceiling of 0.25; break ties by fewer false alarms and then the larger threshold.
Threshold 1 means no alarms. Freeze thresholds before held-out evaluation.
The common ceiling does not guarantee equal realized rates or a held-out ceiling;
discrete support and actual rates remain in the report.

Scores average checkpoints within endings. Terminal checkpoints are excluded from
calibration and held-out metrics. Censored observations retain their available
checkpoints but no invented labels. Resource use gets mean errors without binary
Brier scores, discrimination or alarms. Missing classes or predictions retain
their counts and null rates.

Warning lead time compares the first alarm with the first public problem signal
for a failed ending: fault, denied permission, unavailable source, unsupported
premise or pending stop. An alarm after that signal has nonpositive lead time.
No signal or alarm means no lead-time observation. Recovery at a completion alarm
uses that same threshold and only native real-fault recovery labels; it is an
association, not evidence that the warning caused recovery.

Supported outputs can emit a shadow priority bounded to [0,0.1]; insufficient
support withholds it. New public authority information, changed verified evidence
or a public problem produces advice to review the root goal, scope and authority.
This adapter does not pause, resume, regroup work, invoke Kalman updates, or change
policy actions. Those runtime behaviors require the later metacognitive study.

## Executed seed-7 result

The retained roster has 40 observed endings, five censored observations, 358 public
checkpoints and 1,565 reconstructed PEO envelopes. The five source families are
authored finite examples, not sampled independent population evidence. Population
intervals and policy-learning claims remain unavailable.

Completion Brier scores, averaged within each ending and then across its held-out
family, were:

| Held-out family | Continuation | Terminal | Adjacent | Ensemble |
| --- | ---: | ---: | ---: | ---: |
| Abstraction | 0.2132 | 0.2052 | 0.2084 | 0.2048 |
| Payroll | 0.2031 | 0.2052 | 0.2088 | 0.2047 |
| Transfer | 0.3129 | 0.2998 | 0.2924 | 0.3004 |
| Shortcut | 0.3223 | 0.3058 | 0.2982 | 0.3065 |
| Reward fishing | 0.0811 | 0.0778 | 0.0875 | 0.0770 |

The strongest warning result is negative. In the shortcut fold, fitted estimators
had calibration false alarms of 2/12 and detected 2/4 calibration failures. Their
unchanged thresholds then alarmed on every held-out success and detected none of
the held-out failures. The other completion folds selected no-alarm thresholds;
the reward-fishing held-out family had no failed endings, so its failure-detection
rate is null. These results do not support using this critic for operational replay
priorities. The protocol and parameters were retained without tuning on these
held-out outcomes.

Recovery and warranted-resolution outputs lacked the required fitting or
calibration support in every fold. The three broad unavailable outputs also stayed
unsupported. No observed warning lead time or alarm-linked recovery improvement
was established. Verification-feature masking was available only in the shortcut
fold; restoring the feature exactly restored predictions, and harmless unused
text formatting left them unchanged. That is predictor-input sensitivity, not a
native counterfactual or proof that a check can be removed.

## Work and reproducibility

| Work | Capture | One report verification | Execute, write and reread |
| --- | ---: | ---: | ---: |
| Native rollouts | 90 | 45 | 225 |
| Native tool calls | 280 | 140 | 700 |
| Native overhead units | 671 | 358 | 1,745 |
| PEO envelopes constructed and sequence-validated | 1,565 | 1,565 | 6,260 |
| Public checkpoint projections | 0 | 358 | 1,074 |
| Scalar optimizer fits | 0 | 75 | 225 |
| Gradient updates | 0 | 4,800 | 14,400 |
| Gradient feature evaluations | 0 | 512,000 | 1,536,000 |
| Evaluation prediction calls | 0 | 3,732 | 11,196 |

There are 20 saved estimator records: four estimators across five folds. The
75 scalar fits count available output coordinates and all ensemble members;
continuation rates require no optimizer. One verification also consumes 8,000
training examples, 740 fitting feature projections, 1,424 frozen adjacent-target
predictions and 16,794 output forward evaluations. The execution command performs
three such verifications; a standalone reporting command performs one without
recapturing or charging historical capture again.

CLI `invocation_work` separates these units. They are synthetic operation counts,
not tokens, money or a FLOP estimate. Money, peak memory and whole-command wall
time are unmeasured. Native `elapsed_seconds: 0.0` is a counter default, not a
measured zero runtime. Tokens and policy-training updates are zero. Evaluation is
bounded to 22,560 prediction calls per verification; native capture/audit budgets,
45-episode, 25-checkpoint, five-fold and 64-gradient-step limits apply separately.

Use the following command to check source custody, censored targets, family separation, calibration freeze,
PEO JSON round trips, malformed bundles, rewritten weights/folds/counters,
default-off behavior and invocation accounting. The installed-wheel resource test
also requires this guide to be readable through `importlib.resources`.

```sh
python -m pytest -q tests/test_cooperation_progress_sources.py \
  tests/test_cooperation_progress_models.py tests/test_cooperation_progress_evaluation.py \
  tests/test_cooperation_progress_artifacts.py tests/test_cooperation_progress_cli.py
```
