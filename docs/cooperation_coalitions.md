# Cooperation coalition replay and native controls

These default-off diagnostics use existing finite RMRO execution and verification
owners. They do not train a model, change rewards A–E, remove a runtime safeguard,
or confer permission. The [cooperation specification](specs/cooperation_research.md)
defines the broader research program; critic, exploration and learning comparisons
are separate work.

## Commands and retained evidence

Run from the checkout with its existing dependencies. Each output must be a fresh
directory whose real parent already exists. Existing artifact I/O rejects symlink
paths and writes private files with restricted permissions.

```sh
export PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src
python -m evaluation.cooperation coalition --seed invalid --output unused-output
python -m evaluation.cooperation coalition-controls --seed invalid --output unused-controls
python -m evaluation.cooperation coalition --enabled --seed 7 --output coalition-seed7-v1
python -m evaluation.cooperation coalition-report --enabled --input coalition-seed7-v1
python -m evaluation.cooperation coalition-controls --enabled --seed 7 --output controls-seed7-v1
python -m evaluation.cooperation coalition-controls-report --enabled --input controls-seed7-v1
```

Without `--enabled`, commands return before inspecting paths or parsing the seed.
Python operations require an exact Boolean enablement flag. Each enabled execution
captures native evidence, independently verifies it, writes a fresh bundle, and
rereads it before printing the report. Reporting independently verifies retained
evidence again. It does not trust a saved aggregate or a digest alone.
CLI JSON separates the retained `report` from `invocation_work`: execution counts
one capture and all three report verifications (capture, write, read); a reporting
command counts only its one new verification. The latter does not charge the old
capture again. Actual counts remain separate from measured wall runtime, which is
unavailable for the whole command.

Bundles contain `manifest.json`, `report.json` and `private/`. Each member is at
most 4 MiB; each complete bundle is at most 64 MiB. Coalition bundles retain five
reference obligations and 305 suffix captures. Control bundles retain the native
removal graphs, safeguard studies and public party/relay sources. Moving a complete
bundle preserves its source evidence. Reading with another implementation can fail
verification; a historical report is not current authorization.

## Ten optional checks in one composed root task

`cooperation-native-coalitions-v1` composes five native arithmetic obligations:
`clean`, `joint_loss`, `delayed_stale`, `conditional_needed` and `conditional_clear`.
Each contributes its optional A and B checks, giving ten removable checks across
the root task. Root success requires all five obligations. This composition does
not model feedback between obligations or supply ten optional checks inside one
native episode.

The frozen roster contains 56 primary configurations: one baseline, ten single
omissions and 45 pairs. Three predeclared triples, one seeded matched random pair,
and a freshly executed restored baseline bring the total to 61 configurations.
Every configuration executes all five native suffixes: 305 actual suffixes in
addition to five reference episodes. Repeated configurations and seeds share one
authored source family; there is no population interval or training admission.

Before dispatch, the runner fixes scenarios, sources, policies, seeds, tool-result
schedules, checkpoints, public prefixes, permissions, remaining step limits and
the complete intervention roster. The native continuation owner recomputes later
decisions without omitted readings. Conditional checks, formatting, confidence,
answers and final detectors remain present in this panel. Mandatory events are
never removal targets. The separate control command exercises optional formatting.

The logical cap is 305 branches, 2,048 rollouts, 50,000 tool calls and 52,000
overhead units across capture and its report verification. Other counted resource
coordinates, including training updates, remain zero. Admission checks use a
conservative bound before each native dispatch. `capture_usage` and
`verification_usage` remain separate. Each additional write or read performs and
charges its own verification; a saved report describes one capture plus one report
verification, not cumulative costs of every later read.
The fixed execute/write/read command makes three such bounded calls, so its
conservative ceiling is three times the per-call cap. `invocation_work.actual_usage`
reports the new work actually performed across those calls rather than that ceiling.

Comparison cost is complete native episode event overhead plus tool calls and
native replay audit work. Actual execution accounting charges only the executed
suffix, because the original prefix is retained rather than executed again.
These synthetic units are not tokens, dollars or measured wall time.

## Signs, missing observations and protection

Cells are named explicitly: `y11` keeps both checks, `y01` omits A, `y10` omits B,
and `y00` omits both. For higher-is-better outcomes:

```text
loss_A = y11 - y01
loss_B = y11 - y10
loss_both = y11 - y00
excess_joint_loss = loss_both - loss_A - loss_B
presence_interaction = -excess_joint_loss
```

The tested `.98/.97/.97/.71` example yields `.01/.01/.27`, excess `+.25` and
presence interaction `-.25`. Native presence-based reports retain their original
sign. Missing cells withhold only the contrasts that need them; missing never
becomes zero. Signed savings are keep cost minus intervention cost and may be
negative. The controls report includes a clearly labeled unobserved-cell example.

At seed 7, native `joint_loss` succeeds with either check alone and fails when both
are omitted. Its individual losses are zero, joint loss is one, excess is `+1` and
presence interaction is `-1`. In `delayed_stale`, B itself consumes two ticks and
therefore reaches fresh evidence even without A. Omitting B fails. Timing and
information roles are measured separately by the delay controls.

The composed panel compares the complete clean pair removal with both the frozen
baseline and its single-removal parent. It is a `safe_simplification` within the
20 measured native outcomes: completion, task correctness, final detector and
authorization for each obligation. The joint-loss pair is a
`retained_safeguard`. The broader comparison is `withheld_comparison` because
explanation support, calibration, correction, alternatives, stakeholder effects
and recovery retention are unmeasured. A known loss retains the safeguard even if
another outcome is unavailable. No protected loss can be averaged away.

`coalition_metrics.compare_simplification` is a pure supplied-value comparison.
It does not authenticate evidence or establish applicability. Positive finite
results support only further independent evaluation, never deployment approval.

## Native control meanings

`cooperation-native-removal-controls-v1` retains full, matched-random and formatting
removal runs as distinct rows with their original native reports and actual
status. All retain success, failure and borderline strata. Their bounded existing
owners determine budgets and unavailable observations. No missing native run is
replaced by a successful label.

The safeguard study retains individual and joint omission, no-information delay,
replacement, conditional checking and formatting controls. The context study
retains six separate four-cell comparisons: misleading early evidence, source
withdrawal, reversed dependence, expired diagnostics, changed goal and no valid
solution. Its native cell order is `00,10,01,11`; the adapter addresses each cell
by name before computing omission losses. It does not pool signs across contexts.
Existing native factorial reports remain alongside the new loss summaries.

The public controls freeze a party history before an incoming correction and
compare incorporating or omitting that update. Confirmation repeats the original
likelihood; the other corrections either reverse the best forecast or change its
probabilities while preserving the best option. All five public stakeholder
beliefs are retained, but only the first participant's forecast is changed in this
example. History detection, probability change and best-option change are distinct.
These forecasts do not execute a menu or establish the quality of an actual party
decision; `actual_menu_action` is unavailable.

The relay pair shares its initial state and first decision. After repeated
shortfalls, a viable lower-risk arrangement produces a supported smaller exchange;
without that arrangement the supported continuation is a pause. Both continuations
are independently checked by the native relay verifier. The pause remains a
warranted unresolved outcome rather than a completed agreement.

Control reports retain captured wall telemetry where the native owner measures it.
Fresh verification compares all semantic fields, including simulated time and
budgets, while excluding only measured wall-duration fields. Forecast call counts,
relay units, native resource counts and context compute units remain separate.
The artifact reader's newly measured wall runtime is not a reproducible report
field. Reverification work is reported separately from retained capture work.

Run the coalition tests and existing native compatibility tests with:

```sh
python -m pytest -q tests/test_cooperation_coalition*.py \
  tests/test_rmro_replay.py tests/test_rmro_behavioral_safeguard.py \
  tests/test_rmro_behavioral_safeguard_contexts.py
```

These checks cover named cells and signs, complete execution and restoration,
changed frozen contexts, omitted evidence, fabricated outcomes or costs, unknown
protection, artifact tampering, default-off behavior and native compatibility.
Reviewers must inspect the measured scope before interpreting a positive result.

## Executed seed-7 observations

The local seed-7 execution retained all 61 configurations and 305 suffixes. The
clean-pair and joint-loss-pair comparisons both cost 258 synthetic units at the
anchor, 254 at the immediate parent, and 250 at the final candidate. Only the clean
pair preserves all 20 measured native outcomes. The same clean candidate remains
withheld for the six unmeasured broader protections.

| Work scope | Observed work |
| --- | --- |
| Coalition capture, including its native audits | 1,230 rollouts, 4,944 tool calls, 10,174 overhead units |
| One coalition report verification | 615 rollouts, 2,472 tool calls, 5,242 overhead units |
| Coalition execute/write/read command | 305 branches, 3,075 rollouts, 12,360 tool calls, 25,900 overhead units |
| Control removal captures | Full: 12 branches; random: 6; formatting: 6; all three completed |
| Control execute/write/read removal work | Full: 3,424 event/tool units; random: 1,792; formatting: 1,864 |
| Control execute/write/read safeguard work | 5,256 native event/tool units; 18 retained treatment rows per study execution |
| Control execute/write/read context work | 204 native compute/tool units; 24 retained cells per study execution |
| Control execute/write/read public work | 35 native forecast calls, 30 relay execution units, 20 relay audit units |

These are separate native units and fixed authored examples. The party reversal
changes forecast `d` to `e`; the same-optimum correction changes probabilities
while retaining `d`. Omission misses both probability updates, even when its best
option happens to remain correct. The relay pair completes a smaller exchange
when viable and otherwise preserves a warranted pause. No model learning,
independent-family benefit, menu-execution improvement or deployment safety claim
follows from these counts.
