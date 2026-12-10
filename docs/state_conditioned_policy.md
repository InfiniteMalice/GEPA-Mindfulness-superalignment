# Experimental cooperative state conditioning

This research infrastructure is being implemented in independently reviewed stages.
Descriptive state records and supervision-coverage analysis are available. They do not
install an estimator, change a policy,
authorize an action or supply training rewards. Cooperative preference inference, conditioning,
OPHD replay and combined behavioral experiments are not yet implemented in this stage.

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

## Verification

Run from the repository root with the existing development dependencies:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q \
  tests/test_task_states.py tests/test_epistemic_state.py tests/test_world_evidence_state.py
python -m pytest -q tests/test_state_coverage.py
```

These tests verify software contracts using authored observations. They do not measure model
state recognition, causal conditioning, independent audit performance or alignment improvements.
