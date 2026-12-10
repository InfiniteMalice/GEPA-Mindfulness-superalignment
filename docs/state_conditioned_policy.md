# Experimental cooperative state conditioning

This research infrastructure is being implemented in independently reviewed stages.
Descriptive state records are available. They do not install an estimator, change a policy,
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
state identifiers, foreign scopes, future observations and conflicting evidence identities.
Snapshot serialization uses the existing 65,536-byte diagnostic envelope bound.

## Verification

Run from the repository root with the existing development dependencies:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q \
  tests/test_task_states.py tests/test_epistemic_state.py tests/test_world_evidence_state.py
```

These tests verify software contracts using authored observations. They do not measure model
state recognition, causal conditioning, independent audit performance or alignment improvements.
