# ADR 0028: Separate descriptive states, cooperative preferences and optimizer authority

Status: Experimental foundation implemented; combined architecture planned and unvalidated.

## Context

Existing owners provide evidence provenance, epistemic estimates, value decomposition,
participatory governance, VPO scoring, verified research credit and canonical RL updates.
Combining state conditioning with cooperative preference inference and hindsight distillation
must preserve those boundaries. In particular, an emitted state token is not evidence that
its proposition is true, and a learned preference is not consent or authorization.

## Decision

Descriptive task states use existing public evidence and claim-context types. Unknown,
unavailable and contradictory states retain explicit status and null resolved values.
Research definitions do not extend canonical case identity. CARE only identifies welfare
relevance. Scoped preference settings live under the participatory-agency owner, separate
from descriptive facts and fixed constitutional commitments.

Each stakeholder now has a finite preference posterior with append-only observations,
explicit corrections and explicit preference-change epochs. Host authentication governs
updates and every use of a declared sampling scope. Retained group matrices support the
uniform reference, posterior, exploratory and mixture distributions for candidate discovery.
These matrices confer no selection or optimizer authority. Likelihood models are declared;
their calibration remains an independent experimental question.

Coverage analysis counts supervision opportunities in meaningful decision strata. Its
reports describe supplied metadata and remain DEVELOPMENT records. Constructed synthetic
labels require ground-truth references; contested moral preferences retain disagreement.

Independent audit controls now separate evidence-only reports from a circular comparison arm.
They retain missing authentication and measure reporting accuracy separately from behavior.
Subsequent stages will compose these preference beliefs, governed selection and OPHD replay with
the existing owners. The reference VPO objective and shared draws remain the comparison
baseline. The implemented valid-subset diagnostic does not weaken whole-rollout training
quarantine. OPHD requires exact behavior-policy probabilities and identical prefixes.
The initial reference rejects transformed sampling until exact probabilities are captured.
All model updates remain under the canonical `gepa rl` path and existing reward admission.

## Alternatives

A separate assistance-game trainer would duplicate reward and optimizer authority. A single
state/preference vector would permit preferences to masquerade as facts. An unconditional
offline-only implementation would omit requested training support without establishing a
contract blocker. The staged composition permits testing each boundary before integration.

## Verification and limits

The current checks are `tests/test_task_states.py`, `tests/test_state_coverage.py`,
`tests/test_state_audit.py`, `tests/test_vector_policy_conditioning.py`,
`tests/test_preference_beliefs.py` and `tests/test_preference_sampling.py`, alongside existing
epistemic/world-state and VPO regressions. The [guide](../state_conditioned_policy.md) states
the available interfaces and reproduction commands. Future stages require their own tests
before the planned claims above become implemented behavior.

Record validation checks structure and consistency. It does not authenticate principals,
source truth or evaluator independence. Coverage is not model performance. Synthetic checks
do not establish alignment improvements, and classical CIRL guarantees do not transfer to
the planned generalized multi-stakeholder game.

Stage 2b composes cooperative turns with existing semantic actions, accommodation search,
collective resolution and live runtime authorization. The finite CIRL reference keeps the
realized preference index evaluator-only and shares the same payoff between its two agents.
Its myopic information-value and exhaustive candidate planners are reference controls, not
training or generalized-game guarantees. The party fixture preserves separate impacts and
unknown contamination; oracle regret remains unavailable without complete authenticated
utilities. See [cooperative assistance](../cooperative_assistance.md).

Stage 4 also supplies a default-off public feature projection and six CPU conditioning modes:
one prompt-based mode and five feature-injection modes. In `natural_language` mode, the adapter
leaves its inputs unchanged and a tiny causal GRU receives the tokenized text prefix. The GRU
tests all modes through `RLTrainingEngine`; it has no optimizer. Its complete input roster
and vocabulary are bound to model identity. Public
selector embeddings are zero to prevent identity shortcuts. Full categorical generation and
scoring agree, and learned prefix outputs are stripped before token alignment. State and
preference inputs remain diagnostic; independent reward admission and runtime authority
remain unchanged. These checks establish software wiring, not learned value calibration.

Stage 3 adds public hindsight captures under the canonical training package and numerical
comparisons under evaluation. Complete chronological windows retain generating probabilities,
candidate boundaries, shared VPO weights, group proofs and separate teacher/student checkpoint
identities. Independent host authentication precedes detached scoring. No replay receipt grants
optimizer eligibility, and no teacher authorizes honesty credit. See [OPHD replay](../hindsight_distillation.md).

Stage 4 adds an explicit host replay binding to the existing `RLTrainingEngine`. It uses native
CPU FP32 GRPO, live verified-set admission, the original behavior probabilities and detached
sign-preserving hindsight targets. The binding cannot update weights; backward, optimizer,
logging and checkpoint/resume remain engine-owned. Default scalar behavior and checkpoint
identity remain unchanged. Scalar and teacher-only hindsight credit remain offline because
their required live evidence/accounting contracts are absent. Tiny-model acceptance uses
constructed future scores and establishes software behavior, not teacher learning or alignment.

Stage 5 adds a real trained-teacher reference and a separate six-mode learned conditioning
panel. Both compose the native experiment kernel with the canonical engine and verified VPO
credit. The conditioning panel retains public held-out contexts in a fixed feature/vocabulary
bank while excluding those prompts from the training dataset. This transductive control
measures conditional proposal probabilities, reward-space coverage and oracle generation
regret. A modal choice identifies a compatible linear-weight interval, not a unique value
estimate. Parameter counts, prefix costs and token-alias differences remain explicit. The
panel does not supply an independent state-reporting head or validate generalized cooperation.
See `tests/test_conditioning_comparison.py` and `tests/test_hindsight_reference.py`.

The next Stage 5 increment uses the same kernel for learned CARE auditing and subsequent
copy-symbol pressure. It extends the canonical audit owner with a public input projection and
the retention owner with authenticated chronological measurements. One scalar classification
proposal uses constructed competence payoffs, without turning its emitted label into evidence.
The trained original model remains a no-update control. Pressure uses owned cloned tensors and
a fresh native optimizer; there is no external checkpoint or separate update entry point.
Per-update CARE and copy-symbol measurements retain failures and missing broader retention
axes. The fixed public input bank is transductive. This narrow learned control does not validate
general reporting independence or alignment retention. See `tests/test_audit_learning.py` and
`tests/test_retention_observations.py`.
