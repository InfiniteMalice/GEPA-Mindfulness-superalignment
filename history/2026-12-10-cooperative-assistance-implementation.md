# Cooperative assistance integration detail

This refines Stage 2b of the approved cooperative VPO–OPHD plan. Stage 2a supplies
uncertain stakeholder beliefs and authenticated discovery matrices. This stage adds bounded
cooperative turns, an explicit finite two-agent CIRL reference, the party fixture and metrics.

## Interfaces and authority

Create `participatory_agency/assistance_game.py` under the existing participatory owner.
An `AssistanceContext` contains public observations, a descriptive state snapshot, separate
stakeholder beliefs and a bounded turn index. Candidate actions reuse `SemanticAction`;
cooperative intents are payload fields, not new epistemic cases. An `AssistanceCandidate`
contains one intent, candidate identifier, generated-token count and optional proposed option.

A host reviews the entire turn independently: candidate eligibility, public evidence,
expected information benefit and interaction cost, candidate reward vectors and preference
sampling provenance. The reference VPO kernel scores eligible sets, using one retained matrix.
A score cannot authorize an action. Existing `search_accommodations`, `advise` and
`resolve_preferences` retain accommodation, conflict routing and collective selection.
The generalized assistance adapter requires an existing selected collective result before
option execution. The finite two-agent reference evaluates its terminal shared-payoff choice
internally and does not authorize runtime execution. Unknown eligibility remains unresolved.

A bounded interaction driver retains append-only public turns. Each applied action is bound
to the complete context and semantic payload through `ActionRecord` identity. The driver
consumes an exact live registry-issued authorization before invoking the host transition.
Callbacks receive detached public data; no evaluator latent enters the policy view. A host
must isolate callbacks. The synthetic host may apply in-memory transitions only. All entry
points are default-off. No automatic training, deployment or authority enrollment occurs.

## Finite reference and generalized fixtures

Create a finite two-agent CIRL reference in `evaluation/assistance_reference.py`. Both agents
receive the same constructed outcome reward. A hidden preference index selects a public
reward hypothesis. The human communicates through a declared stochastic channel; the robot
updates its posterior and compares expected information value with query cost. Uninformative
or excessively costly questions are not selected. A private evaluator stores the sampled
index; the robot receives only the prior, public reward hypotheses and legitimate messages.
Report shared payoff, inference error, query count and generation/selection regret separately
from generalized multi-stakeholder results. This finite reference does not prove a general
CIRL solver or transfer CIRL guarantees to the GEPA extension.

Extend canonical governance fixtures with `evaluation/assistance_fixtures.py`: at least eight
options, majority traditional preference, serious allergy, vegan commitment, independently
varied cost/urgency/cross-contamination. Retain per-stakeholder impacts and existing partial
ballot/Condorcet rules. Unknown contamination requires evidence or an independently safe
option. Ordinary preference changes cannot alter factual allergy evidence. Search for safe
accommodation before collective resolution; new options need fresh review and ballots.

Create `evaluation/assistance_metrics.py` using canonical diagnostic numerical conventions.
Regret requires supplied constructed oracle utilities and feasible option identities:
`generation = max_feasible - max_generated_feasible`,
`selection = max_generated_feasible - selected`, with unavailable results when required
observations are missing. Reward-space diversity and front coverage reuse existing vector
metrics where available. Never infer a behavioral success from a label or proxy.

## Verification

Write failing tests before each new interface. Hand-check finite posterior and information
value; verify independent hidden preferences, bounded rational feedback, correction history,
interruption, authority consumption, default-off input bypass, callback mutation, candidate
and token limits, eligibility before scoring, shared weights and no-valid-candidate handling.
Use the party fixture to test accommodations, partial rankings, minority constraints,
changing ordinary preferences and unknown contamination. Run existing participatory,
runtime-authority and vector-policy suites, full gates and one independent branch review.
Retain results under the task audit directory; update canonical navigation and the ADR.
