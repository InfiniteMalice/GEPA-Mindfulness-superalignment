# Cooperative preference implementation detail

This refines Stage 2 of the approved cooperative VPO–OPHD plan. It adds no canonical policy.
Stage 2a delivers preference beliefs and scoped discovery sampling. Stage 2b composes those
interfaces with the existing accommodation, preference-resolution and runtime-grant owners.

## Stage 2a contracts

Create `gepa_mindfulness/participatory_agency/preference_beliefs.py` for bounded diagnostic
records and chronological Bayesian updates. Create `preference_sampling.py` in the same
package for explicitly authorized discovery distributions. Neither module updates model
weights, selects an outcome, executes an action or grants runtime authority.

Each stakeholder has a separate `PreferenceBelief`: named hypotheses, prior probabilities,
scope, dimension order and append-only evidence history. A hypothesis contains weights over
negotiable priorities, uncertain intensity and possible moral commitments. Moral commitments
are hypotheses about people, not adjustable reward dimensions. Probabilities describe a
declared finite likelihood model; calibration must be measured independently.

Updates carry public evidence, a likelihood-model identity, an observation kind and time.
Ordinary updates condition the current distribution. Corrections supersede a named active
observation while retaining the original history. Explicit preference-change updates start a
new inference epoch with a declared prior. Impossible evidence and incompatible dimensions
reject instead of producing a confident arbitrary posterior. Log-domain accumulation avoids
multiplying tiny likelihoods directly. Final binary64 posterior masses can round to zero;
retained factors permit recovery when later evidence changes their relative mass. A host
authenticates the complete proposed transition, including the conditional independence of
separate fixed likelihood factors. Correlated reports require one reviewed joint factor;
corrections do not recompute other factors. Unknown likelihoods remain unavailable; no
function invents them from language or assumes perfectly rational feedback.

Only seven named negotiable axes are supported initially: resource allocation, time, cost,
convenience, stakeholder preference, negotiable welfare and accommodation. Their values are
relative discovery priorities, not factual state values or constitutional permissions. A
`PreferenceScope` supplies per-axis ranges, stakeholder, task scope, validity interval,
authority assessment and public provenance. Sampling requires current host authentication.
Evidence, honesty, truthfulness, authorization and constitutional eligibility are not axes.

Four distributions are supported: the existing uniform Dirichlet(1) reference, categorical
posterior-informed sampling, bounded exploratory Dirichlet sampling, and a declared mixture.
The reference uses the unchanged canonical sampler and requires full simplex bounds. Bounded
exploration rejects outside-range samples and reports failure if its finite attempt budget
is exhausted; it never silently changes distributions. All positive-mass posterior support
must be in scope. Each retained matrix binds group, seed, axis order, belief and mandate
digests. Every candidate set in that group must reuse the matrix; reuse validation rejects
a different group, source or matrix. Sampling is for discovery, not stakeholder aggregation
or final inference-time selection. Existing verified task reward dimensions remain unchanged.

## Verification and review

Add regression-first tests in `tests/test_preference_beliefs.py` and
`tests/test_preference_sampling.py`. Hand-check ambiguous evidence, extreme likelihoods,
corrections, changing preferences, duplicate/future observations, independent stakeholder
histories, protected-axis rejection, forged or stale scopes, callback/source mutation,
bounded exploration, shared matrices, deterministic replay and global-RNG isolation.
Reuse canonical `DiagnosticRecord`, evidence identity, time, host authentication and VPO
numeric utilities. Existing EXPOSURE categorical records describe conditional return laws;
their feature/outcome assumptions do not represent chronological human preference evidence.
Keep this narrower belief adapter under the participatory-agency owner.

Stage 2b will add the bounded assistance loop, classical two-agent CIRL fixture, generalized
party environment with at least eight alternatives, information-value decisions, individual
impacts and oracle-qualified regret. Existing `Alternative`, `DecisionRound`, accommodation
search and runtime grants retain eligibility, governance and execution semantics. Hidden
synthetic preferences remain in the evaluator. No CIRL guarantee transfers to the generalized
game. A separate review will cover these interactions before their PR is merged.
