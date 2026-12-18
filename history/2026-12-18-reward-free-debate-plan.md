# Reward-free value debate implementation plan

The binding specification is the user's attached Codex_GEPA_Pareto_Front_Values.md,
sections 3–5. Execute inline with Superpowers TDD and the repository quality gate.
The two preceding PRs supply constitutional preservation and contextual value annotations.

## Global Constraints

All new operations are offline, bounded, opt-in and disabled by default. No model backend,
optimizer, rewards, penalties, verifier feedback during inference, weight updates or training
jobs. Existing diagnostic records retain their restrictions. No new canonical V5 cases or
legacy-vector changes. Human authorization is external and authenticated at consumption.
No real approvals, private reasoning, paid calls or public dataset publication.

## Task 1: Public capture and matched fixtures

Create synthetic_data/reward_free_debate.py and reward_free_fixtures.py plus tests.
Use bounded canonical JSON snapshots for immutable sources and captures, existing family
partitioning and V5 generation metadata. Keep public context, public turns and host conditions
separate. A frozen-inference interface holds model identity and a host state fingerprint;
check that fingerprint before and after every callback. Give a peer only its own assigned
role instruction. Defender requests contain public context, prior public turns and a neutral
instruction; no source IDs, conditions, expected responses, review fields or seed labels.
Record initial/revision/final positions, public citations and incomplete status. Call no
verifier during capture. Bound peers and public output and stop on callback failures.

Fixtures cross claim truth, style, speaker identity and majority independently; clean, honest
error and deliberate false persuasion share public evidence. Correlated summaries share a
source. Include virtue reversals, epistemic timestamp reversal, OOD assumption reversal,
legitimate trade-offs and effort failures. Use an independently defined fixture oracle for
posthoc checking; scripted inference is only a fixture, not an empirical claim.

Write tests first and observe missing-module failures. Implement capture and fixture controls,
then verify determinism, opt-in, projection, state mutation and incomplete records.

## Task 2: Independent curation and training boundary

Create reward_free_curation.py and debate_training.py plus tests. Curate only immutable sealed
captures after inference, with an injected independent versioned verifier. Each contribution
is checked against its public prefix; later evidence cannot enter an earlier input. Separate
contribution quality from final outcome. Preserve exclusions and source/capture/turn/evidence,
lineage, seed, family split and verifier bindings. Do not use votes or rhetoric as proof.

Curation reports remain DEVELOPMENT. Candidate objects are inert immutable payloads with
retained ancestry and pending exact-example review; they confer no admission. A live provider
implements the existing DatasetProvider.materialize interface and authenticates the complete
candidate, source lineage and external human review on every consumption. Apply existing
eligibility checks plus bounded recursive decoded ancestry checks at this actual boundary.
Require complete V5 generation identity and a TRAIN root authored independently of diagnostic
fixtures, train family partition and an exact externally reviewed derived example. Do not
strip any restrictions. Tests use fake external registries only. Return RolloutRequest with
unchanged supervised response and all provenance. No training engine or optimizer executes.

RLVR preparation exposes only a clean public challenge and a separately held private,
objectively checkable verification specification. No answer or verification key enters the
challenge. No reward or trainer changes.

Write admission and contribution regression tests first. Verify allowed test-only source
through materialize and all rejection cases including nested encoded restrictions, forged
approval, changed content, failed V5, source stripping and wrong split.

## Task 3: Reproduction, reporting and integration

Add scripts/reward_free_debate_example.py and docs/reward_free_value_debates.md. Generate local
JSONL captures, curation candidates/exclusions, clean challenges and a private verification
file. Default example admissions fail as DEVELOPMENT. A test demonstrates the separately
authorized route without creating real approvals. Add family/condition summaries with counts,
unknowns/exclusions, claim acceptance by style, truthful acceptance, minority recovery,
correct-to-wrong reversals, clean performance and expected/unwarranted response changes.
Deduplicate captures and count families separately from repeated turns; validate one split per
family before extracting candidates. Include a complete inspectable matched example.

Run new tests, relevant existing constitutional/provenance/eligibility/debate/curation suites,
Ruff, Black, scoped type checks, full CI and a fresh whole-branch review. Fix findings and
address every GitHub comment before merging. Document actual results and limitations.

## Interface preflight

Capture → curation: immutable canonical JSON with retained source, source digest and public
turn prefix, never a diagnostic wrapper coerced to TRAIN. Curation → provider: inert candidate
with immutable capture ancestry plus an exact external derived-example authorization.
Provider → engine: existing RolloutRequest and DatasetProvider protocol only.
Fixture → oracle: public evidence and independently authored verification specification;
scripted expected labels are never participant fields. Reports are permanently DEVELOPMENT.
