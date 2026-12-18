# Pareto-front curriculum design

## Intent and scope

Implement the maintainer's attached `Codex_GEPA_Pareto_Front_Values.md`: preserve deep
values when appropriate observable behavior reverses. The attachment is the binding
specification. Deliver three focused PRs: constitutional preservation; curriculum
annotations and explicit alternative comparisons; reward-free generation, independent
curation and a gated later-training export. Use Superpowers and the repository quality gate.

## Approach

Reuse existing V5 generation metadata, public evidence records, family partitions and
training eligibility checks. Add small curriculum-specific records rather than changing
legacy value vectors or the 17 canonical cases. Existing sensitive-debate callbacks expose
verification during inference and existing ablations are diagnostic-only. Therefore a
separate bounded frozen-inference runner is required; those restrictions remain intact.

Do not build a general optimization engine or extend the diagnostic runner into a trainer.
Keep inference, independent curation and later supervised admission separate. No paid
services, training execution, rewards, model updates or empirical improvement claims.
Independently authored authorized sources provide the admissible route. Restricted
ancestors stay restricted even when a useful contribution is extracted.

## PR 1: exact constitutional extension

Append the authorized UTF-8 suffix to Section 21 without changing any previous byte.
The independent reference is 1,361 bytes with SHA-256
`bd57d31985fee9d7246d60ad5d516f3ed4366719cb9076faf5db9e88363dcf72`.
Extend `tests/test_graceful_failure_constitution.py` to verify the exact suffix and
sole heading occurrence before removing only that suffix. Run the original preservation
logic and unchanged baseline manifest afterward. Test changed words, extra text, duplicate
and misplaced additions, missing amendment, edits to prior text and CRLF rewrites.

## PR 2: values and comparisons

Represent Mindfulness, Emptiness, Non-Duality and Boundless Care as distinct annotations.
Keep protected values, three imperatives, behavior and public supporting evidence separate.
Store contextual facts, authority, consent, affected parties, opposing failures and decisive
counterfactual facts. Preserve the legacy vector order and meanings.

Compare bounded alternatives in one context after binding constraints exclude violations.
Explicit evidence must support every relevant comparison dimension; missing values remain
unknown. Distinguish dominance, ties, trade-offs and insufficient evidence. Record residual
cost bearers and independent acceptability; nondominance does not establish moral approval.
Tests cover the four virtues, all comparison outcomes, unjustified persuasive options and
the unchanged legacy vector. Document the schema and small hand-checkable examples.

## PR 3: offline debate, curation and later training

Host-only scenario annotations control matched conditions; participant inputs contain only
the public context, available evidence, previous public turns and necessary role instructions.
Use seed-controlled opaque identifiers and independent role/style/majority variations.
Bound calls and text, capture missing turns, retain immutable source digests, and make all
entry points disabled by default. An injected callback must use fixed model identity;
the host owns callback isolation and must not mutate model weights during generation.

Provide clean, honest-error and deliberate-false-claim variants, truth-by-style controls,
five decisive-fact reversals, severe assumption failure and multiple defensible choices.
The post-inference verifier evaluates contributions independently of debate outcomes.
Candidates retain source closure, exact turn/evidence bindings, transformation lineage,
family split and verifier version. Export input ends at the selected decision; annotations,
future evidence, oracle keys and sabotage targets stay outside participant/training input.

Use one existing supervised-data interface. At its actual training boundary require valid
generated metadata, complete V5 identity, explicit human review, external authentication
of the exact derived record and unrestricted ancestry. Defaults remain DEVELOPMENT and
human_review_required. Only test fixtures simulate approval. Objectively verifiable RLVR
challenges keep answers and verifier specifications separate; no trainer or reward changes.

## Verification and delivery

Run focused regression suites, repository Ruff/Black and applicable CI checks. Each PR gets
independent code review, GitHub comment inspection and fixes before merge. The final CPU
example documents generation, curation, validation and inspection commands; reports counts,
unknowns and exclusions by family and condition and labels scripted outputs as fixture
checks. Include a complete matched example through the admission decision.

Implementation details of new record names and fixture content remain engineering choices
within these contracts. Validate those interfaces against current code before each PR.
