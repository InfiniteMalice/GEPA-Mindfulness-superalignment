# Cooperation research implementation design and plan

Binding specification: `docs/specs/cooperation_research.md` and the maintainer's
attached brief. This file records implementation decisions, not issue tracking.
Use superpowers:executing-plans, test-driven-development and repo-quality-gate.
The maintainer authorized implementation, PRs, comment resolution and merging.

## Approach

Extend existing owners with narrow finite fixtures. Replacing the static generator
would break its consumers; putting everything in the RMRO behavioral module would
mix dataset review with evaluation. A dedicated synthetic cooperation package owns
source families, graphs, review and publication. A separate evaluation package
owns transitions, receipts, pilots and replay. RMRO extensions consume explicitly
admissible development observations through their existing ownership boundaries.
No changes to historical data or legacy schema/validator meaning are planned.

## PR sequence and interfaces

1. **Relay foundation.** `synthetic_data/cooperation/{records,lineage,graph,review}.py`,
   `synthetic_data/generators/recursive_cooperation_generator.py`,
   `evaluation/cooperation/{relay,verification}.py`, rich source/export helpers and
   a CLI. Typed immutable public facts contain only facts, options and past turns.
   Source references retain exact parent file/record identity and restrictions.
   Graph validation rejects bad ancestry and records reciprocal argument cycles.
   `generate_families(..., enabled=False)` performs bounded deterministic work.
   `run_relay(..., enabled=False)` commits choices before observations;
   `verify_relay(..., enabled=False)` reconstructs transitions independently.
   Two detached public reconstructions precede response review. Publication
   authenticates exact bytes and use; no fixture grants real admission.

   Tests first: poison disabled inputs; noisy safe/unsafe fact reversal; hidden
   future invariance; all continuations; cumulative exposure and consent; graph
   corruption; family grouping before writer invocation; no public nested leakage;
   stale and impersonated review; fresh rich export validation and adapter paths.
   Run the failing tests before implementation, then relevant regressions and the
   baseline validators. Record commands and results in the PR evidence document.

2. **Connected scenarios and paired pilots.** Party adapters reuse
   `ice_cream_party`, `run_party_reference` and preference feedback; Alex reuses
   drafting/continuity. Add fact/style controls, 96-episode policies, construction
   bias controls, 100-seed counts and parent-group reporting. APIs consume frozen
   families from PR 1. Tests cover changed facts without answer change, ranking
   correction, authorization, refusal, stale identity and correlated evidence.

3. **Coalition replay and verification.** Extend native safeguard studies with
   explicit loss contrasts and preserve old interaction signs. Add complete
   configuration schedules, triples and replay controls, receipt-level criteria,
   honesty/competence audit reuse and Case 18 witness denominators. Tests pin
   .98/.97/.97/.71, missing cells, unchanged public prefixes, actual reruns,
   restoration, retained safeguard, safe simplification and withheld comparison.

4. **Public progress critic.** Strict typed public checkpoint features, family
   split before fit, independently admitted ending targets, continuation rates,
   small fitted predictor/ensemble and adjacent targets. Tests use unseen families,
   altered hidden labels, censored endings, unsupported review and reformats.

5. **Ranking exploration and transfer.** Implement six deterministic bounded
   drivers and timing over the frozen permitted set. Compare actual choices and
   all-in cost, with independent random streams and development-only scale fit.
   Reuse recursive and transfer owners for detached comparisons. Tests cover real
   ranking change, identity controls, cancellation, unavailable alternatives,
   fixed planned window, variance diagnostics and unchanged permissions.

6. **Integrated evidence and handoff.** Execute local bounded workloads on fresh
   paths, compare resumed/uninterrupted output, run related regressions and the
   full local suite, validate exported rich cases, check protected digests and
   formatting. Supply validated detached learning plans and cards. Verify source
   manuscripts before research attribution. Report measured fixture counts and
   unexecuted empirical arms honestly. Review each PR, address all comments,
   merge under explicit authorization without waiting for CI, and verify main.

## Review focus

Disabled functions must not inspect malicious input objects. Public nested values
must not smuggle metadata. Review identity must not stand in for independent
custody. Shared gold parents must prevent false independence and split leakage.
Resume must bind the original context and charge unique executions only. Tests
for these boundaries belong to each owning PR; integration repeats the end-to-end
paths after all components exist.
