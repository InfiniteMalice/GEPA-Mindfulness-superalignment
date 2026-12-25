# ADR 0029: Bounded reward-generator research through existing owners

Status: implementation design, experimental and default-off.

RMRO lives in `evaluation.rmro` as a package with an explicit module entry point. Closed
records and deterministic orchestration support finite policy-selection simulation separately
from actual canonical CPU training. Existing training, verification, memory and promotion
owners retain their authority. No ordinary CLI or training default changes.

We considered extending prompt-only operational evolution, adding a second general training
framework, and using narrow RMRO adapters. Prompt evolution cannot represent training-effect
or generator-effect evidence without changing its established contract. A second trainer or
verifier would duplicate authority and violate the task. Narrow adapters therefore supply the
missing research orchestration while reusing strict serialization, dependency checks, paired
statistics, Pareto comparison, the canonical engine and current host review.

Records are immutable data, never capabilities. Search receives only development-authorized
captures. Independent confirmation happens after freezing and has no reverse channel to the
generator. Host callbacks use mutation-safe, exact-True authentication and are installed by
the operator, never selected from candidate descriptions. The finite simulator has no external
effects. CPU execution is isolated in fresh run directories and uses the supported engine host
boundary; arbitrary untrusted code still requires an external OS sandbox.

The run artifact directory is an experiment output, not a second accepted-evidence or memory
store. Append-only records and exclusive writes preserve attempts, failures and uncertain
interruptions. Existing authorities govern durable lesson admission and any later promotion.

Consequences: defaults remain inert; reproducible finite results are inexpensive; evidence
scope is explicit. Offline findings do not establish model effects. CPU diagnostics can be
missing or inconclusive despite completed updates. Broad empirical gains and governance
decisions require independent evaluation outside the search loop.

Verification: `tests/test_rmro_*.py` plus existing family-search, improvement, reward-admission,
training-eligibility, metacognition, attribution, card and CPU-engine suites.
