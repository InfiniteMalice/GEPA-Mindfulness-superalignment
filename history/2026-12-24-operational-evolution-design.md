# Operational development evolution

The task is to close the bounded proposal, evaluation, and deterministic Pareto loop through the
existing DSPy compiler without widening scientific acceptance authority. Existing
`gepa_mindfulness.coevolution` supplies durable authoritative candidate registration and held-out
acceptance; it will remain unchanged. Its `MetricDirection` enum and the existing canonical
`content_digest` primitive are reused. The existing synthetic value comparator has different
value/evidence semantics and cannot rank optimization metrics.

The new `gepa_mindfulness.operational_evolution` module owns immutable prompt candidates,
parentage, typed proposer/evaluator contracts, finite budgets, objective validation, receipts for
all attempted proposals, deterministic acceptance checks, and a direction-aware Pareto archive.
Only validated `PublicBenchmark` snapshots explicitly marked `development` enter callbacks.
Pilot and undeclared manifests are rejected before callbacks. Reflection text is retained as
untrusted text and cannot set scores, acceptance, generation, or ancestry.

An evaluation must supply exactly the configured finite objective values and a nonblank evidence
reference. Hard bounds and baseline non-regression checks always run. Pareto comparison uses
exact objective comparisons; tolerances only govern baseline regression so they cannot create
cyclic domination. Equal metric vectors keep one representative, selected by candidate hash.
Budgets count the seed, failed callbacks, invalid/duplicate proposals, and each attempted candidate.
Search patience counts generations without an improved archive; failed and regressing attempts
remain in the returned receipt sequence. The result is an immutable development report, with
`confers_authority=false`; it never creates V5 records or writes to an authority catalog.

`GEPACompiler.compile_evolution` clones the supplied module, applies each candidate's prompt
instructions, evaluates that actual clone through an injected callable, and returns the selected
clone together with its receipts. Existing Bootstrap/MIPRO and mock pipeline behavior remains
separate. No DSPy installation is required for the injected structural test doubles.

Implementation proceeds test first: contract and budget failures, accepted/tradeoff/regression
sequences, tampering and public split rejection, then the compiler integration. All checks use the
existing interpreter without cache writes, network, services, packages, Git mutations, or gates.
The host remains responsible for authenticating evaluator measurements and externally isolating
callbacks from protected files, credentials, network, subprocesses, and unbounded execution.
Python callbacks are not an operating-system security boundary; the library caps callback
invocation counts, not calls a callback performs internally or its elapsed time.
