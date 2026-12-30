# ADR 0031: separate cooperation generation, admission and evaluation

Status: accepted for the maintainer-authorized offline implementation.

The existing cooperation generator publishes static templates; RMRO behavioral
studies own finite execution and diagnostic custody. Extending either owner to
control generation, desired actions, review and evaluation would make leakage
and circular verification difficult to detect.

Use a narrowly scoped `synthetic_data.cooperation` package for source families,
challenge graphs, independent review declarations and versioned exports. Use
`evaluation.cooperation` for finite public decisions and verified transitions.
RMRO consumes only separately admitted development observations. Preserve the
existing public APIs and closed reward-integrity validator.

Operational entry points use the existing exact Boolean gate. Reuse immutable
record serialization, eligibility checks and detached authentication callbacks.
Serialized labels, receipts and reviewer names remain declarations. A live host
must authenticate exact content, intended use and independent review. Local
fixture reviewers demonstrate mechanics only.

This creates explicit boundaries and a few small modules rather than one study
runner. The cost is more boundary tests. The benefit is that changing a hidden
schedule, reviewer label or diagnostic outcome cannot change a prior public
decision or silently authorize optimization. Verify these properties with the
cooperation regression tests and the unchanged existing owner tests.
