# ADR 0030: Separate RMRO behavioral research protocol

Status: accepted for implementation under the maintainer's RMRO follow-up request.

RMRO v1 has frozen execution schedules, artifact readers and historical results. The follow-up
needs companion worlds, new finite actors, multi-generation schedules and a research certificate
lifecycle. Extending the canonical V5 case registry or changing the v1 defaults would mix
experimental outcomes with established denominators.

Use `evaluation.rmro.behavioral` for separately versioned, default-off experiments. Reuse
existing strict serialization, descriptor-based artifact I/O, PEO, numerical estimation,
credit, paired statistics, attribution and Decision-Process Card owners through narrow
adapters. Keep independent evaluation and review outside the proposal generator. Cards are
evidence, and research certificates are inert records with no execution or training authority.

Alternatives considered were modifying v1 in place and a standalone implementation with
duplicated owners. The former changes established contracts; the latter creates competing
definitions of evidence and authority. The selected adapter approach adds explicit version
boundaries while retaining existing protections. Finite simulations remain labeled authored
software fixtures, with real-model and mechanistic claims withheld without measured evidence.

Verification: behavioral boundary tests, unchanged V5 and RMRO neighbor tests, frozen reference
replay, source/host rejection tests and artifact readback. The task specification is
[RMRO behavioral follow-up](../specs/rmro_behavioral.md).
