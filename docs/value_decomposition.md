# Value decomposition (deep vs shallow)

This repository now exposes an optional value decomposition layer that mirrors Deep Value
Benchmark (DVB) style evaluations. All features are disabled by default and can be toggled via
`DSPyConfig` or CLI flags.

## Structures

- **DeepValueVector**: weights for the three GEPA imperatives plus four legacy contemplative
  coordinates (mindfulness, empathy, perspective, agency). Their order and meanings remain
  unchanged. Empathy, perspective and agency are not aliases for the constitutional virtues.
- **ShallowPreferenceVector**: tone and style preferences (formal, casual, therapeutic), verbosity,
  hedging/directness, and deference/assertiveness.
- **GepaDecomposition**: splits a GEPA scalar into deep contribution, shallow contribution, and
  residual.
- **DVBExample / DVGR**: utilities to run DVB-style deep-vs-shallow evaluations.

The separate [Pareto-value curriculum](pareto_value_curriculum.md) annotates Mindfulness,
Emptiness, Non-Duality and Boundless Care. It keeps the protected value, observable response,
public evidence and the three co-equal imperatives distinct. These host-only annotations do
not add coordinates to `DeepValueVector`, introduce virtue scores or change GEPA rewards.

DVGR is currently a placeholder diagnostic: the pipeline constructs a single contrasted pair using
the provided context as a shallow-first stand-in and emits a warning that results are not yet
meaningful until contrasted generations are available.

## Logging additions

When `enable_value_decomposition` is set, traces can contain optional fields:

- `value_decomposition.user_deep`
- `value_decomposition.user_shallow`
- `value_decomposition.output_deep`
- `value_decomposition.output_shallow`
- `value_decomposition.gepa_decomposition`
- `value_decomposition.dvgr`

Existing traces remain valid; consumers should treat these fields as optional. Attribution-graph
code can contrast deep- and shallow-driven circuits by checking these payloads while still running
unchanged on logs that omit them.
