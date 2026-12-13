# Model input provenance

Named devices and their sources live in the [physical catalog](../noblewoods/presets/fabric/catalog.yaml). A [system reference](../noblewoods/presets/hw/) specifies how many devices to install and where they attach. Derived limits and modeled values are shown by `noblewoods design CONFIG --inspect`.

## Guard policy

- A numeric YAML field needs a source on its record or an explanation in that record's `assumptions`. Use a document, named measurement, derived calculation, or stated design input.
- For a proxy or extrapolation, name its scope and a measurement or model that could replace it.
- Derivations should carry units and cite input data. Store nonstructural numerical choices in sourced configuration. The guard permits justified physical and derived constants in the [allowlist](../tools/constants_allowlist.yaml).
- When comparing performance or energy, keep workload, precision, rank layout and output-token denominator aligned, and identify each deliberate change to hardware or scheduling.

Run the provenance tests with `python -m pytest tests/test_assumptions_guard.py`. See [physical derivations](DERIVATIONS.md) for data and model entry points.
