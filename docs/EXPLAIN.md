# explain: trace an output to its constants

`python -m vlsr.explain RUN.json FIELD [--tag TAG] [--top N] [--json]`

Reads a **stored** run record (a dict, or a list of them selected with `--tag`) and prints how FIELD is built:

* `energy_j_per_token` = the sum of `energy_j_per_token_by_component`, checked to 1e-9 relative and against the
  run's own `energy_check`.
* a work-paid component (memory, links, compute) = the sum over ops of the op's `E_<component>` divided by
  `tokens_per_step`, checked to 1e-9; the implied constant (pJ per bit) is printed per op.
* a time-paid component (`clock:*`, `static`, grid loss) = power x `step_time_s` / `tokens_per_step`. `static` is
  split into HBM standby and refresh, controller standby, array, vector and SRAM leakage (from the thermal solution);
  `clock:mxu` is compared with the registry's 8 x 0.3187 GHz x 10,895 pJ/cycle.
* `tokens_per_s` = `tokens_per_step` / `step_time_s`, with `step_time_s` = the sum of the ops' times (serial schedule).

Every constant in the chain is looked up in `vlsr/constants_registry.json`: its value in the run, where the
simulator reads it, the tool that produced it, the hand formula where one exists, and a status:

| status | meaning |
|---|---|
| recomputed-and-matches | an independent hand derivation lands within 15 % (the gap and its cause are recorded) |
| measured-only | a tool run (SPICE, routed layout, OpenRAM, FasterCap) with no hand check within 15 % |
| asserted | a document, a default, or an analytic model not independently checked |
| known-unrealistic | what the run used, but not what a realistic design would have (named in the entry) |

When a stored total cannot be reproduced from its parts, or a constant has no registry entry, `explain` raises
`ExplainError` and the CLI exits 2 with `CANNOT EXPLAIN`. `tests/test_explain.py` checks the final design's runs
(`qc_both_b1`, `qc_both_b16`) and prints the share of J/token resting on each status.
The registry ships as `vlsr/constants_registry.json`. The script that built it from the stored runs,
`nw_local_changes/explain/build_registry.py`, is not part of this repository.
