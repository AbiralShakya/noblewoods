# Very Large Scale Roofline report: schema (version 1)

Code: `vlsr/roofline_schema.py` (TypedDicts `RooflineReport`, `BoundaryRow`, `ComputeFloor`, `BackgroundTerm`,
`Summary`; constant `LEVELS`). The report is a plain JSON-serialisable dict.

## Entry points
- Python: `vlsr.roofline.roofline_report(model, chip, *, phase="decode", batch=1, context=4096, **options) -> RooflineReport`
- CLI: `vlsr roofline MODEL CHIP [--phase decode|prefill] [--batch N] [--ctx N] [--json]`

Units are SI: bytes, bytes/s, J, J/bit, s, W, FLOP, FLOP/s. `None` = not applicable or not modelled (never 0 as a
stand-in); `provenance` says which.

## Top level
`schema_version, model, chip, phase, batch, context, chips, tokens_per_step, boundaries[], compute[], background,
summary, hooks, assumptions[]`

## `boundaries[]`, one row per boundary, innermost first
Levels in order: `register, local_sram, on_die_bus, die_edge, hbm, die_to_die, package_board, scale_up, scale_out, rack`.

| field | meaning |
|---|---|
| `name` | boundary name (e.g. `hbm`, `l2_noc`, `nvlink`) |
| `level` | one of the levels above |
| `present` | false when the chip has no such boundary (row kept so views align) |
| `bytes_per_step` | bytes crossing it in one step, both directions |
| `bandwidth_bytes_per_s`, `bandwidth_source` | peak bandwidth and where it comes from |
| `energy_per_bit_j`, `energy_per_bit_source` | J/bit and its source |
| `time_floor_s` | bytes / bandwidth |
| `energy_floor_j` | bytes x 8 x energy per bit |
| `actual_time_s`, `actual_energy_j` | what the engine charged this boundary for the step |
| `time_gap_s`, `energy_gap_j` | actual minus floor |
| `provenance` | `engine`, `datasheet`, `paper`, `spice`, `calibrated`, `assumption`, `not_modelled` |
| `note` | free text |

## `compute[]`, one row per compute unit
`unit, flops_per_step, peak_flops_per_s, peak_source, energy_per_op_j, energy_per_op_source, time_floor_s,
energy_floor_j, actual_time_s, actual_energy_j, time_gap_s, energy_gap_j, provenance, note`

## `background`
`static_power_w, static_power_source, step_time_s, energy_j (= static_power_w x step_time_s), provenance, note`

## `summary`
`step_time_s, step_energy_j, time_floor_s (max over all floors), binding_floor (row name), energy_floor_j (sum of all
energy floors + background), time_gap_s, energy_gap_j, energy_unattributed_j (actual step energy minus row energies and
background)`

## `hooks`
Open dict for levels not yet built; `{"rack": "pending branch rack-scale"}` until that branch merges. Consumers ignore
unknown keys.

## Additions (schema version 1, additive; Dec 20 2026)
- Every boundary, compute and background row carries `evidence`: `measured-validated` (fitted on our measurements),
  `characterized` (our SPICE / OpenROAD / OpenRAM runs), `published` (datasheet, standard, paper), `derived`
  (computed by the engine), `assumption` (stated assumption or not modelled), `extrapolated` (a fitted term used
  beyond its measured range). It is read from the row's provenance and source text, never typed per row.
- Level `chip_to_chip` (direct board links, no switch) sits between `package_board` and `scale_up`.
- `summary.binding_boundary`: one chip, the binding floor; N chips, the network level whose time exceeds the chip's
  share of the step, else the chip's binding floor.
- N chips (`chips` > 1): the report adds `rack` {gpus, topology, strategy, algorithm, compute_s, comm_s, step_s,
  tokens_per_s, scaling_efficiency, j_per_token, j_per_token_full_switch_power, rack_power_w, tokens_per_s_per_mw},
  one boundary row per network level (bytes per chip, bandwidth, pJ/bit, time and energy vlsr.rack charges,
  `media`: each hop copper or optics with its pJ/bit and the COM-reach basis), and per-chip rows scaled by the chip's
  share of the step. `hooks` is now empty.
- CLI: `vlsr roofline MODEL CHIP [--phase] [--batch] [--ctx|--context] [--chips N] [--topology
  nv4_a100|dgx_h100_nvswitch|nvl72] [--strategy tp|ep|pp|dp] [--algorithm ring|tree|in_switch] [--json]`.
  Python: `roofline_report(..., chips=, topology=, strategy=, algorithm=)`; `rack_report(one_chip_report, model, chips=...)`.

## Two binding measures (Dec 20 2026)
The summary names two boundaries and the text table prints both every time. `floor_limited_by` (alias
`binding_floor`) is the row with the largest whole-step floor, bytes / bandwidth or FLOPs / peak: the roofline sense.
`time_bound_by` is the row whose operations bound the most step time (each operation's slowest term, the engine's
`bound_by`, summed; `time_bound_s`, `time_bound_margin`, and every row's `time_bound_by_row_s`). They can differ
because operations overlap their terms: a boundary can carry the most bytes over the step yet never be the slowest
term inside any one operation, while another is the slowest in the operations that take the time. `binding_boundary`
is kept as an alias: for one chip it is `floor_limited_by`; for N chips it is the network level when that level's time
exceeds the chip's share of the step, else the chip's floor-limiting row.
