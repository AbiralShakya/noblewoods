# Roofline report schema (version 1)

The structure returned by `vlsr roofline --json` and `vlsr.roofline.roofline_report`. The types are in
`vlsr/roofline_schema.py` (`RooflineReport`, `BoundaryRow`, `ComputeFloor`, `BackgroundTerm`, `Summary`, and the
constant `LEVELS`). The report is a plain JSON-serialisable dict.

Units are SI: bytes, bytes/s, J, J/bit, s, W, FLOP, FLOP/s. `null` (`None`) means not applicable or not modelled, never
zero; `provenance` says which. Consumers should ignore unknown keys.

## Entry points

```bash
vlsr roofline MODEL CHIP [--phase decode|prefill|train|train_fwd|train_bwd] [--batch N] [--ctx N] [--json]
    [--chips N] [--topology nv4_a100|dgx_h100_nvswitch|nvl72] [--strategy tp|ep|pp|dp] [--algorithm ring|tree|in_switch]
```

```python
from vlsr.roofline import roofline_report
roofline_report(model, chip, phase="decode", batch=1, context=4096)           # one chip
roofline_report(model, chip, batch=1, context=4096, chips=8, topology="dgx_h100_nvswitch",
                strategy="tp", algorithm="ring")                              # N chips
```

`rack_report(one_chip_report, model, chips=...)` adds the network rows to an existing one-chip report.

## Phases

| `phase` | the step |
|---|---|
| `decode` | one token per sequence |
| `prefill` | the whole prompt |
| `train` | one optimizer step: forward, backward and the AdamW update |
| `train_fwd`, `train_bwd` | the forward or the backward pass alone |

Training runs in one microbatch, with every activation kept for the backward pass (no recomputation). Its tokens are the
sequences' tokens, batch × context.

## Top level

`schema_version, model, chip, phase, batch, context, chips, tokens_per_step, boundaries[], compute[], background,
summary, hooks, assumptions[]`, plus `rack` when `chips` > 1.

`hooks` is an open dict. `hooks.mapper` says who planned the step: `default_for_arrays`, `seconds_planned_by` (seconds of the step for each mapper) and, where
AccelForge is not installed, a `warning`. A chip at a scaled process node adds `hooks.process`, the basis of
each scaled value, and a training phase adds `hooks.training`: the optimizer, the time and dynamic energy of each pass,
and the gradient bytes.

## The folders: `--data DIR` and `vlsr bundle`

`vlsr roofline --data DIR` writes this report as `report.json` beside the step's tables (`vlsr/export.py`). `operations.csv` has one row an operation: `time_s`, `energy_j`, `flops`,
`bound_by`; `planned_by`, `why_not_default` and `tile`; `bytes_<boundary>` at every memory and link; `t_<boundary>_s`, the time each would need alone.

`vlsr bundle` keeps the same files and adds `bundle.json` (`schema: vlsr.bundle/1`): the experiment, SHA-256 of the chip file, the model configuration and the engine's source, the mappers,
the quantities each with a `kind` (floor, estimate, simulation, layout, measurement), energy busy and at the same traffic, area, timing, and what is not modelled. `sources.csv` lists the physical
inputs. See [BUNDLES.md](BUNDLES.md).

## `boundaries[]`: one row per boundary, innermost first

Levels in order: `register, local_sram, on_die_bus, die_edge, hbm, die_to_die, package_board, chip_to_chip, scale_up,
scale_out, rack`. `chip_to_chip` is a direct board link with no switch.

| field | meaning |
|---|---|
| `name` | boundary name (e.g. `hbm`, `l2_noc`, `nvlink`) |
| `level` | one of the levels above |
| `present` | false when the chip has no such boundary (the row is kept so views align) |
| `bytes_per_step` | bytes crossing it in one step, both directions |
| `bandwidth_bytes_per_s`, `bandwidth_source` | peak bandwidth and where it comes from |
| `energy_per_bit_j`, `energy_per_bit_source` | J/bit and its source |
| `time_floor_s` | bytes / bandwidth |
| `energy_floor_j` | bytes × 8 × energy per bit |
| `actual_time_s`, `actual_energy_j` | what the engine charged this boundary for the step |
| `time_gap_s`, `energy_gap_j` | actual minus floor |
| `provenance` | `engine`, `datasheet`, `paper`, `spice`, `calibrated`, `assumption`, `not_modelled` |
| `evidence` | strength of the row's constants, below |
| `note` | free text |

`actual_time_s` is busy time: the sum over operations of the time that boundary alone would take. Operations overlap
their terms, so busy times do not add up to the step.

## `compute[]`: one row per compute unit

`unit, flops_per_step, peak_flops_per_s, peak_source, energy_per_op_j, energy_per_op_source, time_floor_s,
energy_floor_j, actual_time_s, actual_energy_j, time_gap_s, energy_gap_j, provenance, evidence, note`

## `background`

`static_power_w, static_power_source, step_time_s, energy_j (= static_power_w × step_time_s), by_component_w, waiting_w (while it waits, arrays switched off; null if it cannot), provenance,
evidence, note`

## `evidence` values

Read from each row's provenance and source text, never typed per row.

| value | meaning |
|---|---|
| `measured-validated` | fitted on our measurements |
| `characterized` | our SPICE, OpenROAD or OpenRAM runs |
| `published` | datasheet, standard or paper |
| `derived` | computed by the engine from other inputs |
| `assumption` | stated assumption, or not modelled |
| `extrapolated` | a fitted term used beyond its measured range |

## `summary`

| field | meaning |
|---|---|
| `step_time_s`, `step_energy_j` | the engine's step; energy is `null` when the chip has no energy model |
| `tokens_per_s`, `j_per_token`, `power_w` | N chips: the rack's, with switch power pro rata to the ports used |
| `time_floor_s` | the largest of all boundary and compute floors |
| `energy_floor_j` | the sum of all energy floors plus background |
| `time_gap_s`, `energy_gap_j` | step minus floor |
| `energy_unattributed_j` | step energy minus row energies and background |
| `floor_limited_by` | the row that sets `time_floor_s` (alias `binding_floor`) |
| `time_bound_by` | the row whose operations bound the most step time |
| `time_bound_s`, `time_bound_margin`, `time_bound_by_row_s` | that time, its lead over the next row, and the time bound by each row |
| `binding_boundary` | compatibility alias: `floor_limited_by` for one chip; for N chips, the network level when its time exceeds the chip's share of the step, else the chip's floor-limiting row |

**Two binding measures.** `floor_limited_by` is the roofline sense: the largest whole-step bytes / bandwidth or
FLOPs / peak. `time_bound_by` sums each operation's slowest term. They can differ because operations overlap their
terms: one boundary can carry the most bytes over the step yet never be the slowest term inside any operation.

## N chips

With `chips` > 1 the report adds `rack`:

`gpus, topology, strategy, algorithm, compute_s, comm_s, step_s, tokens_per_s, scaling_efficiency, j_per_token,
j_per_token_full_switch_power, rack_power_w, rack_power_w_full_switch_power, tokens_per_s_per_mw,
tokens_per_s_per_mw_full_switch_power, switch_power_accounting, source`

It also adds one boundary row per network level (bytes per chip, bandwidth, pJ/bit, and the time and energy that
`vlsr.rack` charges), with `media` naming each hop as copper or optics, its pJ/bit and its reach basis. Per-chip rows are
scaled by the chip's share of the step.
