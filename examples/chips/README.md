# Chip catalog

Every chip spec in this folder, one line each. Run any of them with `vlsr run`, `vlsr roofline` or
`vlsr rack` (docs/QUICKSTART.md); `vlsr doctor` checks that all of them compile.

Specs without a `thermal:` line run full physics and need HotSpot. Without it, use `nw45_vlsr_realistic.yaml`, `nw45_final_fast.yaml`, `nw7.yaml`,
`nw7_balanced.yaml`, `nw7_filled.yaml` or a GPU spec, or add `thermal: {mode: fixed, junction_c: 25}` to a copy.

**Characterized** means the blocks come from our own routed and signed-off 45 nm runs (OpenROAD on
NanGate45/FreePDK45, OpenRAM SRAM, SPICE links) and published HBM4 interface numbers. **Predictive, ASAP7-anchored** (7 nm) means the 45 nm design
moved to 7 nm with our own routed ASAP7 blocks (Gemmini meshes, FPnew lane, SRAM macro area and bit-cell leakage) and
ASAP7 circuit port (bus, low-swing link, bond) used directly where they exist and the scaling rules elsewhere; each
run lists every value's basis (ASAP7-characterized, scaled, published) under `process`. **Predictive, rule-scaled**
(5 and 3 nm) means the node-table scaling rules alone (checked against ASAP7 at 7 nm), no foundry data behind them. **Published + fitted** means a vendor preset with every number sourced and a
few terms fitted on measurements (the file header names them).

| spec | what it is | basis |
|---|---|---|
| `nw45_final.yaml` | Our 45 nm design: 8 Gemmini arrays (16-row broadcast weight load, pipelined folds), 128 FPnew lanes with the measured exp unit, 64 pipelined dividers and 128 port converters (routed circuits, sized on Qwen4 operands), 2 HBM4 stacks on a 2.5D interposer, weight prefetch. Full physics (HotSpot). | characterized |
| `nw45_final_general.yaml` | `nw45_final` with general hardware only: no pipelined dividers or port converters (divide and casts run on the FPnew lanes), greedy sampling. The base of the `nw45_*`, `nw7*`, `nw5_*` and `nw3_*` variants below. | characterized |
| `nw45_final_fast.yaml` | `nw45_final_general` in fast mode: every die held at 25 C, no HotSpot solve (seconds instead of ~10-15 min). | characterized |
| `nw45_final_gumbel.yaml` | `nw45_final_general` with the one-pass Gumbel-max token sampler instead of the greedy reference. | characterized |
| `nw45_sfu.yaml` | `nw45_final_general` plus the signed-off special-function unit (fp32 reciprocal / rsqrt per FPnew bank). | characterized |
| `nw45_sfu_gumbel.yaml` | `nw45_sfu` with the Gumbel-max sampler (natural logs on the SFU). | characterized |
| `nw45_sfu_noexp_gumbel.yaml` | `nw45_sfu_gumbel` without the separate exp unit (exp as exp2 on the SFU). | characterized |
| `nw45_balanced.yaml` | The balanced reference chip: `nw45_final_general` with 4 FPnew banks per array and the four-function SFU with exp on it (no separate exp unit), greedy sampling; everything else at nw45 defaults. | characterized |
| `nw45_vlsr.yaml` | The VLSR reference chip: `nw45_balanced` with 8 FPnew banks per array, the controller bus at 2x the core clock, faster HBM column timing, a 32-row weight load, and clock and power gating. Full physics (HotSpot). Results: docs/VLSR_MAP.md. | characterized |
| `nw45_vlsr_realistic.yaml` | `nw45_vlsr` with every known correction on (`accuracy: corrected`, docs/IDEAL.md), fast mode (25 C). The chip the documentation quotes. | characterized |
| `nw45_vlsr_realistic_128.yaml` | The same with four 128x64 arrays in place of eight 64x64. | characterized |
| `nw45_vlsr2.yaml` | Five 128x64 arrays on the same 840 mm2, 60 vector banks, 2 MiB of shared SRAM; the same corrections. | characterized |
| `nw45_vlsr3.yaml` | A proposal, faster than the two above on Qwen4-35B-A3B at 16 users, simulated; an 8-column INT8 slice of its array is laid out. Eight 64x64 arrays with twice the local-SRAM ports, 16-row loader, 160 vector banks, 2 MiB of shared SRAM, activation skew and a 512 KiB refresh buffer. Its bigger buffer, and a layout in BF16 and at full width, are open: docs/results/the_chip.md. | characterized |
| `nw7.yaml` | `nw45_sfu`'s architecture (8 arrays, exp unit + SFU) at 7 nm, same package, fast mode (25 C). `clock: {basis: asap7_signoff}` runs each block at its routed ASAP7 sign-off period (shared 0.363 GHz) instead of the 45 nm clock. Results: docs/VLSR_MAP.md. | predictive, ASAP7-anchored |
| `nw7_balanced.yaml` | `nw45_balanced` at 7 nm (4 FPnew banks per array, four-function SFU with exp, greedy), fast mode, clock basis as `nw7`. | predictive, ASAP7-anchored |
| `nw7_vlsr.yaml` | `nw45_vlsr` at 7 nm, clock basis as `nw7`. Full physics (HotSpot). | predictive, ASAP7-anchored |
| `nw7_filled.yaml` | `nw7` with the die filled: 24 arrays, 384 lanes, SRAM per array kept (32 arrays need 208.6 mm2 against the 201.6 mm2 die with the ASAP7 area ratios). | predictive, ASAP7-anchored |
| `nw5_vlsr_realistic.yaml` | `nw45_vlsr_realistic` at 5 nm on ASAP5: the same architecture and corrections, logic area from our synthesis, clock 0.67 of ASAP7's period (assumed), 7 nm wires at the die's edge. The app's 5 nm chip. | an estimate on a predictive kit |
| `nw5_final.yaml` | 8 arrays at 5 nm, 45 nm clock. | predictive, rule-scaled |
| `nw5_filled.yaml` | 5 nm, die filled: 56 arrays. | predictive, rule-scaled |
| `nw3_final.yaml` | 8 arrays at 3 nm, 45 nm clock. | predictive, rule-scaled |
| `nw3_filled.yaml` | 3 nm, die filled: 72 arrays. | predictive, rule-scaled |
| `a100_class.yaml` | NVIDIA A100 SXM4 80 GB preset, eager single calls (launch cost and GEMM efficiency fitted on LLMCompass A100 measurements). | published + fitted |
| `a100_vllm_graph.yaml` | One A100 serving with vLLM and CUDA graphs (measured per-kernel ramp; the held-out A100 check's configuration). | published + fitted |
| `b300_class.yaml` | A B300-class GPU: the B200 preset with B300 corrections and the per-kernel lessons measured on one B300. | published + fitted |

## Change the arrays, the ports or the SRAM

Copy a file of this folder, change it, and give its path where a chip is asked for:

```bash
cp examples/chips/nw45_vlsr_realistic.yaml my_chip.yaml       # then edit; `chip:` is the name the reports print
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic my_chip.yaml --batch 16
```

| What | Field | Takes | Area on this 840 mm2 die, analytical estimate |
|---|---|---|---|
| Weight rows loaded a clock | `compute.arrays.weight_load.rows_per_cycle` | a power of two up to 32 | 8 to 16 rows: 28 mm2 |
| Ports of the local SRAM, which holds the partial sums | `overrides:` `hardware.tiers.local.regions` x `hardware.tiers.local.active_banks_per_region`, 8 bytes each. 8 x 32 here, 2,048 bytes a clock | at most one a macro of 4 KiB, 512 in 2 MiB | nothing. [In layout](../../docs/results/fixed_area.md) the array needs a wider block and 9.7% more cells, the faster loader's included |
| Size of the local or the shared SRAM | `overrides:` `hardware.tiers.local.size`, `hardware.tiers.sram.size` | such as `2MiB` | 12 mm2 a MiB |
| Vector lanes | `compute.vector.banks_per_array` | whole numbers; 8 here | 8.5 mm2 for one more in every array |
| Arrays | `compute.arrays.count`; `compute.arrays.shape`, such as `[128, 64]` | | 61 mm2 for one of 64 x 64 |

Twice the ports and twice the loader, for example. Alone they are 8.9 mm2 over the die, so half of the shared SRAM goes:

```yaml
    weight_load: {rows_per_cycle: 16, mode: broadcast}        # was 8
overrides: {hardware.tiers.local.regions: 8, hardware.tiers.local.active_banks_per_region: 64, hardware.tiers.sram.size: 8MiB}
```

Simulated: 410.0 tokens/s where `nw45_vlsr_realistic` gives 305.6, Qwen4-35B-A3B, 16 users, 4,096 tokens. No such chip exists, and `vlsr compare` says in how many of 100 assumed scenarios the order holds.
A field that does not exist is refused with the ones that do. Every field: `python -c "import vlsr.chipspec; help(vlsr.chipspec)"`.

Also in the repository (not in this folder):
* `examples/design/packaging/*.yaml`: the packaging designs a chip spec's `package.kind` selects (2.5D interposer,
  hybrid-bonded SRAM, microbump-stacked HBM, four chiplets, four whole chips).
* `examples/systems/*.yaml`: multi-GPU systems (for example `nvidia_a100_sxm4_80gb_hgx4.yaml`, four A100s).

## What the SRAM on the die is filled with first

By default a chip's SRAM takes recurrent state and caches first, then working buffers; partial sums get what is left. Two fields under `memory:` change that, and neither is on in a file here:

* `placement: [{class: recurrent_state, level: hbm}, {class: kv_cache, level: hbm}]` keeps state and caches in the HBM. A run takes as long as before. Name only a class the model has; another is refused.
* `placement_order: faster` prices a step both ways and keeps the faster. A run takes up to three times as long.

On `nw45_vlsr_realistic` with Qwen4-35B-A3B at 16 users both give 337.6 tokens/s where the default gives 305.6 (simulation). `compute: {arrays: {sums_in: beside}}` keeps partial sums in the SRAM beside their arrays, as in our RTL.
[What each moves, and what is not checked](../../docs/results/placement.md).

Model configs used in the examples: `qwen4_35b_a3b_config.json` and `qwen3_8b_config.json` here, more in
`tests/fixtures/hf_configs/`.

Some spec headers and `source` fields cite study records by path (`docs/predictions/...`, `docs/results/...`,
`validation/a100_prod/...`). They name where a number was worked out; most of those records are not in this repository.
