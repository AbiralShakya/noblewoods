# nw45_vlsr_realistic_128, qwen4_35b_a3b, 16 users

decode, 4,096 tokens of context. Everything is computed; no such chip exists.

| Quantity | Value | Unit | What it is | How |
|---|---:|---|---|---|
| tokens_per_s | 351.2 | tokens/s | estimate | tokens of a step over its time |
| step_time_s | 0.04556 | s | estimate | sum over operations of the slowest boundary each waits for (operations.csv) |
| time_floor_s | 0.01618 | s | floor | bytes over bandwidth or operations over peak, at logic_controller_to_bank |
| j_per_token | 0.1735 | J | estimate | the chip never idle: step energy over its tokens |
| j_per_token_same_traffic | 0.1868 | J | estimate | one batch every `same_traffic_period_s`; the chip waits with leakage and memory standby on |
| energy_floor_j | 2.628 | J | floor | bytes and operations at their energies, and standing power for the step as timed |
| power_w | 60.92 | W | estimate | step energy over step time |
| idle_w | 31.35 | W | estimate | leakage, memory standby and refresh, clocks stopped |
| used_mm2.logic | 823.6 | mm2 | estimate | a sum of routed blocks and SRAM macros; the chip as a whole was not placed or routed |
| clock_ns | 6.025 | ns | estimate | periods of routed blocks at the typical corner times one factor for the slow one; weight loader, accumulators and controllers were not timed on their own, so they are not in the list; the chip as a whole was not timed |

Same traffic: a batch every 52.35 ms, the slower of this chip and nw45_vlsr_realistic. nw45_vlsr_realistic then takes 186.8 mJ a token.

## Who planned the step

| Mapper | Work | Operations | Share of the time | Why not the default mapper | Such as |
|---|---|---:|---:|---|---|
| analytic | arrays | 160 | 44.3% | requires a dense GEMM with two input reads and one distinct result write | experts.gate_up, experts.gate_up.rest, experts.down |
| analytic | vector | 666 | 23.0% | AccelForge has no standalone plan for vector | attn_hc.hc_norm, attn_hc.mix_act, attn_hc.mix |
| accelforge | arrays | 505 | 18.6% |  | attn_hc.mix_down, attn_hc.mix_up, attn_hc.inject_w |
| analytic | arrays | 100 | 14.1% | the fused members lack a supported typed projection or attention dependency | router.gemm_epilogue, shared_gate.gemm_epilogue, attention |
| analytic | vector | 42 | 0.0% |  | embed, moe_permute, ple.gather |

## Area and timing

- logic: 823.6 of 840 mm2, fits. arrays 492.7, vector lanes 68.4, SRAM 220.5, HBM controllers 41.3, bus repeaters and registers 0.4, other 0.2. A sum of routed blocks and SRAM macros; the chip as a whole was not placed or routed.
- Clock 6.025 ns, set by mac:bf16: mac:bf16 6.025, lane 4.923, mac:int8 4.328, bus 2.920. Periods of routed blocks at the typical corner times one factor for the slow one; weight loader, accumulators and controllers were not timed on their own, so they are not in the list; the chip as a whole was not timed.

## Physical inputs

What they rest on: 48 assumed, 48 chosen, 40 estimate, 72 layout, 3 published, 4 simulation. Each with its source in `sources.csv`.

## Not modelled

- kernel launch overhead, which the chip file leaves out
- minimum kernel time, which the chip file leaves out
- fixed kernel time of the software stack, which the chip file leaves out
- software stack: one kernel and the compulsory bytes per IR op (no stack profile)
- operands: operand registers inside the compute units: their energy is inside the per-MAC and per-operation energies (compute rows); no separate byte count
- 11 transient tensor(s) materialized at their home level because a value is read outside its fused group or the pattern is not fused: L1.ple_indices, buf.hc_gate, buf.hc_inject_w, buf.hc_lowrank, buf.hc_normed, buf.index_scores, buf.moe.shared_act, buf.moe_act, buf.moe_up, buf.ple_key, buf.ple_value
- Fused timing without a tile schedule assumes all operands arrive before compute and output beats are released at compute completion.
- No energy per bit stated for: memory_controller:hbm (no energy floor for them).
- The chip has not been built. No whole array has been laid out, of either height: an array is a routed 8 x 8 block many times over, with the wires between blocks by formula. Nor have the chip-level bus, the weight loader or the skew registers.
- Heat: every die is held at 25 C.
- Every token picks its experts at random and alone; real routing is uneven and follows the text.
- One step of a full batch over and over: no arrivals, no waiting requests, no batch that changes size.

## Again

```bash
vlsr bundle nw45_vlsr_realistic_128.qwen4_35b_a3b.b16
vlsr bundle --check nw45_vlsr_realistic_128.qwen4_35b_a3b.b16
```

Engine behaviour 11, source aaca1db7a1d9. Chip file cf2692957914, model 14f1a7430d1a.
