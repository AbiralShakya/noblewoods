# nw45_vlsr_realistic_128, qwen3_8b, 1 user

decode, 4,096 tokens of context. Everything is computed; no such chip exists.

| Quantity | Value | Unit | What it is | How |
|---|---:|---|---|---|
| tokens_per_s | 54.46 | tokens/s | estimate | tokens of a step over its time |
| step_time_s | 0.01836 | s | estimate | sum over operations of the slowest boundary each waits for (operations.csv) |
| time_floor_s | 0.007295 | s | floor | bytes over bandwidth or operations over peak, at logic_controller_to_bank |
| j_per_token | 1.204 | J | estimate | the chip never idle: step energy over its tokens |
| j_per_token_same_traffic | 1.204 | J | estimate | one batch every `same_traffic_period_s`; the chip waits with leakage and memory standby on |
| energy_floor_j | 1.132 | J | floor | bytes and operations at their energies, and standing power for the step as timed |
| power_w | 65.58 | W | estimate | step energy over step time |
| idle_w | 28.47 | W | estimate | leakage, memory standby and refresh, clocks stopped |
| used_mm2.logic | 823.6 | mm2 | estimate | a sum of routed blocks and SRAM macros; the chip as a whole was not placed or routed |
| clock_ns | 6.025 | ns | estimate | periods of routed blocks at the typical corner times one factor for the slow one; weight loader, accumulators and controllers were not timed on their own, so they are not in the list; the chip as a whole was not timed |

Same traffic: a batch every 18.36 ms, the slower of this chip and nw45_vlsr_realistic. nw45_vlsr_realistic then takes 1138.2 mJ a token.

## Who planned the step

| Mapper | Work | Operations | Share of the time | Why not the default mapper | Such as |
|---|---|---:|---:|---|---|
| accelforge | arrays | 253 | 99.2% |  | q_proj, k_proj, v_proj |
| analytic | vector | 400 | 0.8% | AccelForge has no standalone plan for vector | input_norm.square_sum, input_norm.merge_square_sums, input_norm |
| analytic | vector | 1 | 0.0% |  | embed |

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
- 1 transient tensor(s) materialized at their home level because a value is read outside its fused group or the pattern is not fused: buf.mlp_act
- No energy per bit stated for: memory_controller:hbm (no energy floor for them).
- The chip has not been built. No whole array has been laid out, of either height: an array is a routed 8 x 8 block many times over, with the wires between blocks by formula. Nor have the chip-level bus, the weight loader or the skew registers.
- Heat: every die is held at 25 C.
- One step of a full batch over and over: no arrivals, no waiting requests, no batch that changes size.

## Again

```bash
vlsr bundle nw45_vlsr_realistic_128.qwen3_8b.b1
vlsr bundle --check nw45_vlsr_realistic_128.qwen3_8b.b1
```

Engine behaviour 11, source 63dd9b7b5e9d. Chip file cf2692957914, model f7c4eadfbbf5.
