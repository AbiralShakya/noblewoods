# What the SRAM on the die should hold first (Dec 27, 2026)

**On our baseline chip another order makes a hybrid model up to 13% faster. It is an option of the chip file, off by default, and slower to run.** All speeds are simulations with AccelForge, 4,096 tokens of context, weights in INT8.

The planner fills the nearest memory with recurrent state, then keys and values, then working buffers. Partial sums are not in its list: they get what is left. On a chip whose shared SRAM the state fills, 1.6 KiB is left at 16 users. The sums then go through the local SRAM, at half as many ports.

| Tokens/s | Default | `placement_order: faster` | State and caches pinned to HBM |
|---|---:|---:|---:|
| `nw45_vlsr_realistic`, Qwen4-35B-A3B, 16 users | 305.6 | **337.6** | 337.6 |
| the same, 64 users | 374.9 | **424.3** | 424.3 |
| `nw45_vlsr_realistic`, Qwen3-8B, 16 users | 261.0 | 261.0 | 261.0 |
| `nw45_vlsr3`, Qwen4-35B-A3B, 16 users | 508.1 | 508.6 | |

So the lead of the best split of [fixed_area.md](fixed_area.md) over the baseline falls from 1.61 to 1.46, and between complete chips from 1.63 to 1.48. The analytic mapper always keeps sums in the local SRAM and does not move there.

## The switch

```yaml
memory:
  placement_order: faster        # state_first is the default
```

It prices today's order. If state fills an SRAM, it prices the step again without state there, and a third time with state in the room that is left. It keeps the fastest, so a step is never slower than by default, and the report gives the reason. **It is slower to run:** up to three evaluations a step. Here 16 s against 8 for the baseline and 17 against 7 for `nw45_vlsr3`.

It is off because every published number was priced without it, and because it was not run over all models and chips: `repro/placement/placement_grid.py` does that, and its grid is not finished.

**Without it,** pin state and caches yourself. That is one evaluation, and it gives the same 337.6 here. Name only what the model has: a rule for a class it lacks is refused, so Qwen3-8B takes the second rule alone.

```yaml
memory:
  placement: [{class: recurrent_state, level: hbm}, {class: kv_cache, level: hbm}]
```

## Where the sums may be

The gain needs sums in the shared SRAM. The engine counts its ports, but no RTL or layout of ours has that path, so what it costs is not checked. `compute.arrays.sums_in` states it:

| `sums_in`, on `nw45_vlsr_realistic`, 16 users | Qwen4-35B-A3B | Qwen3-8B |
|---|---:|---:|
| left out: AccelForge takes the faster SRAM and the path is free, as in every published number | 305.6 | 261.0 |
| `beside`: only the SRAM beside the arrays, as in our RTL | 305.6 | **224.0** |

With `{memory: shared, clocks: 4, pj_per_bit: 0.2, bytes_per_clock: 512}` the path has a wait, an energy and a rate.

## The prediction

[Written before](../predictions/placement.md): headlines would move by under 1%. That was wrong: the baseline moves by 10%. Its two cases, Qwen3.5-2B at 64 users and a prompt with 15 MiB of shared SRAM, are in the grid that is not finished.
