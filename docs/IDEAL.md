# Where the hardware is ideal, and what it costs

A chip file with a systolic array beside HBM is priced with ideal hardware unless it says otherwise. One word changes that:

```yaml
accuracy: corrected                               # every correction below
accuracy: {use: corrected, corner: library}       # the same, then one of your own
```

`vlsr run`, `roofline`, `rack` and `compare` print one line on stderr that names the corrections a chip file leaves out. Leaving them out stays the default, so that stored results reproduce.

**Together they halve the speed.** `nw45_vlsr_realistic`, Qwen3-0.6B, 4,096 tokens, 25 C, `sums_per_block: best`. Modelled; no such chip exists.

| | Decode, 16 users | Backward pass |
|---|---:|---:|
| Every correction | 936.6 tokens/s, 74.8 mJ a token | 1,048.6 tokens/s, 66.1 mJ |
| None | 1,893.3 (x 2.02), 53.0 (x 0.71) | 2,059.2 (x 1.96), 45.5 (x 0.69) |

## One at a time

Each row leaves one correction out. x 1.000 means that nothing waits for that part on this step, not that it is free on every step. Reproduce with `python repro/ideal_ablation.py` (`--phase train_bwd --batch 1` for the second pair).

| `accuracy.` | Ideal without it | Decode: speed, energy | Backward: speed, energy |
|---|---|---:|---:|
| `corner: slow` | Arrays, lanes and SRAM run at the typical transistor while the bus is sized for the slow one | **x 1.828**, 0.788 | **x 1.914**, 0.780 |
| `hbm_refresh_gap` | Arrays never wait while all HBM channels refresh | x 1.031, 0.988 | x 1.000, 1.000 |
| `sram_clock` | SRAM runs on a faster clock of its own, and nothing pays for the crossing | x 1.022, 0.991 | x 1.023, 0.990 |
| `array_glitches` | Multiply-adders switch once a clock | x 1.000, 0.976 | x 1.000, 0.919 |
| `weight_load` | The loader keeps its spacing at no cost in registers | x 1.000, 0.970 | x 1.000, 0.997 |
| `expert_weights` | All chosen experts are fetched first, into storage the die does not have | mixture-of-experts models only | the same |
| `bus_cross_section`, `bus_repeaters`, `package_wires` | The bus fits the die edge; neighbouring wires do not switch; package lanes are simple RC | within 0.1% | within 0.1% |
| `array_drain`, `fused_stages`, `hbm_controller_energy`, `sum_readback` | See `vlsr/accuracy.py` | x 1.000, 1.000 | x 1.000, 1.000 |
| `memory.hbm.timing: ramulator` | HBM4 streams at 90% of its pins | x 1.019, 0.992 | x 1.000, 0.999 |

These numbers belong to one small dense model. On `nw45_vlsr` with Qwen4-35B-A3B the loader, the bus and the experts matter far more: [engine_fixes.md](results/engine_fixes.md) has each.

**One of them is a design choice in disguise.** With `sum_readback`, an array that keeps a single partial sum for each output block waits for it: x 0.436 in decode here, 408 tokens/s and not 937. `compute.arrays.sums_per_block: best` builds enough of them, and their area is charged ([sum_readback.md](results/sum_readback.md)).

## Ideal, and no switch for it

| Where | What is ideal | Known size |
|---|---|---|
| Published chips | A preset takes none of the corrections above; its rates come from measurements or data sheets | each comparison with a measurement is in `docs/results/` |
| Vector lanes and SRAM banks | Unlike streams never meet in a bank | not measured |
| Solved links (`vlsr/ideas/links.py`) | Only the wire and its driver: no serializer, sampler or clocking | whole interfaces come out 84 to 92% too cheap ([ideas_circuits.md](results/ideas_circuits.md)) |
| A wafer or a mesh without `distance` | Any core reaches any memory at once | WSE-3: 207 times too fast ([ideas_machine.md](results/ideas_machine.md)) |
| On-chip networks | Different operations do not share a mesh at the same moment; no arbitration | not measured |
| Chiplets or cores that share a layer | Nobody waits for anybody. A nest takes the wait as `start` once somebody knows it; nothing derives it | 6,000 of 10,100 clocks of one layer on 32 chiplets. Three other layers came out 4 to 25 times too fast ([architecture.md](studies/architecture.md), question 1) |
| Messages on a network | Any number on their way at once, or one (`overlap: none`); no window, no credits between them | the two ends are 5 to 240 times apart on 32 chiplets; the silicon lies between (the same) |
| Multicast | One core sends to a whole row at the full lane | 14 to 25 of 32 bytes a clock on a Wormhole and 24 to 41 of 64 on a Blackhole, by the vendor's own tests; 28 to 31 and 59 to 62 from one core to one (question 2) |
| Routers | Energy only for the payload that passes: no idle clock, no multicast, little buffering | at least 25% low: 1.7 pJ if a flit passed at every clock, where a 16 nm chip's router takes 2.3 on a typical layer. Area 2.8 times too small (question 1) |
| Shared buffers | A buffer feeds all its network ports at their full rate | 16 processing elements on one chiplet gain 4.0 times and not 16 (question 1). The buffer's rate is not published |
| Tiled chips from a data sheet | Operands enter the multipliers as fast as the SRAM's banks can read, no clock is lost between tiles, an operation starts for free | 1.7 times (BF16) and 1.8 (BFP8); 1.32 and 1.11; 8 us. Together 1.2 to 2 times too fast on 131 products of 1,024 rows or more. Each can be stated as a part (question 2, [YOUR_MACHINE.md](YOUR_MACHINE.md)) |
| A result's way out | Without a nest it leaves while the operation still runs | up to 24% of a product of 2,048 cubed that starts in DRAM (question 2) |
| Bursts on a port | Transfers of two tensors are spread evenly over the turns | up to 35% fast against a model of events (question 2) |
| A GPU that is not full | Waiting parts draw little | H100: 0.46 of its rating on a prompt where 0.86 was measured, 0.18 and not 0.44 while generating for one user (question 3) |
| Transfers between nodes | Link rate and a start-up time; nothing of the library's chunks and channels | typically 13% too fast ([ideas_parallel.md](results/ideas_parallel.md)) |
| Training memory | Tensors only: no allocator, and a buffer ends at its last read | 12 to 13% low after edits; refused as shipped ([models.md](studies/models.md)) |
