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
| Every correction | 936.6 tokens/s, 76.8 mJ a token | 1,048.6 tokens/s, 66.4 mJ |
| None | 1,893.3 (x 2.02), 55.0 (x 0.72) | 2,059.2 (x 1.96), 45.9 (x 0.69) |

## One at a time

Each row leaves one correction out (run before the SRAM's leakage at 25 C was lowered by 0.60 W, which moves no ratio by more than 0.002). x 1.000 means that nothing waits for that part on this step, not that it is free on every step. Reproduce with `python repro/ideal_ablation.py` (`--phase train_bwd --batch 1` for the second pair).

| `accuracy.` | Ideal without it | Decode: speed, energy | Backward: speed, energy |
|---|---|---:|---:|
| `corner: slow` | Arrays, lanes and SRAM run at the typical transistor while the bus is sized for the slow one | **x 1.828**, 0.795 | **x 1.914**, 0.783 |
| `hbm_refresh_gap` | Arrays never wait while all HBM channels refresh | x 1.031, 0.988 | x 1.000, 1.000 |
| `sram_clock` | SRAM runs on a faster clock of its own, and nothing pays for the crossing | x 1.018, 0.993 | x 1.015, 0.994 |
| `array_glitches` | Multiply-adders switch once a clock | x 1.000, 0.977 | x 1.000, 0.920 |
| `weight_load` | The loader keeps its spacing at no cost in registers | x 1.000, 0.971 | x 1.000, 0.997 |
| `sram_bitline: drawn` (45 nm) | An SRAM bit line has no metal and no cell drains on it: 7.7 pJ for a 64-bit read, not 16.9, and 2.0 ns a cycle, not 2.5 | x 1.000, 0.996 | x 1.000, 0.996 |
| `expert_weights` | All chosen experts are fetched first, into storage the die does not have | mixture-of-experts models only | the same |
| `bus_cross_section`, `bus_repeaters`, `package_wires` | The bus fits the die edge; neighbouring wires do not switch; package lanes are simple RC | within 0.1% | within 0.1% |
| `array_drain`, `fused_stages`, `hbm_controller_energy`, `sum_readback` | See `vlsr/accuracy.py` | x 1.000, 1.000 | x 1.000, 1.000 |
| `memory.hbm.timing: ramulator` | HBM4 streams at 90% of its pins | x 1.019, 0.992 | x 1.000, 0.999 |

Random HBM data are the default and need no word. All-zero data (`hbm_data: zeros`) would be x 1.000, 0.970 and x 1.000, 0.990.

These numbers belong to one small dense model. On `nw45_vlsr` with Qwen4-35B-A3B the loader, the bus and the experts matter far more: [engine_fixes.md](results/engine_fixes.md) has each.

**One of them is a design choice in disguise.** With `sum_readback`, an array that keeps a single partial sum for each output block waits for it: x 0.436 in decode here, 408 tokens/s and not 937. `compute.arrays.sums_per_block: best` builds enough of them, and their area is charged ([sum_readback.md](results/sum_readback.md)).

## Ideal, and no switch for it

| Where | What is ideal | Known size |
|---|---|---|
| Published chips | A preset takes none of the corrections above; its rates come from measurements or data sheets | each comparison with a measurement is in `docs/results/` |
| Vector lanes and SRAM banks | Unlike streams never meet in a bank | not measured |
| Solved links (`vlsr/ideas/links.py`) | Only the wire and its driver: no serializer, sampler or clocking | whole interfaces come out 84 to 92% too cheap ([ideas_circuits.md](results/ideas_circuits.md)); fifteen measured ones are there by name (`INTERFACES`) |
| SRAM words under 64 bits | Charged by the bit, though a whole 64-bit bank opens | a 16-bit word costs a quarter of its access |
| HBM4 | Priced as HBM3E | twice too much, if a vendor's plan comes true; no measurement ([circuits.md](studies/circuits.md)) |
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

## How far the energies are from silicon

Not an ideal to switch off but an error to know. The studies behind it: [circuits.md](studies/circuits.md).

**SRAM.** Ours over 18 published chips, each moved to 45 nm and 1.0 V. In brackets the spread, one standard deviation, as a factor.

| | Up to 8 KiB | 16 and 32 KiB | 64 KiB | 250 to 90 nm | 65 to 40 nm | 28 to 16 nm |
|---|---:|---:|---:|---:|---:|---:|
| Chips | 6 | 8 | 4 | 7 | 7 | 4 |
| As a chip file has it | 1.05 (x 1.9) | 1.02 (x 1.8) | **0.40** (x 2.9) | 1.07 (x 1.9) | 0.81 (x 3.0) | **0.58** (x 1.4) |
| `sram_bitline: drawn`, in `corrected` | 2.14 (x 1.9) | 1.97 (x 1.8) | 0.74 (x 2.9) | 2.13 (x 1.9) | 1.53 (x 3.0) | 1.13 (x 1.4) |
| `sram_bitline: sensed` | 0.93 (x 1.9) | 0.91 (x 1.8) | 0.37 (x 2.9) | 0.95 (x 1.9) | 0.73 (x 2.9) | 0.52 (x 1.4) |

- **Large macros are where we are low, and a shared SRAM is large.** The evidence is thin: one of the four chips of 64 KiB is at 0.09, and the other three give 0.68. One larger buffer, Eyeriss's 108 KB with its leakage and clocks, puts us at 0.5 to 0.8. An often quoted estimate for 1 MB at 45 nm is 100 pJ for 64 bits, and ours is 20.5.
- What it is worth: SRAM accesses are 1.6% of a Qwen3-8B token on `nw45_vlsr_realistic`. If all of them cost 1/0.40 the token costs 2.4% more. On a chip that computes out of SRAM it is the whole factor.
- At 7 nm ours is 2 to 8 times low; `node_sram_energy: published` is in `corrected` there.
- **Leakage goes the other way.** 11,034 pW a bit, against 5 to 840 for seven macros built for low leakage and at least 45,000 for a server cache, hot. 1.35 W for 18 MiB on a die at 25 C, 1.9% of 72 W. `sram_leakage: high_threshold` is our own cell with slower transistors, 3,018; `low_power_40nm` a measured macro, 328.

**HBM.** Random data are the default since 23 December 2026. Our parts leave 2.2 pJ a bit of an H200's memory power unexplained, whatever the data and the direction. pJ a bit above idle, 4.5 TB/s, one row opened for each 1 KiB page:

| | Transfer | Random data | Rows | Our parts | H200 | Not explained |
|---|---:|---:|---:|---:|---:|---:|
| Read, random | 2.62 | 0.78 | 0.21 | 3.61 | 5.81 | **2.20 (38%)** |
| Read, zeros | 2.62 | | 0.21 | 2.83 | 5.03 | 2.20 (44%) |
| Copy, random | 2.16 | 0.68 | 0.21 | 3.05 | 5.28 | 2.23 (42%) |
| Written, zeros | 1.70 | | 0.21 | 1.91 | 4.17 | **2.26 (54%)** |

- The first two rows leave the same by construction, since their difference is where the random data's 0.78 comes from. The other two are tests.
- So the energy of HBM on H100, B200, B300, MI300X and our own chips may be up to 2.2 pJ a bit low. Candidates, none of them measured: rows closed early (up to 2.0 at the three bursts a row that tFAW allows), a host PHY on the same supply (0.3 to 0.5), loss in the regulator (0.3 to 0.6). The reading itself is good to about 0.35 if `nvidia-smi` reads memory as well as it reads the board.
- Against it: SK hynix gives 3.44 for the HBM3E device, 5% under our 3.61.
- **What moved with it on H100, B200 and B300.** Nobody publishes their compute energy. It is what the power limit leaves after idle and the memory traffic of a dense BF16 product, so dearer memory leaves less: H100 610.66 to 608.89 W (-0.3%), B200 781.38 to 777.35 W (-0.5%), and the B300 files that borrow the B200's. A100 and MI300X have published energies per operation and stay. Gaudi 3 and Blackhole take no HBM energy from these currents and stay.
- `hbm_data: h200` charges all that the board draws, `zeros` the old number. On `nw45_vlsr_realistic` the missing 2.2 would add 8% to a Qwen3-8B token with 16 users; 19 to 20% on an H100 or a B200.
