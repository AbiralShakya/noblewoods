# The engine beside open simulators and measurements (Dec 22 2026)

Same inputs into our engine and the best open simulator we could build for each part, and a published measurement beside them where one exists.
The measurement outranks both. No engine number was changed.

    python repro/simulator_crosscheck.py          every table below, under a second, from data/validation/crosscheck/*.json
    python repro/simulator_crosscheck.py --live   also recomputes our network column with today's engine

`repro/crosscheck_runs/` holds the scripts that ran the tools. The versions and full settings are in each JSON file.
"Error" is number / measured - 1. An error factor of x1.10 means 10% off in either direction (geometric mean).

## The answer

**As good as the best open tool:** heat, array cycle counts, streaming memory, collectives on the A100 board (fitted there), and one GPT-3 layer
on the A100 as a total.
**Worse:** collectives on an NVL72 rack (2.4 times too slow), softmax and layer norm on the A100, TPU v4 at batch 1, small random memory reads
(half the rate), the default HBM4 timing (half the pins), and GPU training power.

| Part | Ours | Best open tool | Measured truth | Independent of us? |
|---|---|---|---|---|
| A100, GPT-3 layer, prefill / decode | -14% / -2% shipped; -5% / -5% measured-kernel file | LLMCompass -2% / -12% | yes | yes |
| A100, single calls (24 held-out points) | x1.03 to x2.2 | LLMCompass x1.04 to x1.15 | yes | yes |
| TPU v4, whole forward pass, 23 points | 26% mean error, never fitted | SCALE-Sim v3 12%, 8 points, fitted on them | yes | yes |
| TPU v6e, whole forward pass, 8 points | 13%, never fitted | SCALE-Sim v3 15%, fitted on them | yes | yes |
| Collectives, 4 x A100 | 7 to 10%, fitted on every other size | ASTRA-sim 2 56 to 85% | yes | yes |
| Ring all-reduce, GB200 NVL72, 2 to 64 GPUs | **139%** | ASTRA-sim 2 30% | yes | yes |
| HBM2 stream | 0.93 of the pins | DRAMsim3 0.92, Ramulator 0.92 | no, for this part | yes |
| HBM2 random 32 to 128 B | 0.12 to 0.50 | 0.25 to 0.91 | no | yes |
| HBM4 stream | 0.45 default, 0.90 with Ramulator's timings | Ramulator 0.78 to 0.95 | none published | yes |
| Array cycles, weight and input stationary | equal in 36 of 36 | SCALE-Sim v3 | TPU, through a fit | AccelForge is our mapper; SCALE-Sim is independent |
| SRAM at 45 nm | 1.8 to 3.5 times CACTI's read energy | CACTI 7 | cell size only | yes |
| Router hop | 15.1 pJ; 8.7 clock gated | DSENT 3.9 + 10.6 leakage | 11.2 pJ at 32 nm | yes |
| Heat | 0.4% from exact | 3D-ICE 0.3% | exact series | yes |
| GPU energy | decode 6%, training 2 to 39% high | TokenJoule 3.4%, 4.4% | yes, different runs | yes |

## Whole chips

### A100 against LLMCompass

LLMCompass (2e015fd) was run as its own scripts run it. The measurements are the ones in its repository: single PyTorch calls timed from the host,
and one GPT-3 175B layer on four GPUs. Its overheads were set on all of these points. Ours were fitted on every other point, so only the rest are scored.

| Held-out points | n | LLMCompass | Ours, shipped chip | Ours, measured-kernel file |
|---|---|---|---|---|
| Matmul | 5 | x1.05 | x1.69 | x1.52 |
| Matmul without the 8,192 point | 4 | x1.06 | x1.15 | x1.03 |
| Softmax | 5 | x1.04 | x2.12 | x2.15 |
| Layer norm | 5 | x1.15 | x1.68 | x1.60 |
| GELU | 10 | x1.05 | x1.10 | x1.11 |
| GPT-3 layer, prefill, by operation | 10 | x1.12 | x1.27 | x1.19 |
| GPT-3 layer, decode, by operation | 9 | x1.15 | x1.16 | x1.17 |

| GPT-3 layer | Measured | LLMCompass | Ours, shipped | Ours, measured-kernel file |
|---|---|---|---|---|
| Prefill | 66.7 ms | 65.3 | 57.2 | 63.2 |
| Decode | 1.11 ms | 0.97 | 1.08 | 1.05 |

"Shipped" is the preset under `examples/chips/a100_class.yaml`. "Measured-kernel file" is `examples/systems/calibrated/a100_train_kernels.yaml`.

- **The shipped A100 runs matrix products at 100% of peak.** The comment in `a100_class.yaml` says a fitted efficiency is included. It is not: the
  preset states none, and the file's `overrides` are empty. That is the 14% on prefill.
- **Softmax and layer norm at width 4,096** take 481 and 348 us, against 27 and 53 at width 1,024. PyTorch changes kernel there. We miss it (36 and 57 us).
- **Matmul at 8,192** measured 61 ms, against 4.5 at 4,096. LLMCompass's tiling search lands on it. We give the regular 9.
- **Decode's total is good partly by luck.** The shipped chip charges 80 us for the all-reduce (26 measured), which hides products that are too fast.
- LLMCompass's repository has A100 and MI210 measurements. It has no TPU ones, so TPUs are compared below with another source.

### TPU v4 and v6e against SCALE-Sim v3

SCALE-Sim's repository holds measured times of whole models on real TPUs. Nothing in our engine had used them, so this is a blind test of our presets.
Qwen2.5-0.5B and SmolLM2-135M, 128 to 1,024 tokens, batch 1 to 32, bf16, every logit.

| Chip | Points | Ours, mean error | Median signed | Worst | SCALE-Sim, batch 1 |
|---|---|---|---|---|---|
| TPU v4, all | 23 | 26% | -27% | -64% | not modelled above batch 1 |
| TPU v4, batch 1 | 8 | 40% | -38% | -64% | 12% |
| TPU v6e, batch 1 | 8 | 13% | -12% | -26% | 15% |

- **The presets do not run a language model as shipped.** They stop on inputs Google does not publish (on-chip memory rate, small indexed reads, and
  on v6e energies). We set the on-chip rate high enough never to bind, set missing energies to zero (only time is compared), and left out the
  embedding read and the sampler. So our times are closer to a lower bound.
- **SCALE-Sim's 12 and 15% are fitted on these same points.** Ours are not fitted on any TPU timing.
- **Why v4 is low:** small kernels are free in our preset, and weight folds follow each other with no gap. For v4, no overlap between folds takes the
  mean error from 26 to 16%, and a 1.1 us floor on each kernel (about SCALE-Sim's measured minimum) takes it to 21%. On v6e both changes
  make it worse (13 to 37% and 18%), so neither is a general fix, and v6e's 13% may include cancelling errors.
- One matmul on its own, against SCALE-Sim's fit of its measured kernels: ours is 7% fast on v4 at 8,192 rows, 39% fast at 1,024; on v6e 21% and 58%.
  The fit is linear in SCALE-Sim's own cycle count, so it favours that tool.

## Networks

ASTRA-sim 2 (4ce9ecf), analytical backend, ring collectives, datasheet link rates and the 936 ns link latency from its own H100 file.

| System | Collective | Points | Ours | ASTRA-sim | Ours, 16 MiB and up | ASTRA-sim, 16 MiB and up |
|---|---|---|---|---|---|---|
| 4 x A100 | all-reduce | 42 | 10% | 56% | 14% | 32% |
| 4 x A100 | all-gather | 41 | 7% | 75% | 12% | 45% |
| 4 x A100 | reduce-scatter | 41 | 8% | 75% | 13% | 38% |
| 4 x A100 | all-to-all | 41 | 10% | 85% | 10% | 74% |
| GB200 NVL72 | ring all-reduce | 96 | **139%, all too slow** | 30% | 55% | 24% |

- **The two models are the same formula.** Given the same latency and rate, our ring form equals ASTRA-sim's within 0.01%. Only the inputs differ.
- **On the A100 the comparison is not even.** Our terms were fitted on every other size of the same runs. ASTRA-sim has no term for software time.
- **On the NVL72 our latency is wrong.** `vlsr/rack.py` carries 6.76 us per extra GPU over from the A100 board. The GB200 paper measured about 2.7. Two of
  its points (2 and 8 GPUs, 1 KiB) used as the latency bring the other 64 points from about 140% to a 3% median error, with the worst still 61% off.
  `vlsr.arch_scale --latency gb200` already uses that paper. The rack report and the workbench do not.
- The best algorithm on GB200 takes 1.6 to 2.5 us for 1 KiB. Ours says 13.7. At 32 MiB the two agree within 15%.
- ASTRA-sim's unaware backend ignores a shared port in all-to-all. Its aware backend is at 76% there.
- No measured all-to-all on NVL72 was found, so expert traffic on a rack is unchecked.

## Memory

One set of timings into all three: HBM2 at 2 Gb/s from DRAMsim3's own file, with 2 and 4 clocks between columns. Each simulator's best address mapping.
Share of the pin rate:

| Pattern | DRAMsim3 | Ramulator 2.1 | Ours |
|---|---|---|---|
| Sequential reads | 0.92 | 0.92 | 0.93 |
| 75% reads | 0.90 | 0.81 | 0.86 |
| 50% reads | 0.87 | 0.70 | 0.80 |
| Random 32 B | 0.25 | 0.25 | **0.12** |
| Random 64 B | 0.49 | 0.49 | **0.25** |
| Random 128 B | 0.91 | 0.83 | **0.50** |
| Random 256 B | 0.92 | 0.88 | 0.83 |
| Random 4 KiB | 0.92 | 0.90 | 0.83 |
| Random 16 KiB, an expert's share of one pseudochannel | 0.92 | 0.92 | 0.83 as a gather, 0.93 as an expert stream |

- **Small random reads get half the rate they should.** `vlsr/dram_timing.py`, `_row_command_ns` (line 1461), multiplies the spacing between row
  openings by the two pseudochannels of a channel. Both simulators apply that limit to each pseudochannel alone.
- Expert reads are priced as streams of whole experts, and those agree within 2%.
- **HBM4's default is half the pins.** `vlsr/presets/memory/dram_timing.yaml` line 21 leaves 4 clocks between columns, and a burst lasts 2. Ramulator's
  HBM4 model, which cites JESD270-4A, uses 2, and delivers 0.78 to 0.95. We did not open the standard. The knob
  `memory.hbm.column_spacing: jedec_hbm3` fixes it, and `nw45_vlsr` and `nw7_vlsr` set it.
- **It costs the other chips nothing today.** On `nw7` and `nw45_final`, Qwen3-8B at batch 1 stays at 158 and 142 tokens/s with the knob and a
  doubled controller port. The on-die bus, 2.04 TB/s, is the limit. Any study that widens that bus on the default timing will understate the gain.
- Measured, for scale: an H200 reads at 0.94 of its HBM3E pins and copies at 0.83 (Olgun et al., MICRO 2026).
- When a chip's HBM matches a stored profile, the engine caps its rate with Ramulator results. This test avoids those profiles.

## Arrays

SCALE-Sim v3 (5d56644), nine matmuls on 64 x 64 and 128 x 128 arrays, no memory stalls. AccelForge is the engine's own mapper, not a second opinion.
Timeloop was not built: it needs barvinok, about 30 minutes, and AccelForge comes from the same group.

| Dataflow | Cases | Equal to the cycle | Our pipelined folds are faster by |
|---|---|---|---|
| Weight stationary | 18 | 18 | 1.08 to 3.78 times |
| Input stationary | 18 | 18 | 1.17 to 3.75 times |
| Output stationary | 18 | 0 (-86% to +40%) | 0.83 to 8.00 times |

- Our chips use pipelined folds, which load the next weights while the current fold runs. SCALE-Sim has no such array, so that speed is unchecked here.
- Output stationary differs by design. We drain an array before the next fold, and we pack several copies of a short batch into idle rows. Only
  the Gaudi 3 preset uses it.

## SRAM, router, heat

**SRAM at 45 nm.** OpenRAM on FreePDK45 with extracted SPICE (up to 4 KiB) against CACTI 7:

| Macro | Read, ours / CACTI | Access | Area | Leakage |
|---|---|---|---|---|
| 1 KiB x 32 | 2.83 / 1.30 pJ | 0.48 / 0.21 ns | 0.0149 / 0.0038 mm2 | 0.09 / 0.58 mW |
| 4 KiB x 32 | 6.86 / 2.86 pJ | 0.65 / 0.27 ns | 0.0487 / 0.0146 mm2 | - / 2.58 mW |
| 4 KiB x 64 | 7.73 / 3.32 pJ | 0.67 / 0.27 ns | 0.0479 / 0.0150 mm2 | - / 2.58 mW |
| 8 KiB x 64 | 16.5 (fit) / 5.29 pJ | - / 0.29 ns | 0.0899 / 0.0263 mm2 | - / 4.31 mW |

Ours takes 1.37 um2 a bit in the 8 KiB macro. CACTI takes 0.40. Intel's 45 nm cell is 0.346 um2 (Mistry et al., IEDM 2007), before any periphery. A foundry
45 nm SRAM is therefore much denser than ours, and closer to CACTI. Ours is a real layout, but in an academic kit. No measured energy was found.

**Router hop**, five ports, 70-bit flits, 45 nm, same load. Ours, routed: 15.1 pJ a flit, 8.7 with clock gating. DSENT: 3.9 pJ of switching and
10.6 of leakage. The totals agree by accident. DSENT's low-threshold library leaks 17 times more, and it charges almost no clock power. Silicon: Piton
measured 11.2 pJ a hop for 64 bits at 32 nm with the wire across a 1.1 mm tile (McKeown et al., HPCA 2018). Our gated hop plus the same wire is 12.6,
at an older node. Piton's figure leaves out clock and leakage.

**Heat.** A 2 mm, 10 W source on a silicon slab with an exact solution:

| Source | Exact, mean / hottest | HotSpot (ours) | 3D-ICE 4.0 |
|---|---|---|---|
| Centre | 29.23 / 34.98 C | 29.35 / 35.05 | 29.32 / 35.02 |
| Corner | 34.73 / 40.48 C | 34.87 / 40.57 | 34.82 / 40.51 |

This checks the solver. It does not check material values or cooling.

## GPU energy

TokenJoule (arXiv 2611.31509) publishes no code address and no absolute energies that we found, so the errors come from different runs.

| | TokenJoule | Ours |
|---|---|---|
| Decode or inference | 3.4% (84 runs) | 5.8% median, 6.4% worst (6 held-out points, watts) |
| Training | 4.4% (43 runs) | forward +2 to +16%, AdamW +33 to +39% (watts) |
| Fitted to workloads | nothing | the L2 energy, on decode |
| HBM, L2, shared memory, pJ a bit | 13.1, 4.7, 1.6 | 3.6, 9.5, 1.6 |

Ours moves the cost of an HBM bit from the HBM into the L2, which every HBM byte crosses twice. The sum is 22.6 pJ against 17.8. In decode that works.
AdamW and training touch the L2 in other proportions, and there it is too high.

## Ranked

**As accurate as the best open tool**
1. Heat: within 0.4% of exact, as 3D-ICE.
2. Array cycles: identical to SCALE-Sim for weight and input stationary.
3. Streams and expert reads from HBM: within 2% of DRAMsim3 and Ramulator, given the right timings.
4. Collectives on a board we measured: 7 to 10%.
5. Whole passes on TPU v6e and one GPT-3 layer on the A100.

**Worse, largest first**
1. Ring all-reduce on NVL72: 139% against 30%.
2. Softmax and layer norm on the A100: x2.1 and x1.6 to 1.7, against x1.04 and x1.15.
3. Small random HBM reads: half.
4. Default HBM4 rate: 0.45 against 0.78 to 0.95.
5. TPU v4 at batch 1: 40% against 12%.
6. GPU training power: up to 39% against 4.4%.

**Five changes that would help most**

| | Change | Evidence |
|---|---|---|
| 1 | Give the NVLink 5 level its own latency from the GB200 paper (`vlsr/rack.py` `measured_terms`, `flat`) | About 140% to 3% median error on 64 points not used |
| 2 | Put the fitted matmul efficiency in the shipped A100 (`examples/chips/a100_class.yaml`), or correct its comment | Fitted 0.879: matmul x1.15 to x1.08, prefill layer -14% to +1%. With the tile rule instead: x1.03 and -5% |
| 3 | Apply the row-opening limit per pseudochannel (`vlsr/dram_timing.py` 1461) | 32 to 128 B reads are half of both simulators |
| 4 | Make 2 clocks the HBM4 default (`dram_timing.yaml` 21), with the controller port to match | Ramulator 0.78 to 0.95 against 0.45. No change to today's chips |
| 5 | Make the TPU presets run, then fit v4's fold gap and kernel floor on half of SCALE-Sim's public timings | v4 26% to 16% with the fold gap alone. Not v6e, which gets worse |

## Not done

- Timeloop, ORION and ASTRA-sim's packet-level backend were not built.
- No measured HBM4, no measured 45 nm SRAM energy, and no measured rack all-to-all was found.
- Batches above 1 on TPU v6e are not in the public data. GPT-2 rows were left out, because the engine does not read GPT-2.
- Patches needed to build on macOS: Ramulator (one `template` keyword, `FMT_CONSTEVAL` empty), DSENT (three header guards), CACTI (no SSE flags),
  3D-ICE (GCC and a newer Bison). DRAMsim3 crashes on exit after writing its results.
