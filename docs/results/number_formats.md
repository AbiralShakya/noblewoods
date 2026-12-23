# Number formats: what each choice costs at each boundary

Everything here is modelled; no chip has been built. Chip `nw45_vlsr`, dies held at 25 C, Qwen4-35B-A3B decode at 4,096 tokens.
The chip today uses INT8 weights and activations, a BF16 KV cache, FP32 recurrent state, and INT32 and FP32 accumulators.

The MXFP4, NVFP4 and MXFP8 rows use a coarse schedule for some kernels; [the corrected ranges](#a-mapper-fallback-that-made-narrow-formats-look-slow) are below.

| choice | tok/s, batch 1 | tok/s, batch 16 | mJ/token, batch 1 | mJ/token, batch 16 | array cells, mm2 per array | model quality |
|---|---:|---:|---:|---:|---:|---|
| **as designed** | 331.5 | 624.0 | 259.8 | 123.1 | 11.36 | measured: perplexity 14.30 against 14.23, KL 0.028 [1] |
| INT8 sums at exact width (21 bits in the mesh, 27 in SRAM) | +0.1 % | +2.0 % | -1.5 % | -3.1 % | 8.76 | identical results |
| attention sums in FP24, not FP32 | +0.1 % | +0.3 % | -0.1 % | -0.1 % | 11.36 | unverified |
| **INT4 weights, widened by wiring into INT8 cells** | **+20.6 %** | **+20.3 %** | **-27.7 %** | **-23.2 %** | 11.36 | unverified |
| INT4 weights, widened on the vector lanes | -91.3 % | -83.9 % | 5.5x | 3.5x | 11.36 | as above |
| MXFP4 weights and activations, FP4 cells | +9.0 % | +14.4 % | -25.8 % | -25.2 % | 4.87 | unverified; perplexity +45 % on four small models [2] |
| MXFP4 weights, activations stored in INT8, FP4 cells | -3.3 % | -1.2 % | -21.7 % | -19.4 % | 4.87 | unverified |
| NVFP4 weights and activations, FP4 cells | +8.1 % | +12.9 % | -23.4 % | -22.8 % | 5.35 | unverified; keeps 96 to 99 % of BF16 scores on Qwen3-30B-A3B [3] |
| MXFP8 weights and activations, FP8 cells | -4.0 % | -3.4 % | +5.5 % | +4.0 % | 12.14 | measured: perplexity 14.31, KL 0.037 [1] |
| FP8 (E4M3) weights and activations, FP8 cells | 0.0 % | 0.0 % | +2.5 % | +2.2 % | 11.91 | unverified |
| recurrent state in BF16, not FP32 | -4.2 % | -5.7 % | +1.2 % | +1.5 % | 11.36 | harmful with round to nearest [4] |
| recurrent state in INT8 | -6.0 % | -10.7 % | +2.0 % | +4.2 % | 11.36 | unverified; works on Qwen3.5-9B with stochastic rounding [5] |
| KV cache in INT8, not BF16 | -6.0 % | -9.2 % | +2.7 % | +5.1 % | 11.36 | unverified |
| INT4 by wiring, exact INT sums, FP24 attention sums | +20.9 % | +23.7 % | -29.2 % | -26.4 % | 8.76 | unverified |

BF16 weights could not be priced: the model does not fit in two HBM4 stacks. Accumulator, SRAM and vector-lane area is not in
the area column; the declared die outline does not change.

## What would surprise you

**1. The format that matters is the one in HBM, not the one in the multiplier.** INT4 weights save 28.6 mJ/token at batch 16. HBM
gives 18.7 of them, the shorter step's static power 8.0, the wires to the banks 1.8, and the arrays nothing. The time comes from one operation, reading
the selected experts, which falls from 8.7 to 4.4 ms of a 25.6 ms step. FP4 cells make the arrays 57 % smaller and save 5 mJ
more there, yet the step is slower than INT4 in INT8 cells, because the vector lanes must find a new scale for every block of activations.

**2. A narrower format is slower when the vector lanes do the cast.** INT4 weights widened on the lanes run 6 times slower at batch 16 and 11
times at batch 1; the same bits widened by wiring run 20 % faster. BF16 state halves the state traffic and still loses 5.7 %. The
fix is where the cast happens: with one port converter per lane (Aka's `port_converters`), BF16 state costs nothing at batch 16
and saves 1.2 % energy against the same chip without it. At batch 1 it still loses 1.2 % of speed.

**3. INT32 accumulators are 11 bits too wide in the mesh, and those bits are a quarter of the array.** Cells can never overflow
at 21 bits. Cutting to that takes 23 % off the array's area, 28 % off its idle clock and 20 % off its energy per MAC, with bit-identical
results. In time it is worth 2 % at batch 16: there the slowest term in most INT8 layers is not weights but partial sums moving in
and out of accumulator SRAM.

## When is a narrower accumulator free?

A sum of K products with |a| <= A and |w| <= B never exceeds K A B, and all of it is reached when every term is at its limit
with one sign. A signed W-bit register holds up to 2^(W-1) - 1. So

    W = floor(log2(K A B)) + 2

is always enough, and one bit fewer can overflow. INT8 clipped at 127, K = 64: 64 x 127 x 127 = 1,032,256, just under 2^20 = 1,048,576,
so W = 21. At K = 4,096 it is 66,064,384, under 2^26, so W = 27.

| cells | register in the cell (64 rows, or one block) | accumulator SRAM (K up to 4,096) | bits INT32 wastes |
|---|---:|---:|---|
| INT8 x INT8 | 21 | 27 | 11 and 5 |
| INT4 weight x INT8 | 17 | 23 | 15 and 9 |
| MXFP4 (blocks of 32) | 14 | FP32 after scaling | |
| NVFP4 (blocks of 16) | 13 | FP32 after scaling | |
| FP8 E4M3 | 43 | FP32 after conversion | needs 11 more than INT32 |
| MXFP8 (blocks of 32) | 42 | FP32 after scaling | needs 10 more |

It is free whenever the width is at least W: exact, so nothing about the model changes. Below W it depends on the data. Our captured
layers peak at 22 bits (docs/NUMERICS.md), so a 22-bit SRAM word would probably do, but that is a measurement on two layers, not a
guarantee. If both operands may be -128, K = 64 needs 22 bits. A float accumulator is never free in this sense.

## Every boundary, batch 16

Busy time in ms per step, then mJ per token. Background power is under static.

| choice | arrays | vector lanes | local SRAM | shared SRAM | wires to HBM | HBM | static |
|---|---|---|---|---|---|---|---|
| as designed | 8.28, 20.6 | 6.10, 4.8 | 8.41, 1.0 | 0.24, 0.1 | 5.66, 4.8 | 10.72, 42.7 | 49.1 |
| exact INT sums | 7.98, 18.1 | 6.10, 4.8 | 7.59, 0.9 | 0.24, 0.1 | 5.65, 4.8 | 10.72, 42.7 | 47.9 |
| INT4 by wiring | 8.26, 20.6 | 6.11, 4.7 | 8.43, 1.0 | 0.23, 0.1 | 3.30, 3.0 | 6.06, 24.0 | 41.1 |
| INT4 on lanes | 8.33, 21.8 | 145.7, 82.6 | 12.16, 1.4 | 0.24, 0.1 | 3.30, 3.0 | 6.06, 24.0 | 291.9 |
| MXFP4 | 7.81, 15.4 | 6.85, 5.0 | 8.35, 1.0 | 0.07, 0.0 | 3.32, 3.1 | 6.23, 24.7 | 42.8 |
| NVFP4 | 7.81, 16.4 | 6.85, 5.0 | 8.38, 1.0 | 0.08, 0.0 | 3.47, 3.3 | 6.52, 25.9 | 43.4 |
| MXFP8 | 7.81, 21.9 | 6.29, 5.0 | 8.76, 1.0 | 0.05, 0.0 | 5.69, 5.5 | 10.98, 43.9 | 50.7 |
| BF16 state | 8.28, 20.7 | 7.64, 5.5 | 8.41, 1.0 | 0.24, 0.1 | 5.35, 4.5 | 10.34, 41.3 | 51.9 |
| INT8 KV | 8.37, 20.9 | 9.24, 6.8 | 7.76, 0.9 | 0.23, 0.1 | 5.62, 4.7 | 10.57, 42.1 | 53.8 |

Batch 1 and every other choice: [rows.json](number_formats_runs/rows.json).

**Network buffers.** Eight chips, expert parallel, batch 16 each. BF16 to MXFP4 shortens the step by 0.2 % on a full NVLink-5 port and
1.4 % on a one-eighth port, because fixed message latency, not bytes, is most of the 3.8 to 4.4 ms. J/token moves by 0.2 % and
1.1 %. ([network.json](number_formats_runs/network.json))

**Softmax, norms, sampler.** Only FP32 lanes are routed, so cheaper formats were not priced; these are ceilings. All lane energy
together is 4.8 mJ/token at batch 16. Norms are 1.7 % of the step at batch 16 and 11 % at batch 1. The sampler is 0.1 %.

## A dense model: Qwen3-8B (added Dec 22 2026)

Decode, 16 users, 4,096 tokens, dies held at 25 C. Weights are read once a step, all of them; there are no experts to select. Written after the mapper fix below. Ranges are the two whole-bit widths that bracket each block format.

| Arrays and weights | nw45_vlsr, tokens/s | mJ a token | nw7_vlsr, tokens/s | mJ a token | HBM, GB a step |
|---|---:|---:|---:|---:|---:|
| **INT8, as designed** | 722.6 | 154.3 | 752.6 | 83.5 | 26.9 |
| INT8, sums at exact width | +4.1% | -4.3% | +5.5% | -2.8% | 26.9 |
| INT4 weights, widened by wiring | +0.1% | -4.3% | +0.1% | -7.3% | 23.1 |
| NVFP4 | -0.8% | -7.9 to -9.1% | -0.7% | -6.4 to -8.3% | 23.1 to 24.1 |
| MXFP4 | -0.8% | -9.4 to -10.6% | -0.7% | -6.9 to -8.8% | 23.1 to 24.1 |
| MXFP8 | -0.2% | +3.5 to +4.8% | -0.2% | +1.3 to +3.2% | 26.9 to 27.9 |
| FP8 E4M3 | 0.0% | +2.8% | 0.0% | +1.1% | 26.9 |
| BF16 | -35.9% | +77.6% | -32.0% | +46.1% | 34.5 |
| INT8 cache, INT8 cells | -78.0% | 2.9x | -76.2% | 2.2x | 12.4 |

**Fewer weight bits buy no speed here.** On nw45_vlsr a step takes 22.1 ms. Local SRAM is the slowest part for 15.6 ms of it and the arrays for 6.1. HBM is busy for 7.3 ms and is never the slowest, so INT4 frees time that nothing was waiting for. It
still saves the energy of the bytes: 5.8 of the 6.7 mJ. For the Qwen4 mixture above the answer was the opposite, +20%, because reading the selected experts did wait for HBM. The model decides which format is worth building.

**Exact-width sums are the one change that is faster, smaller and gives identical results.** The slowest part is partial sums moving through local SRAM, and 27-bit words are fewer bytes than 32.

**Area.** One array is 64.9 mm2 at 45 nm with its lanes and SRAM. The BF16 mesh for attention is 45.0 of that and the INT8 mesh 11.4. An NVFP4 mesh is 5.4, so the array shrinks by 9%: room for 8.8 arrays where there were 8. Dropping the BF16
mesh, which needs attention in FP8 or INT8, would free seven times as much. We have not simulated that chip.

**Clock.** It does not move. The arrays run at 0.319 GHz, a period of 3.14 ns. The slowest path of the block that applies NVFP4's scales is 3.12 ns, MXFP4's 2.85 and MXFP8's 3.14, which leaves no margin. The FP4 cells alone would close at 1.42 ns, so a
faster FP4 array needs that block pipelined first, and every other part of the die to follow. There is no routed BF16 cell among the twelve; BF16 rows use the engine's own mesh. `python repro/formats/cells.py` prints area, energy and delay for all twelve.

**The INT8 cache row is about our schedule, not the format.** Attention multiplies in BF16, so every cached value is cast on the vector lanes first. The mapper then finds a schedule that keeps the arrays busy 94 ms instead of 18. A cast in the read port,
or attention in INT8, would be a different design.

**Quality** is not free in any row but the first two. Published results for each format, with sources, are in [docs/NUMBER_FORMATS.md](../NUMBER_FORMATS.md). None is for these chips' own rounding.

### A mapper fallback that made narrow formats look slow

The first run of this table had INT4 22% slower than INT8, and NVFP4 33% slower. Fewer bytes should not cost time. The tile mapper refused a kernel that fuses a product with its activation whenever weights were stored in a different format from the cells',
or in a fractional number of bits (4.5 for NVFP4 with its scales). The engine then used a coarse bound: all operands arrive, then all compute. INT8 and FP8 kept the real schedule, so the comparison was unfair.

- INT4 by wiring now keeps the schedule. **This moves results that use `options.weight_unpack`**, the INT4 rows of the first table among them; nothing else in the repository uses it.
- Block formats are priced at the whole bits below and above, `--block-bits floor` and `ceil`. The default, `exact`, still falls back.
- The first table, Qwen4-35B-A3B, was run again. INT4 by wiring moves by 0.1 point (+20.4% at batch 16). Its block-format rows are the coarse ones. With the real schedule, batch 16 gives:

| Qwen4-35B-A3B, nw45_vlsr, batch 16 | In the table | Whole bits above and below |
|---|---|---|
| NVFP4 | +12.9%, -22.8% energy | +14.4 to +20.3%, -20.7 to -26.8% |
| MXFP4 | +14.4%, -25.2% | +14.4 to +20.3%, -21.6 to -27.7% |
| MXFP8 | -3.4%, +4.0% | -4.6 to -0.7%, +2.9 to +9.6% |

Here HBM does limit the step, so the scales' bits show, and the bracket is wide. Every run: [number_formats_runs/mapper_fix](number_formats_runs/mapper_fix).

### Against the prediction

Written before the runs ([prediction](../predictions/format_recipes.md)), from bytes alone.

| nw45_vlsr | Predicted, speed and energy | Result | |
|---|---|---|---|
| INT4 by wiring | +15 to +25%, -12 to -20% | +0.1%, -4.3% | **miss** |
| NVFP4 | +8 to +20%, -15 to -25% | -0.8%, -8 to -9% | **miss** |
| MXFP4 | +10 to +22%, -16 to -26% | -0.8%, -9 to -11% | **miss** |
| MXFP8 | -5 to 0%, 0 to +6% | -0.2%, +4 to +5% | right |
| BF16 | -25 to -35%, +25 to +45% | -35.9%, +78% | speed at the edge, **energy missed** |

The prediction assumed that HBM sets the step. The hand count of bytes was also low: 17.9 GB against 26.9, because attention's schedule reads the cache twice.

## The cells

Twelve blocks routed on NanGate45 through one flow, with the same operands in each format; every one matches exact arithmetic at gate level.
Per cell, or per foot for the units that scale a finished block and add it to an FP32 sum.

| block | area, um2 | pJ per MAC, zero delay | with glitches | idle, pJ per cycle |
|---|---:|---:|---:|---:|
| INT8, 32-bit sum | 1,026 | 0.92 | 2.31 | 0.70 |
| INT8, 21-bit sum | 904 | 0.76 | 2.01 | 0.58 |
| INT4 x INT8, 17-bit sum | 539 | 0.43 | 0.93 | 0.44 |
| FP4, 14-bit sum | 408 | 0.27 | 0.43 | 0.37 |
| FP8, 43-bit sum | 1,056 | 1.00 | 1.90 | 0.84 |
| INT8, 32-bit sum, Gemmini-shaped | 1,513 | 0.94 | 2.36 | 1.16 |
| INT8, 27-bit sum, Gemmini-shaped | 1,358 | 0.86 | 2.19 | 1.00 |
| INT8, 21-bit sum, Gemmini-shaped | 1,168 | 0.75 | 2.00 | 0.84 |
| MXFP4 foot, per block of 32 | 2,803 | 3.16 | 7.14 | 2.01 |
| NVFP4 foot, per block of 16 | 3,899 | 4.33 | 9.51 | 2.79 |
| MXFP8 foot, per block of 32 | 3,573 | 4.33 | 9.71 | 2.49 |

- **NVFP4's scales cost almost as much as its multipliers:** 0.27 of 0.58 pJ/MAC once placed in the mesh. MXFP4's, with half as many blocks and
  power-of-two scales, are 0.10 of 0.44.
- **FP8 is not much dearer than INT8 here** (3 % area, 9 % energy). Its shifter costs what INT8's larger multiplier does. Qualcomm's gate count
  puts FP8 53 % above INT8 [6]; a routed 28 nm array has FP8 *below* INT8, but on a shared datapath [7]. Ours is one design point.
- **The engine's array energy has no glitch power.** Its INT8 record is zero-delay, as these are. With cell delays our INT8 cell takes 2.5 times
  the energy and FP4 1.6 times, so real arrays would favour FP4 more than the table shows.

## Against the prediction

Written first ([prediction](../predictions/number_formats.md)), against the earlier branch's baseline.

| | predicted, batch 16 | result | |
|---|---|---|---|
| INT4 by wiring | +22 %, -26 % J | +20.3 %, -23.2 % | close |
| MXFP4; NVFP4 | +18 %, -25 %; +16 %, -23 % | +14.4 %, -25.2 %; +12.9 %, -22.8 % | time high: re-blocking activations left out |
| MXFP8 | -2.5 %, +5 % | -3.4 %, +4.0 % | close |
| exact INT sums | +1.4 %, -2.5 % | +2.0 %, -3.1 % | close |
| FP24 attention sums | +2.8 % | +0.3 % | miss: most of that SRAM traffic is not partial sums |
| INT4 on lanes | -63 % | -84 % | miss: a cast also needs a multiply |
| BF16 state; INT8 KV | 0 %; 0 % | -5.7 %; -9.2 % | miss: casts take lane slots |
| BF16 state with port converters | 0 %, -1.3 % J | 0 %, -1.2 % | right |
| FP8 cell against INT8 | +80 % area, +70 % energy | +3 %, +9 % | miss |
| NVFP4 scales cost more than its multipliers | yes | almost | miss |

## What is weak

- No 4-bit format has been run on this model. Per-channel INT4, the scheme priced here, is the coarsest of them; group scales would need the feet
  above and are not priced with INT8 activations. This is the measurement to make next.
- Our INT8 cell is a control, not Gemmini: 23 % more area and 18 % less zero-delay energy than the recorded block. The engine keeps
  its own INT8 mesh and takes only ratios. The MXFP8 foot meets setup with no slack. Delays exclude wires.
- FP4 and FP8 casts on the lanes are priced as the measured INT4 and INT8 casts, and FP4 blocks as whole-lane operations. Both are assumptions.
- Attention stays in the BF16 mesh in every row. INT8 KV is charged for a converted copy of the keys written back to HBM every step; a better
  schedule would recover some of its loss.
- Wiring for INT4 widening carries no energy or area.

## Run it

```bash
python -m vlsr.number_formats examples/chips/qwen4_35b_a3b_config.json examples/chips/nw45_vlsr.yaml --batch 16 --choices baseline,int_exact,int4
python -m vlsr.number_formats data/models/qwen3_8b/config.json examples/chips/nw45_vlsr.yaml --batch 16 --choices nvfp4 --block-bits ceil
```

About a minute per choice; `--choices all` for the whole table, `--json FILE` to keep it. Circuits: `physical/openroad/number_formats`.

## Sources

1. Our B300 run, WikiText-2: docs/NUMERICS.md, `vlsr/numerics_contract.py`.
2. Zhao et al., MX-like Tensor Core, ASP-DAC 2027, <https://arxiv.org/abs/2610.26083>. NVFP4-like scales in the same test: +23 %.
3. vLLM LLM Compressor, W4A4 sweep of 20 calibrated variants, router and LM head left in BF16: <https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/research/nvfp4-moe-baseline-sweep-dsikka/>. We price every matrix in NVFP4.
4. Lost in Rounding, <https://arxiv.org/abs/2611.12127>: Qwen3.5-9B falls from 85.6 to 70.8 % on competition maths; stochastic rounding restores it.
5. LoReS, <https://arxiv.org/abs/2611.01864>.
6. van Baalen et al., FP8 versus INT8, <https://arxiv.org/abs/2303.17951>, Figure 3.
7. MFSA, <https://arxiv.org/abs/2610.19645>, Table II: 0.90 pJ for FP8, 1.68 for INT8.
