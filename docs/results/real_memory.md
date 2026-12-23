# Memory counted the way these models are run

Predictions, written first: [real_memory.md](../predictions/real_memory.md). Decode, 16 sequences of 4,096 tokens a chip. Ask for it with `lookup: host` in the
architecture request or `StepEdit(lookup="host")`; a step that would otherwise be refused uses it unasked (below). Constants and their sources: `data/host/host_memory.yaml`.

**Qwen4-35B-A3B runs on one 80 GB A100 in BF16.** It needs 72.5 GB there, not 113.5. The other 41.0 GB is one lookup table that servers keep in host memory. Speed does not change: 603.5 tokens/s either way.

## Three models on three chips

| | formats | on the chip | in host memory | fits | tokens/s | J/token |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B**, A100 (85.9 GB) | BF16, table on the chip | 113.5 GB | | no | 603.5 * | 0.513 * |
| | BF16, table in the host | **72.5 GB** | 41.0 GB | **yes** | 603.5 | 0.513 |
| B200 (193.3 GB) | BF16, table on the chip | 113.5 GB | | yes | 1,964.9 | 0.211 |
| | BF16, table in the host | 72.5 GB | 41.0 GB | yes | 1,964.9 | 0.211 |
| nw45_vlsr (103.1 GB) | INT8, table on the chip | 57.9 GB | no host link | yes | 624.1 | 0.123 |
| **DeepSeek-V4.1-Flash**, A100 | released, widened to BF16 | 298.7 GB | 202.8 GB | no | 138.1 * | 2.48 * |
| B200 | released, MXFP4 as it is | 298.7 GB | 202.8 GB | no | 815.3 * | 0.456 * |
| nw45_vlsr | INT8, tables on the chip | 748.8 GB | no host link | no | 111.0 * | 0.782 * |
| **Kimi-K3.1-Pro**, A100 | released, widened to BF16 | 1,570.1 GB | no table | no | 24.3 * | 14.5 * |
| B200 | released, MXFP4 as it is | 1,570.1 GB | no table | no | 131.9 * | 2.99 * |
| nw45_vlsr | INT8 | 2,789.5 GB | no table | no | 19.8 * | 4.50 * |

\* The same chip with enough memory at the same speed: a cost of the model, not a machine. DeepSeek-V4.1 needs two B200s even so, Kimi nine.

## The read and its deadline

| | rows | bytes | arrives after | the layer needs it after | waits |
|---|---|---|---|---|---|
| Qwen4 decode, A100, layer 1 | 256 | 66 KB | 4.4 us | 598 us | 0 |
| Qwen4 prefill 1 x 4,096, A100, layer 1 | 65,536 | 16.8 MB | 784 us | 4,478 us | 0 |
| DeepSeek-V4.1, B200, layer 1 | 384 | 101 KB | 7.2 us | 475 us | 0 |
| DeepSeek-V4.1, B200, layer 14 | 384 | 101 KB | 14.3 us | 6,827 us | 0 |

A row of DeepSeek-V4.1 is 264 bytes, 256 of values and 8 of scales, as the released file stores it, so it takes three 128-byte requests, not two. The prediction left the scales out and said 196.6 GB; the tables are 202.8.

A PCIe link is more than fast enough. The energy is 0.10 mJ of a step that takes 8 J. Host memory is the tier to use unless host memory itself is short.

## Every entry point

`vlsr run`, `vlsr.run()` and the workbench fall back to this by themselves, in one case: a preset with a sourced host link (the A100 and the B200) would refuse a decode or prefill step for lack of memory, and the model has such
a table. The step then runs with the table in host memory, pays for the read, and says so in its report, its card and its Overview row. Nothing else changes: a step that fits keeps its table on the chip, a chip without a link is
still refused, and a step that is too large without the table too gets the first refusal. `vlsr.rack` keeps its own memory count and never does this.

Qwen4-35B-A3B in BF16 on `nvidia_a100_sxm4_80gb`, 16 x 4,096, refused before:

| | tokens/s | J/token | on the chip |
|---|---|---|---|
| `vlsr run`, `vlsr.run()` and the workbench, each | 86.54 | 7.486 | 72.5 GB |

86.5 is not the 603.5 above. That preset launches kernels one by one from the host and uses the default streaming sampler, 9,718 of the step's 11,341 kernels; launching them takes 185 ms and hides the format from the speed
(INT8 gives the same tokens/s and 7.387 J). The chip file of the first table launches a compiled graph. Compare J/token, not tokens/s, to tell two formats apart on this preset.

The Overview shows a design on the fewest of its chips that hold the model, so a design that needed two for the table alone now shows one. Its default formats are INT8 with a BF16 cache, in which the 16 x 4,096 point above fits.
At 64 x 28,672 it does not, and the A100's row changes from 2 chips, 547 tokens/s and 1.23 J/token to 1 chip, 346 tokens/s and 1.89 J/token, "n-gram table, 20 GB, in host memory" (J/token covers all 8 installed chips). To see the
two-chip run, set two chips in the design. DeepSeek-V4.1-Flash in the same INT8 formats, refused before on eight A100s, now runs there: 26.8 tokens/s for one user at 4,096 tokens. In a split model each chip reads its own share of the rows over its own link, and the note gives the share: "51 GB a chip".

## Against published measurements

[arXiv 2611.13413](https://arxiv.org/abs/2611.13413) measured DeepSeek-V4.1-Flash under SGLang on 4 x H200 at 128 sessions, 29.4 ms a step.

| | measured | here | |
|---|---|---|---|
| its equation for two late layers, six pairs of delays | 0.12 to 5.54 ms | within 0.2 ms | our rule is that equation |
| host read of both tables | 20 to 160 us over 8 to 256 sessions | 26 us at 128 | in the range, at its low end: kernel launch and address translation are left out |
| layer 14's window, share of the step | 0.318 | 0.346 | 9% long |
| layer 1's window, share of the step | 0.009 | 0.024 | **2.6 times too long** |
| both tables on one NVMe disk, no cache | +6.4% | +7.1% | with their fit of read time and their windows; layer 14's read comes out 11% long |

**The miss to remember is layer 1.** Our step gives it a whole layer; the measured server gives it a third of that, because its clock starts before the step's kernels do. It does not matter for host memory (7 us). It does for a disk: with our
window an uncached NVMe read of 2.3 ms would wait 1.9 ms, with theirs 2.1. Use `lookup: nvme` with that in mind; it holds their fit for one disk shared by four GPUs and no cache.

vLLM reports the FP8 release on one 48 GB GPU at about 43 GiB with 64 sessions ([issue 7047](https://github.com/gpustack/gpustack/issues/7047)). Weights without the table are 36.96 GiB there. We hold no FP8 file for this model yet, so this is a check still to do.

## Our own chips

They have no host link, and none is assumed. Asked for one, `nw45_vlsr` is refused with what it would need: **0.06 GB/s for decode at 16 users**, a small fraction of one PCIe lane, inside a window of 581 us. The table is 20.5 GB of its 57.9 GB in INT8.
State a link (`host_link: {bytes_per_s: ...}`) to price it. Its pins, area and power are not in our floorplan.

## What a refusal says now

> qwen4_35b_a3b needs 113.5 GB and the chip has 85.9 GB. It holds experts 64.4 GB (bf16), n-gram lookup table 41.0 GB (bf16), linear attention 2.0 GB (bf16), key-value cache 1.4 GB, everything else 4.7 GB. It fits with the lookup
> table in host memory, as servers keep it: 72.5 GB, 13.4 GB free (the rows are read while earlier layers run). Ask: lookup: host. It fits with weights in 8 bits: 57.9 GB, 28.0 GB free (quality: check the model's own 8-bit release).

The architecture answer carries the same as data: `memory.by_component` (component, format, bytes, place) and `memory.options`, each with its own table.

## Limits

- The request limit (256 on their way, 1.3 us each) was measured on PCIe 3.0. Newer links allow more, so a B200's read is probably faster than here.
- 168 pJ a bit for the link holds about 50 W the GPU spends to be awake. Host DRAM is the device core at datasheet maximum currents, 5.7 pJ a bit, without pins or the CPU's controller. An estimate.
- A gigabyte of table in host memory is not free: 202.8 GB a server for DeepSeek-V4.1.
