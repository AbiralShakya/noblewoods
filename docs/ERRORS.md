# Every comparison with something outside VLSR

One row for each comparison this repository records, the bad ones included. Error is VLSR's number over the other one, minus 1. For a time, minus is too fast; for a speed, plus is too fast. **First** says whether VLSR's number was
fixed before the measurement was read: *yes*, *no*, or *in part*. **Format** is the number format both sides used. An entry point that is given no format prices the checkpoint's own, which is BF16 for the models below unless a row
says otherwise ([NUMBER_FORMATS.md](NUMBER_FORMATS.md)). The page of each row has every point.

No chip built from our own circuits has been compared with silicon: none exists. Whether the *change* VLSR predicts for an edit is right was tested on A100s only: [our runs](results/a100_changes.md), and sixty published changes, predicted blind ([first set](results/a100_published.md), [second](results/a100_published_2.md)). The ratios of other tests are marked **ratio**.

## Whole steps on GPUs

| What | Against | Points | Median | Worst | First | Format | Page |
|---|---|---:|---:|---:|---|---|---|
| **ratio** One edit to a setup, A100: batch, prompt, model, KV heads, format, GPUs | 16 publications | 18, and 12 not answered | **47%** | **6.8 times** | yes | as published | [a100_published](results/a100_published.md) |
| **ratio** The same, a second set after two faults were fixed | 16 other publications | 17, and 13 not answered | **25%** | **1.9 times** | yes | as published | [a100_published_2](results/a100_published_2.md) |
| **ratio** One edit to a training step, A100 | our runs | 18 | 2% | 7% | the steps, yes | BF16 | [a100_changes](results/a100_changes.md) |
| `vlsr layer --time`: one-head attention, 512 to 4,096 tokens, A100 | ssm-bench | 12, of 4 sizes | **-44%** | **-50%** | yes | BF16 | [layer_ssm_bench](predictions/layer_ssm_bench.md) |
| `vlsr layer --time`: a state-space loop over tokens, all launches, A100 | ssm-bench | 24 | 6% | -25% | yes | BF16 | [layer_ssm_bench](predictions/layer_ssm_bench.md) |
| The same command after two launches and a softmax were mended: attention written out by hand, A100 | fxmarty's benchmark | 135 | -17% | -48% | no | FP16 | [layer_attention_miss](results/layer_attention_miss.md) |
| Decode step, Qwen3.5-2B under vLLM, A100, `examples/chips/a100_vllm_graph.yaml` | our runs | 6 | 2.5% | -7.2% | yes | BF16 | [data](../data/validation/a100_vllm_graph.json) |
| The same, the run its two constants were fitted on, as predicted before the fit | our runs | 8 | 13% | +44% | yes | BF16 | [data](../data/validation/a100_vllm_graph.json) |
| Prefill of 8,192 and 16,384 tokens, the same chip file | our runs | 2 | -11% | -11% | no | BF16 | [gpu_tiles](results/gpu_tiles.md) |
| Recurrence kernels in that prefill | our runs | 2 | -56% | -57% | no | BF16 | [gpu_tiles](results/gpu_tiles.md) |
| **Highest request rate** within 2 s and 100 ms a token, `vlsr traffic`, a 33B model in 4 bits, A100 PCIe, vLLM 0.34 | a published search | 1 | +14%, or -30% with our own power limit | | yes, as a range | INT4 weights | [traffic](results/traffic.md) |
| The most 16 to 64 users get out of Llama-3.1-8B, 40 GB A100, vLLM 0.23 | a blog, read from its plots | 3 | 4% | +6% | yes | BF16 | [traffic](results/traffic.md) |
| **The most a busy 8B server does**, A100 PCIe, vLLM of September and December 2026, first try; +20%, +17%, +24%, -4%, +20% after two faults were fixed | a vLLM pull request | 5 | +39% | **+63%** | yes | BF16 | [traffic](results/traffic.md) |
| Reading only, generating only, a burst of unstated lengths, A100 SXM, vLLM of 2026 | two vLLM pull requests | 4 | 8% | **-29%** | yes | BF16 | [traffic](results/traffic.md) |
| A quiet server, Llama-2-7B, 40 GB A100, vLLM 0.5.4: first token and time per token, median and 99% | a vLLM issue | 4 | 8% | -21% | yes, decoding scaled by hand to the board | FP16 | [traffic](results/traffic.md) |
| Llama-3.2-1B at 60 a second, no host time; its host sets the pace | a vLLM pull request | 4 | -84% | **-90%** | yes | BF16 | [traffic](results/traffic.md) |
| Forward pass, eager PyTorch, A100, Qwen3-0.6B and Llama-3.2-1B, `examples/systems/calibrated/a100_train_eager.yaml` with `execution_style: eager` | our runs | 6 | -5.5% | -8% | yes | BF16 | [a100_muon_whole_steps](results/a100_muon_whole_steps.md) |
| Backward pass, the same file and style | our runs | 6 | -2.5% | -3% | yes | BF16 | [a100_muon_whole_steps](results/a100_muon_whole_steps.md) |
| AdamW's update, the same file and style | our runs | 6 | -4% | -4% | yes | FP32 state | [a100_muon_whole_steps](results/a100_muon_whole_steps.md) |
| Muon's update, the same file and style | our runs | 6 | -13% | -15% | yes | BF16 | [a100_muon_whole_steps](results/a100_muon_whole_steps.md) |
| Whole training step in the compiled style VLSR prices when nobody asks for `execution_style: eager`, as the bare A100 preset does | our eager runs | 16 | -49% | -56% | yes | BF16 | [eager_small_kernels](results/eager_small_kernels.md) |
| Attention, matrix products and AdamW of a model never measured, SmolLM2-360M | our runs | 20 | 7% | -22% | yes | BF16 | [a100_training_blind2](results/a100_training_blind2.md) |
| Backward attention of a head width whose loop was not modelled, SmolLM2-135M | our runs | 4 | 19% | -42% | yes | BF16 | [a100_training_blind](results/a100_training_blind.md) |
| Decode step, Qwen3.5-2B, B300, whole step | our run | 8 | 19% | -28% | yes | BF16 | [b300_launch_run](results/b300_launch_run.md) |
| The same, GPU kernels only | our run | 8 | 10% | -15% | yes | BF16 | [b300_launch_run](results/b300_launch_run.md) |
| Prefill of 8,192 and 32,768 tokens, B300, kernels | our run | 2 | -21% | -24% | yes | BF16 | [b300_launch_run](results/b300_launch_run.md) |
| Eager training, forward and backward, B300 | our run | 2 | -77% | -78% | yes | BF16 | [b300_launch_run](results/b300_launch_run.md) |
| Time for each cached token in decode attention, H100 | vLLM blog | 2 | +18% | +22% | yes | BF16, FP8 | [decode_attention_overlap](results/decode_attention_overlap.md) |
| The same with `fusion.overlap.attention: tiled`, an option | vLLM blog | 2 | 4% | -7% | yes | BF16, FP8 | [decode_attention_overlap](results/decode_attention_overlap.md) |
| FlashAttention-2 forward speeds, A100, the attention option | paper | 24 | 4% | +13% | in part | BF16 | [gpu_attention_schedule](results/gpu_attention_schedule.md) |
| FlashAttention-3 forward speeds, H100, the option | paper | 32 | 5% | -28% | in part | BF16 | [gpu_attention_schedule](results/gpu_attention_schedule.md) |
| FlashAttention-4 forward speeds, B200, the option | paper | 12 | 22% | -31% | in part | BF16 | [gpu_attention_schedule](results/gpu_attention_schedule.md) |
| FlashAttention-4 backward, B200, the option | paper | 12 | 36% | -58% | yes | BF16 | [gpu_attention_schedule](results/gpu_attention_schedule.md) |
| One GPT-3 175B layer on four A100s, prefill; decode, `a100_class.yaml` | LLMCompass's runs | 2 | | -14%; -2% | no | FP16 | [simulator_crosscheck](results/simulator_crosscheck.md) |
| Matrix products, A100 | LLMCompass's runs | 5 | | x 1.69 mean | no | FP16 | [simulator_crosscheck](results/simulator_crosscheck.md) |
| Softmax; layer norm, A100 | LLMCompass's runs | 5; 5 | | x 2.12; x 1.68 mean | no | FP16 | [simulator_crosscheck](results/simulator_crosscheck.md) |

**The bare A100 preset has none of the small errors above.** Decode and prefill used a chip file with measured kernel start-up; the training passes used the calibrated file named in their row. The preset itself, `nvidia_a100_sxm4_80gb`,
prices a compiled training step, which gave a third to a half of the time our eager runs measured, and its decode has not been compared. `vlsr run` charges the H100 preset 10.9 us for every kernel it launches, eager PyTorch's figure, and `vlsr roofline`, `vlsr.run`
and the workbench do not: 6% on Qwen3-8B, 14 times on SmolLM2-135M ([sanity_sweep](results/sanity_sweep.md)). Which is right depends on the serving software. Not resolved.

## Servers and published throughput

| What | Against | Points | Median | Worst | First | Format | Page |
|---|---|---:|---:|---:|---|---|---|
| Llama 3.1 8B Offline, tokens/s an accelerator, eight NVIDIA parts | MLPerf 5.1 and 6.0 | 8 | +44% | +105% | yes | FP8, NVFP4 | [blind_ranking](results/blind_ranking.md) |
| **ratio** Which of two of them is faster; the geometric mean of peak rate and bandwidth gets 27 right | the same | 28 pairs | 25 right | | yes | FP8, NVFP4 | [blind_ranking](results/blind_ranking.md) |
| Llama 3.1 8B on an H100, users derived | NVIDIA, TensorRT-LLM | 10 | 6% | +31% | yes | FP8, FP8 cache | [decode_attention_overlap](results/decode_attention_overlap.md) |
| Llama 8B and 70B on H100, B200, MI300X, with prompts | NVIDIA, InferenceX copy | 9 | 21% | +40%, -35% | yes | FP8, NVFP4 | [sanity_sweep](results/sanity_sweep.md) |
| One user of Llama 3.1 8B on the WSE-3 preset; before travel across the wafer was priced, 208 times | Cerebras | 1 | | **19 times too fast** | no | BF16 | [sanity_sweep](results/sanity_sweep.md) |
| Llama 2 70B on eight A100s and eight H100s, first token and each token | Splitwise | 8 | | 1.4 to 2.8 times too fast | yes | BF16 | [architecture](studies/architecture.md) |
| **ratio** H100 over A100: first token; each token | Splitwise | 2; 2 | -5%; +24% | -6%; +33% | yes | BF16 | [architecture](studies/architecture.md) |
| Power of an H100 on a prompt; while generating, share of its rating | Splitwise | 1; 1 | | 0.46 for 0.86; 0.18 for 0.44 | yes | BF16 | [architecture](studies/architecture.md) |

## Many chips

| What | Against | Points | Median | Worst | First | Format | Page |
|---|---|---:|---:|---:|---|---|---|
| Sliding-window attention on 32 to 128 H100s, eight programs, speed | learningmachine.ai | 162 | 13% | +54% | yes | BF16 | [ideas_parallel](results/ideas_parallel.md) |
| The article's other figure (its Figure 9): point to point; its hybrid, one point its author marks as unstable | the same | 18; 18 | 4%; 9% | +33%; **+79%**, next +24% | yes | BF16 | [ideas_parallel](results/ideas_parallel.md) |
| **ratio** The faster of two programs, more than 30% apart; 10 to 30% | the same | 105; 82 pairs | 105 right; 58 right | | yes | BF16 | [ideas_parallel](results/ideas_parallel.md) |
| The same, peak memory | the same | 162 | medians by program 7 to 73% too low | -73% as a median | yes | BF16 | [ideas_parallel](results/ideas_parallel.md) |
| Llama 3 405B, first token of 128,000 tokens, 8 to 32 H100s | Llama 3 paper | 5 | -21% | -23% | no | FP8 | [ideas_parallel](results/ideas_parallel.md) |
| **ratio** Striped over contiguous ring, training on 8 A100s | Striped Attention | 15 | +9 to +31% | +31% | no | BF16 | [ideas_parallel](results/ideas_parallel.md) |
| Peak memory of Llama 3.1 8B under FSDP, 8 and 128 H100s, **as shipped** | TorchTitan | 2 | | refused: 1.2 to 4.6 times too much | yes | FP32 state, BF16 | [models](studies/models.md) |
| The same with four edits of the step | TorchTitan | 2 | -20% | -21% | yes | FP32 state, BF16 | [models](studies/models.md) |
| Its speed, 8 and 128 GPUs | TorchTitan | 2 | -7% | -9% | no | BF16 | [models](studies/models.md) |
| Collectives on 4 A100s, four kinds, sizes held out of the fit | nccl-tests | 165 | 7 to 10%, by kind | | no | bytes | [simulator_crosscheck](results/simulator_crosscheck.md) |
| Ring all-reduce on GB200 NVL72, 2 to 64 GPUs, default latency | GB200 paper | 112 | **+141%** | | yes | bytes | [engine_fixes](results/engine_fixes.md) |
| The same with `accuracy.nvlink5_latency` | GB200 paper | 112 | 12% | 64% | no | bytes | [engine_fixes](results/engine_fixes.md) |
| Ring all-reduce on a DGX A100, 2 to 8 GPUs, 128 bytes, two protocols, default latency | an nccl-tests issue | 14 | +62% | **+158%** | yes | bytes | [comparison_error](results/comparison_error.md) |
| All-reduce on 2, 4 and 6 of eight H100s, 256 MiB to 8 GiB, ring asked for, default latency | a public benchmark | 18 | +31% | +36% | yes | bytes | [comparison_error](results/comparison_error.md) |
| The same on four of them, 1 KiB to 128 MiB, NCCL's own choice of algorithm | the same | 18 | +16% | +25% | yes | bytes | [comparison_error](results/comparison_error.md) |

## Model design

| What | Against | Points | Median | Worst | First | Format | Page |
|---|---|---:|---:|---:|---|---|---|
| **ratio** Decode of a 3:1 linear-attention hybrid over all-MLA, 512k and 1M tokens | Kimi Linear | 2 | +4% | +6% | in part | BF16 | [models](studies/models.md) |
| The all-MLA step that ratio stands on | Kimi Linear | 1 | | +89% | in part | BF16 | [models](studies/models.md) |
| **ratio** Prefill of the same | Kimi Linear | 2 | +41% | **+54%** | in part | BF16 | [models](studies/models.md) |
| **ratio** Muon's extra time over AdamW, 8 GPUs, whole layers a rank | NVIDIA Megatron | 1 | | **5.7 times too small** | yes | BF16 for MXFP8 | [models](studies/models.md) |
| The whole mixture-of-experts step of that run | NVIDIA Megatron | 1 | | -39% | yes | BF16 for MXFP8 | [models](studies/models.md) |

The two decode numbers agree partly through errors that cancel; the page says how. The hybrid's prompts are too fast because its linear-time kernels are 3 to 6 times dearer in the measurement.

## Other accelerators

| What | Against | Points | Median | Worst | First | Format | Page |
|---|---|---:|---:|---:|---|---|---|
| Whole forward passes on TPU v4, inputs Google does not publish set never to bind | SCALE-Sim's runs | 23 | -27% | -64% | yes | BF16 | [simulator_crosscheck](results/simulator_crosscheck.md) |
| The same on TPU v6e | SCALE-Sim's runs | 8 | -12% | -26% | yes | BF16 | [simulator_crosscheck](results/simulator_crosscheck.md) |
| TPU v1, operations a second of five applications, square layers | ISCA 2017 | 5 | +13% | **+125%** | yes | INT8 | [ideas_machine](results/ideas_machine.md) |
| Eyeriss, processing time of five AlexNet layers | JSSC 2017 | 5 | -5% | -11% | yes | 16-bit integers | [ideas_machine](results/ideas_machine.md) |
| Eyeriss, buffer traffic | JSSC 2017 | 5 | +6% | +43% | yes | 16-bit integers | [ideas_machine](results/ideas_machine.md) |
| Matrix-vector product on 120 to 600 squared cores of a WSE-2, with a nest | WaferLLM | 30 | 6% | -24% | in part | 16 bits | [ideas_machine](results/ideas_machine.md) |
| Llama 3 8B on the same, one user, decode | WaferLLM | 3 | 5% | -6% | in part | 16 bits | [ideas_machine](results/ideas_machine.md) |
| The same, a prompt of 4,096 | WaferLLM | 3 | **2.8 times too fast** | 3.6 times | yes | 16 bits | [ideas_machine](results/ideas_machine.md) |
| Matrix products of 1,024 rows and more on Wormhole n150, the preset with operands placed | Tenstorrent | 65 | 1.7 to 2.0 times too fast, by table | 3.3 times | yes | BF16, BFP8, BFP4 | [architecture](studies/architecture.md) |
| The same on Blackhole p150 | Tenstorrent | 66 | 1.2 to 1.4 times too fast, by table | 2.6 times | yes | BF16, BFP8, BFP4 | [architecture](studies/architecture.md) |
| Both, with three parts characterized on five of the runs | Tenstorrent | 131 | 101 within 10% | 0.58 to 1.28 of the time | no | BF16, BFP8, BFP4 | [architecture](studies/architecture.md) |
| One ResNet-50 layer on 4 to 32 chiplets | Simba | 8 | **2 to 25 times too fast** | 25 times | yes | INT8 | [architecture](studies/architecture.md) |
| **ratio** The best number of chiplets for a layer | Simba | 3 kinds of layer | 1 right | says 32, silicon 8 | yes | INT8 | [architecture](studies/architecture.md) |
| The same with the published synchronization time added | Simba | 8 | 0.4 to 1.5 of the measured time | | no | INT8 | [architecture](studies/architecture.md) |

## Our arrays, against RTL and other simulators

| What | Against | Points | Median | Worst | First | Format | Page |
|---|---|---:|---:|---:|---|---|---|
| Clocks of expert and dense products on one 64x64 and one 128x64 array | our RTL | 10 | -7% | -8.3% | yes | INT8 | [array_rtl](results/array_rtl.md) |
| Attention's value product with 1 to 6 sums a block, `sum_readback: counted` | our RTL | 12 | | 3.6% | no | BF16 timing | [sum_readback](results/sum_readback.md) |
| Array cycles, weight and input stationary | SCALE-Sim v3 | 36 | 0 | 0 | no | cycles | [simulator_crosscheck](results/simulator_crosscheck.md) |
| Array cycles, output stationary | SCALE-Sim v3 | 18 | | -86% to +40% | no | cycles | [simulator_crosscheck](results/simulator_crosscheck.md) |

## Circuits, memory, links and heat

| What | Against | Points | Median | Worst | First | Page |
|---|---|---:|---:|---:|---|---|
| **Area of our 45 nm array, INT8 and BF16 meshes together**: the engine's stored blocks | our own later slices: INT8 routed, BF16 from synthesis | 2 designs | **+117%** | +124% | no | [array_area](results/array_area.md) |
| BF16 multiply-add with its clock, energy, moved to 45 nm | FPnew, Intel and two IBM chips, 22 to 7 nm | 4 | 10% | -14% to +8% | no | [bf16_and_hbm_standby](results/bf16_and_hbm_standby.md) |
| The same | LNPU and TSUNAMI, 65 nm | 2 | | **6.2 and 7.0 times** | no | the same |
| The same | RedMulE, 22 nm, post-layout | 1 | | +61% | no | the same |
| **Energy of our BF16 multiply-add, with the glitches SPICE keeps in it (67%) in place of the 42% of our INT8 cell** | our SPICE | 2 runs of 8 clocks | | **-18%** | yes | [bf16_and_hbm_standby](results/bf16_and_hbm_standby.md) |
| HBM4 standby and refresh, against an idle HBM3E stack | three H200s, Olgun 2026 | 3 | **+69%** | +44 to +86% | no | the same |
| FP32 multiply-add, energy: 32 nm; 28 nm | Kaul 2012; FPMax | 2 | | -30%; +4% | yes | [ideas_circuits](results/ideas_circuits.md) |
| Their area | the same | 2 | | **-87%**; -47% | yes | [ideas_circuits](results/ideas_circuits.md) |
| The 32 nm unit at 1.2 V: clock; energy | Kaul 2012 | 1 | | -12%; -6% | yes | [ideas_circuits](results/ideas_circuits.md) |
| The same at 0.3 V, with our transistors' law; with its own | Kaul 2012 | 1 | | **47 times too fast**; +4% | yes | [ideas_circuits](results/ideas_circuits.md) |
| SRAM access time, 0.57 V over 1.2 V: slowest cell; typical cell | Qazi 2011 | 1 | | **+150%; -75%** | yes | [ideas_circuits](results/ideas_circuits.md) |
| SRAM energy, 0.81 V over 1.21 V | TCAS-I 2026 | 1 | | -5% | yes | [ideas_circuits](results/ideas_circuits.md) |
| SRAM access time, 256 Kb at 40 nm | TCAS-I 2026 | 1 | | +32% | yes | [ideas_circuits](results/ideas_circuits.md) |
| SRAM read energy, brought to 45 nm and 1 V | 18 published chips | 18 | x 0.84, geometric mean | a spread of x 2.2 | no | `python -m vlsr.ideas.library.study_circuits_sram` |
| The same with `accuracy.sram_bitline: drawn`, part of `accuracy: corrected` | the same | 18 | x 1.63 | a spread of x 2.25 | no | the same |
| SRAM read energy at 45 nm | CACTI 7 | 4 | 1.8 to 3.5 times | | no | [simulator_crosscheck](results/simulator_crosscheck.md) |
| 10 mm capacitively driven pair: rate; energy | Mensink 2010 | 4; 1 range | 2.5% | +23%; -21% | yes | [ideas_circuits](results/ideas_circuits.md) |
| Low-swing pulses; charge-recycling bus, energy a bit a mm | Park 2013; Wilson 2016 | 2 | | -18%; inside the range | yes | [ideas_circuits](results/ideas_circuits.md) |
| In-package link at 0.3 V: eye; energy of the interface | Lin 2016 | 1 | | +33%; **-90%** | yes | [ideas_circuits](results/ideas_circuits.md) |
| Hybrid bond: density; energy | Sinha 2020 | 1 | | +7%; **-92%** | yes | [ideas_circuits](results/ideas_circuits.md) |
| 10 Gb/s over 4 cm of interposer, energy | Dickson 2012 | 1 | | **-84%** | yes | [ideas_circuits](results/ideas_circuits.md) |
| Slow over typical delay of four library cells | the library | 4 | 0 | 1% | yes | [ideas_circuits](results/ideas_circuits.md) |
| SerDes energy against channel loss | published links, held out | 6 | 29% | 48% | no | [PHYSICS](PHYSICS.md) |
| Router, energy of a toggled bit | Piton | 1 range | | -18 to -58% | no | [PHYSICS](PHYSICS.md) |
| 16 nm: SRAM energy; multiply-add energy; router area | Simba's chip | 1 each | | -14%, -1%; **+106%; -64%** | yes | [architecture](studies/architecture.md) |
| TPU v1's measured power, our cells at 28 nm, no zeros in the data: total; idle; work | ISCA 2017 | 1 chip | | +24 to +34%; -27 to -32%; **x 2.5 to 2.8** | no | [tpu_v1_power](results/tpu_v1_power.md) |
| The same with half the activations zero, `accuracy.int8_zeros: half_relu`; its zeros are not published | ISCA 2017 | 1 chip | | -1 to -9%; -27 to -32%; x 1.5 to 1.6 | no | the same |
| Energy of an INT8 multiply-add with half zeros, over none | Keller 2022 | 1 ratio | | 0.54 to 0.77 for 0.63 | in part | the same |
| HBM energy, reads of zeros; writes | H200, Olgun 2026 | 1; 1 | | **-44%; -54%** | no | `python -m vlsr.ideas.library.study_circuits_hbm` |
| First token when the cache is loaded from host memory, Llama-3.1-8B, 10K to 100K tokens, vLLM; the link's rate is an input | vLLM blog, H100 | 10 | 11% too fast | -22% | yes | [memory_tiers](results/memory_tiers.md) |
| Prompts a second when every cache is loaded from host memory | the same | 1 | | -2% | yes | the same |
| Copies from host and from CXL memory to an H100, 4 MB and more; **ratio** of the two | Tang et al., NeurIPS workshop 2024 | 2; 1 | 1.7 to 1.9 times too fast; -6% | | in part | [memory_tiers](results/memory_tiers.md) |
| Seconds a token with the whole KV cache in host memory, Llama-3-8B, 10K to 400K tokens; the link's rate is an input | HeadInfer, RTX 4090 | 6 | 23% too fast | -41% | yes | [memory_tiers](results/memory_tiers.md) |
| Latency under load of LPDDR5X, DDR5, HBM2e, HBM3, from half to 80% of the peak rate; above 80%. Unloaded latency and peak are inputs | Mess benchmark | 25; 20 | 2%; 25% | +5%; **+93%** | yes | [memory_tiers](results/memory_tiers.md) |
| CXL memory, latency under load, from half the peak rate up; unloaded latency and peak are inputs | 3 devices, ASPLOS 2025 | 9 | 7% | +45% | yes | [memory_tiers](results/memory_tiers.md) |
| HBM read energy, random data, whole pages; the most rows its rules allow | H200, Olgun 2026 | 1; 1 | | -38%; -3% | no | `python -m vlsr.ideas.library.study_circuits_hbm` |
| HBM2 streams, share of the pins | DRAMsim3, Ramulator | 2 | +1% | | no | [simulator_crosscheck](results/simulator_crosscheck.md) |
| HBM2 random reads of 32 to 128 bytes | DRAMsim3, Ramulator | 3 | half the rate | | no | [simulator_crosscheck](results/simulator_crosscheck.md) |
| Temperature of two 50 W test dies, the workbench's solver | HotSpot | 2 | | 3 to 6 °C too hot | no | the Heat page of the workbench |
| Steady temperature of a block on a slab | exact series | 2 | | 0.4% | no | [simulator_crosscheck](results/simulator_crosscheck.md) |
| Cost of four small dies over one large one | AMD | 1 | | 0.586 for under 0.60 | yes | [architecture](studies/architecture.md) |

## Power of GPUs

| What | Against | Points | Median | Worst | First | Format | Page |
|---|---|---:|---:|---:|---|---|---|
| Decode, A100, constants from other runs | our runs | 6 | 5.8% | 7.6% | no | BF16 | [gpu_tiles](results/gpu_tiles.md) |
| Forward passes, A100; AdamW | our runs | 4; 4 | | +16%; **+39%** | no | BF16 | [simulator_crosscheck](results/simulator_crosscheck.md) |
| Decode, B300, the file registered before the run | our run | 8 | **42%** | 53% | yes | BF16 | [b300_launch_run](results/b300_launch_run.md) |
| The same, refitted on older runs | our run | 8 | -9.5% | -17% | no | BF16 | [gpu_timing_power](results/gpu_timing_power.md) |
| The same with random HBM data; with the 255 W idle that run read | a line through the same points, good to 8% | 8 | -12.4%; 2.9% | -17.3%; -4.2% | no | BF16 | [circuits](studies/circuits.md) |

The first four were scored on 21 December 2026, before HBM energy moved from the all-zero currents of its source to random data. That raises the energy of HBM on the H100, B200, B300 and MI300X. The runs are not in the public repository,
so the rows cannot be scored again here, except the B300's, whose measured power is on record as a line. By that line the refitted file was at -18.1% and -20.3% before.

## What the table says

- **Good to about 10%:** training passes and decode steps on the one GPU whose kernels were characterized, with the calibrated files named above and not with its bare preset; our arrays against their RTL; wires whose resistance and capacitance are known; heat.
- **Good for choosing, not for sizing:** which of two ways to divide a step, or of two GPUs under one serving stack, is faster. Absolute speeds of servers are 1.1 to 2 times too high.
- **Not to be used without a measured input of your own:** chiplets, meshes of cores and wafers (start-up, synchronization); whole interfaces, whose circuits beyond the wire are not drawn; training memory under a sharded optimizer;
  prompts of recurrent and linear-attention models; power of a server that is not full.

## A chip that waits: mended

At the same traffic the faster of two chips waits for its next batch. Until 27 December 2026 its wait was charged at the mean leakage during a step, in which the arrays are on part of the time, though these designs switch their arrays off in every pause. On `nw45_vlsr2` that was 31.6 W and not 27.8. It had the second design 1% above the first in energy at the same traffic; it is 1% below. Every such comparison leaned against the faster chip, by up to 4%. Speeds, and energies of a chip that never idles, did not change. `vlsr.same_traffic` is now the one place that works it out.

## A slower plan than there had to be: mended behind an option

The engine runs a product and the activation function after it as one kernel. That kernel is planned by the simpler of our two mappers, and on a chip that waits for its sums it is slower than running them apart. Until 27 December 2026 every chip of ours was priced so, and plain chips lost most: 8 to 15% of their speed when serving dense models with eleven arrays, 24 to 33% on a forward pass in training. Gains of chips with more ports came out too large: 1.36 and 1.60 where 1.29 and 1.44 hold.

`choices: {epilogue: faster}` prices both and keeps the faster ([training_ports.md](results/training_ports.md)). [fair_baseline.md](results/fair_baseline.md), [ports_by_node.md](results/ports_by_node.md) and [headline_everywhere.md](results/headline_everywhere.md) use it. **The published chips' own numbers, the app and every older page do not yet:** 305.6 and 261.0 tokens/s are with the slower plan.

## Wires at the die's edge: mended behind an option

Found December 27, 2026, by [two_sides.md](results/two_sides.md) and [split_by_node.md](results/split_by_node.md), and mended the same day: [edge_wires.md](results/edge_wires.md). `accuracy: {use: corrected, bus_edge: stacks}` turns it on. The default is still the old count, so stored results stand.

- **A 7 nm chip got the bus of the 45 nm die it was scaled from**: 45,280 wires where one side of its 14.2 mm has room for 22,180. The option counts on the die after it has shrunk. The published `nw7_vlsr_realistic` never waited for its bus and keeps its number.
- **Bus wires were counted along the whole side of the die.** They start under the memory stacks, 12.8 mm wide each, and out of the ends of their controllers. Two stacks that do not fit one side stand on two. Two stacks on one side of 29.0 mm have the count they had, so no published 45 nm chip moves; one stack there has 0.60 of it, and dies under 681 mm2 have up to twice.
- **A square of 29.0 mm does not fit a scanner's field**, 26 by 33 mm. `floorplan: {outline_mm: [26.0, 32.3]}` states a die that does, and an outline that does not fit is refused. Left out, the die is the square it was.
- **Not mended:** at 5 and 3 nm the engine has no wire of its own for the edge, so chips there are still held to none; the wire's length is still the chip file's, 7.25 mm, where the routing bound finds 14 to 18 on 840 mm2.
