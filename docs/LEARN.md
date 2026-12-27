# Learn it in half an hour

Ten questions, each answered by one command you run yourself. They go from a circuit to a rack. The [book](https://abiralshakya.github.io/noblewoods/) derives what is behind each one.

Install first, in a clone of this repository with Python 3.12 or newer: `pip install ".[ui,mapping]"`. The first command that needs a new plan takes the longest; most take 5 to 30 seconds.

"Our chip" is `nw45_vlsr_realistic`: 45 nm, eight arrays of 64 x 64 multipliers, two HBM4 stacks. It has not been built, and every number for it is modelled. [How far to trust them](CIRCUIT.md#4-how-far-to-trust-it).

## 1. Where does one token's energy go?

```bash
vlsr ui          # then open Circuits
```

![The first page of the Circuits tab: one token's energy and time, part by part](images/where_a_token_goes.png)

Each line is a count times an energy: 1.08 GB from HBM at 3.4 pJ a bit is 29 mJ. Of the 241 mJ, 68% is drawn whether or not anything moves. **So a faster chip is also a more efficient one: it stands by for less time.** Select a line to see the circuit behind it.

## 2. Which circuit is worth improving?

```bash
vlsr circuit
```

The most a perfect circuit in each place could save. The BF16 multiplier comes first, up to 31% of the energy when generating and 56% in a backward pass. SRAM is under 4%. Then try one:

```bash
vlsr circuit mac:bf16 --energy -30% --period x0.8
```

22% faster, and no more however fast the multiplier gets: the vector lane sets the clock from there. **A block is worth improving only until the next one is in the way.**

## 3. What does a second user cost?

```bash
vlsr roofline qwen3_8b nw45_vlsr_realistic --batch 1
vlsr roofline qwen3_8b nw45_vlsr_realistic --batch 16
```

One user: 64 tokens/s at 1.06 J each. Sixteen: 261 tokens/s at 0.24 J each. The weights are read once for all of them, so sharing them pays. But it is 4 times the speed and not 16, because each user's own history has to be read as well. The line `time-bound by` moves from the arrays to the SRAM beside them.

## 4. Taller arrays with the same multipliers: better or not?

```bash
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr_realistic_128 --batch 1,16
```

About a minute. For 16 users 15% faster, and still the verdict is not `clear`. The command draws 4,000 scenarios from the errors we assume and says what fraction of them keep the order: 94, 81 or 67 of 100, by how large an error each chip is given of its own. Nobody has built either chip, so nothing says which of the three is right. For one user it is `tied` at all of them. `clear` is 95 of 100 or more. It is not a 95% chance that the chip would win. **A difference smaller than what you know is not a result.** Every error and its source is in the table.

## 5. Can the same attention win on one chip and lose on another?

```bash
C=docs/results/arch_models/configs
vlsr roofline $C/gqa/config.json nvidia_a100_sxm4_80gb --batch 16 --context 32768
vlsr roofline $C/mla/config.json nvidia_a100_sxm4_80gb --batch 16 --context 32768
vlsr roofline $C/gqa/config.json nw45_vlsr_realistic --batch 16 --context 32768
vlsr roofline $C/mla/config.json nw45_vlsr_realistic --batch 16 --context 32768
```

Two models of the same size. Latent attention (`mla`) reads 18 GB a step from the A100's memory where grouped-query attention (`gqa`) reads 29, and does three times the arithmetic, 496 GFLOP against 160. (Its attention alone does four times. The rest of the two models is the same.)

| Tokens/s | grouped-query | latent |
|---|---:|---:|
| A100, short of memory bandwidth | 945 | **1,521** |
| our chip, short of arithmetic and of the SRAM that feeds it | **241** | 124 |

**No layer is efficient by itself. It is efficient on a chip.** The two cross at 17 operations for each byte the memory delivers.

Where does yours cross? Write it in PyTorch and count it, with no weights and no GPU ([guide](LAYER.md)):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
vlsr layer mla --against gqa               # the 17, and which chips lie on which side of it
```

## 6. Why does a model with twice the parameters train as fast?

```bash
python repro/eager_step.py data/models/qwen3_0p6b --context 2048
python repro/eager_step.py data/models/llama3_2_1b --context 2048
```

Qwen3-0.6B has half the parameters of Llama-3.2-1B, and a training step on an A100 is 137 ms against 143. PyTorch sends thousands of small kernels to the GPU one at a time, and Qwen has more of them. We measured the forward passes: 42.8 and 43.7 ms. [How](results/a100_changes.md#why-two-models-of-different-size-take-the-same-time).

## 7. What do eight chips give you?

```bash
vlsr rack qwen3_8b nw45_vlsr_realistic --gpus 8 --strategy tp --batch 16 --context 4096
```

5.3 times the speed of one, at 6 times the energy a token: 1.44 J against 0.24. A third of the step is waiting for the network, whose links and switches draw power whether they carry anything or not. This one is `model-only`: our network times were measured on up to 4 GPUs.

## 8. Where should the KV cache live when it no longer fits?

```bash
vlsr memory                      # Qwen3-8B on an A100: HBM, the server's DRAM, CXL memory, flash
```

At 32,768 tokens one user's cache is 36 layers x 2 x 1,024 values x 2 bytes x 32,768 = 4.8 GB, and generating one token reads all of it. HBM has room for 14 users beside the weights. For 16:

| The caches | Tokens/s | Longest pause |
|---|---:|---:|
| all in server memory, read over PCIe for every token | 5 | 3.1 s |
| 13 users run from HBM while the next one's cache loads | 286 | 0.58 s |
| the same, if the chip cannot load and compute at once | 145 | 0.97 s |

Loading 4.8 GB at 24.8 GB/s takes 195 ms, and a user waits for three such loads. **A cache in slow memory is fine to keep and too slow to read for every token.** CXL memory gives the same figures as the server's DRAM, because both arrive over the same PCIe link. We predicted two published systems first: loading under vLLM took 9 to 27% longer than we said, and reading the cache for every token 23 to 68% longer. [What was checked and what was not](results/memory_tiers.md).

## 9. How many requests can one GPU take before people notice?

```bash
vlsr traffic                     # Llama-3.1-8B on an A100, the lengths of real conversations, arriving at random
```

6.5 a second, if 99% of requests are to get their first token within 2 seconds and the rest at 10 a second or faster. At that rate the median token takes 32 ms and the slowest 1% take 100. **61% of what the slowest wait for is other people's prompts,** read by the same chip between their tokens. An average hides all of this.

That is the answer to trust least on this page. On one published server our first try was 63% too high; two faults were found and fixed, and it is still 17 to 24% too high there. A published search for the highest rate of a 33B model found 1.21 requests a second where we had predicted 0.85 to 1.38. [Every comparison](results/traffic.md).

## 10. What is left of a gain at the other end?

```bash
vlsr follow attention --faster 20% --chip nvidia_b200 --batch 4
```

Suppose somebody makes attention 20% faster. On one B200 a forward pass gets 1.07 times as fast, because attention is 39% of it. On 8 chips that split the model by tensor 1.03 is left, and on 32 it is 1.006: the network takes 90% of that step and did not get faster. Split by data, 576 chips keep all of the 1.07. **What a gain is worth depends on how the model is split.** Making the network twice as fast is worth 1.82x on those 32 chips and nothing on one.

And the energy? Almost none is saved, unless the chips have other work to go to. A chip that finishes sooner and then waits still pays for its leakage and its memory. That is why our second 45 nm chip, 42% faster than the first on Qwen4-35B-A3B, takes 15% less energy a token when both are always busy and only 1% less when both serve the same traffic:

```bash
vlsr compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr2 --batch 16
```

A circuit goes the same way: `vlsr follow mac:bf16 --period x0.8 --energy -30%`. [Guide](FOLLOW.md).

## Then put in your own

- **A circuit:** [CIRCUIT.md](CIRCUIT.md)
- **A layer, in PyTorch:** [LAYER.md](LAYER.md)
- **A memory:** its rate, latency and energy in a file, with `vlsr memory --tiers` ([page](results/memory_tiers.md))
- **A chip:** copy `examples/chips/nw45_vlsr_realistic.yaml`, change a line, and give its path in place of the name.
- **A model:** the path of its `config.json`, or its name on Hugging Face.
- **Anything else, in Python:** the example in the [README](../README.md#try-it).

[Every comparison with real hardware](ERRORS.md), the bad ones included.
