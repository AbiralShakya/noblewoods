# VLSR: Very-Large-Scale Roofline

[**Learn it in half an hour**](docs/LEARN.md) · [**The book**](https://abiralshakya.github.io/noblewoods/) · [**Follow a change to 576 chips**](docs/FOLLOW.md) · [**Put your circuit in**](docs/CIRCUIT.md) · [**Put your layer in**](docs/LAYER.md) · [**How wrong it is**](docs/ERRORS.md)

**VLSR says what a change to a chip or to a model does to tokens per second, energy and silicon, and which part of the machine sets the limit.** It prices every operation of a language model at every boundary its data crosses, from an SRAM port to 576 chips.

## What it found: two chips of the same area, up to 1.4 times apart

![A tile waits for its partial sums with 32 ports and not with 64; the speeds of three models on both chips](docs/images/partial_sums.svg)

Each multiplier of a matrix unit adds to a running sum that lives in SRAM. With 32 ports an array, moving those sums takes twice as long as multiplying, so in a dense layer the multipliers wait half of the time. Give a chip of eleven 64 x 64 arrays 64 ports each and nothing else, on the same 835 mm2 at 45 nm: 1.16 times the tokens per second on Qwen4-35B-A3B, 1.29 on Qwen3-8B, 1.44 on Muse Glimmer. If a sum may live only beside its array, as in the arrays we laid out, it is 1.16, 1.49 and 1.76.

**Taller arrays do the same, so this is not a gain over the best chip without the ports.** A column of 128 rows makes half as many sums. In our own review of 28 December 2026, eight arrays of 128 x 64 with no more ports for each multiplier were level with the chip with twice the ports: 1.04, 1.05 and 0.97 times its speed (simulations, on arrays at their corrected size). What holds is the rule: an array has to move its sums as fast as it makes them, by ports or by height.

At 7 and 5 nm the wires from the memory take over on a die with room for many arrays. There the ports save silicon: for the two dense models, half of the arrays do the same work, within 3%, on about half of the area.

```bash
python examples/partial_sums.py      # about five minutes: the equation by hand, then both chips
```

**Where it stops:** those speeds are for 16 users. The gain holds from 8 users on, at every context we ran; one user at 4,096 tokens gains 1 to 2%, and training a dense model gains next to nothing, since BF16 makes half as many sums ([why](docs/results/training_ports.md)). It fades when the tensors of a dense model are cut over many chips, 1.00 to 1.03 times at 64, and grows to 1.34 when experts are dealt out over them, and at the same traffic it saves next to no energy ([every case](docs/results/headline_everywhere.md)). Nobody has built these chips; the speeds are simulations, on open process kits and not a foundry's, and 5 nm is the weakest. [45 nm](docs/results/fair_baseline.md) · [7 and 5 nm](docs/results/ports_by_node.md) · [what we checked in RTL](docs/results/sum_ports.md) · [how wrong the simulator is](docs/ERRORS.md)

## What is your block worth?

**You designed one block of a chip. What does it do for a real language model?**

```text
$ vlsr circuit sram --energy x0.5            $ vlsr circuit mac:bf16 --energy -30% --period x0.8

                 speed    energy                              speed    energy   same traffic
  Generating      same    -0.71%               Generating   x 1.216    -10.6%          -2.6%
  Forward pass    same    -0.53%               Forward      x 1.224    -18.1%         -10.2%
  Backward pass   same    -0.55%               Backward     x 1.224    -17.5%         -10.9%
```

Have Verilog instead of a number? `vlsr circuit mac:bf16 --rtl fma.sv` checks it against exact results, lays it out in our cell with OpenROAD, and carries what it measured to tokens. Two public BF16 units take less energy an operation than ours and make the chip slower, because six or seven arrays then fit where ours fits eight ([guide](docs/CIRCUIT.md#3-or-give-the-verilog)). Our own BF16 block is itself drawn about twice as large as it needs to be ([why](docs/results/array_area.md)), so that count of arrays is on the low side for both.

On our 45 nm chip running Qwen3-8B, an SRAM that takes half the energy to read and write saves under one percent. The better multiplier runs 22% faster, and then the vector lane is in the way. It saves up to 18% of the energy if the chip always has other work, and up to 11% if both chips serve the same traffic, because a chip that finishes sooner and waits still leaks. `vlsr circuit` alone ranks every block by the most that any circuit in its place could save, so you can look before you spend a year on one. [Guide, and how far to trust it](docs/CIRCUIT.md).

[![One token of Qwen3-8B on our 45 nm chip, part by part: a count, an energy, how much that adds up to, and how far our number was from real hardware](docs/images/where_a_token_goes.png)](docs/LEARN.md)

*`vlsr ui`, Circuits: where one token's 241 mJ go. 68% is drawn whether or not anything moves.*

VLSR prices each operation of a forward or backward pass at every boundary its data crosses, and says where each number comes from. The thing you change can also be [a chip](examples/chips/README.md#change-the-arrays-the-ports-or-the-sram), a number format or [a model](docs/OVERVIEW.md#bundled-models). It is a roofline worked out operation by operation, for early decisions. It is not cycle-accurate, and our chip has not been built.

## Change the model or the machine, and see how far it carries

```python
import vlsr
base = vlsr.study("nw45_vlsr_realistic", "qwen4_35b_a3b", users=16)
new = base.change(chip={"local_sram.ports": 512})      # twice the ports of the SRAM that holds the partial sums
print(new.against(base)); print(new.why(base))
```

| Qwen4-35B-A3B, 16 users | Before | After | |
|---|---:|---:|---|
| One tile of a dense product | 32 clocks | 16 | 2.00x, then the multipliers are the limit |
| Dense products of a step | 12.3 ms | 6.7 | 1.82x |
| Experts | 20.1 ms | 20.1 | same: they wait for their weights |
| One chip | 305.6 tokens/s | 365.6 | 1.20x |
| 64 chips, experts spread over them | 12,709 tokens/s | 14,225 | 1.12x, an estimate |

`turns_at` finds where a gain turns round, `best` divides a fixed area, `replace` puts your own SRAM, cell, link or memory in place of ours: [docs/STUDY.md](docs/STUDY.md). The Circuits tab of `vlsr ui` does the same by hand.

**Beside the ports.** The chips at the top of this page are the best of 191 that fit 840 mm2. Infinite memory bandwidth would give the baseline 2%: [what_if.md](docs/results/what_if.md). At the slow corner of the library its circuits are laid out in, every speed here is lower and the ratios hold: [closed_loop.md](docs/results/closed_loop.md). These are simulations; nobody has built these chips.

## How it does against real hardware

Nobody has built our chip, so the tests are on a GPU. Does VLSR predict what a change does?

On one A100, from runs we made: yes, within a few percent. On other people's A100 results: the direction yes, the size about as well as a plain roofline.

| Test, all on A100s | Changes | VLSR, median error | Worst | Compared with |
|---|---:|---:|---:|---|
| Training steps we measured, predicted first ([page](docs/results/a100_changes.md)) | 18 | 2% | 7% | counting operations: 24% and 83%, on the 12 that can be counted |
| Serving steps we measured, held out ([page](docs/results/a100_changes.md)) | 9 | 1% | 11% | our own first attempt, before two constants were fitted on this GPU: 23% and 96% |
| **Published by others, predicted blind** ([page](docs/results/a100_published.md)) | 18 answered of 30 | **47%**, 3 in the wrong direction | **6.8 times** | a plain roofline: 53% and 8.7 times, none wrong |
| **The same, a second set, after fixing what the first found** ([page](docs/results/a100_published_2.md)) | 17 answered of 30 | **25%**, none wrong | **1.9 times** | a plain roofline: 28% and 6.5 times, 1 wrong |

The second set was also easier: the plain roofline, which did not change, went from 53% to 28% on it. Leaving out the changes that split a model over GPUs, the two are level over both sets, 1.33 times against 1.31. So for another batch or prompt on one GPU, use a plain roofline.

An example of what an operation count does not show: Llama-3.2-1B has twice the parameters of Qwen3-0.6B, and one training pass takes the same time on an A100, 43.7 ms against 42.8. VLSR said 0.98 of the time, and counting operations 1.83. [Why](docs/results/a100_changes.md#why-two-models-of-different-size-take-the-same-time).

## Try it

```bash
# in a clone of this repository, Python 3.12 or newer
pip install ".[ui,mapping]"
vlsr doctor                   # checks the install
vlsr ui                       # the app: where a token's time and energy go, part by part
vlsr circuit                  # what each block of a 45 nm chip of ours is worth, on Qwen3-8B
vlsr circuit sram --energy x0.5
vlsr bundle nw45_vlsr_realistic_128.qwen4_35b_a3b.b16     # one claim of ours with everything it rests on; --check FOLDER runs it again
vlsr follow attention --faster 20% --chip nvidia_b200     # a gain, followed to 8, 32 and 576 chips: what is left of it
vlsr rack qwen3_8b nvidia_h100_sxm --gpus 1,64 --batch 1 --strategy dp --phase backward     # one pass on 1 and 64 chips
vlsr traffic                  # requests arriving at random: the slowest 1%, and the most one GPU can take
vlsr memory                   # where the KV cache should live: HBM, server memory, CXL or flash
vlsr layer mla --against gqa  # two attention layers in PyTorch: which chips each one is for (needs torch)
vlsr roofline qwen3_8b nw45_vlsr_realistic --batch 16     # one screen: 261 tokens/s on a 45 nm chip of ours, and what limits it
python repro/eager_step.py data/models/qwen3_0p6b --context 2048      # a training step on an A100, by kind of kernel
```

Change anything else and compare, in Python:

```python
from vlsr.ideas import Idea, compare

def one_stack(chip):                       # the chip file as a dict, before it is compiled
    chip["memory"]["hbm"]["stacks"] = 1
    return chip

found = compare(Idea("one HBM stack in place of two", chip=one_stack), "qwen3_0p6b",
                "nw45_vlsr_realistic", phase="decode", batch=16, context=4096)
print(found)                               # time, energy and bytes at every boundary: before, after, ratio
found.save("one_stack")                    # index.html with both steps drawn, a CSV of every table, trace.json
```

On Python 3.10 and 3.11 use `".[ui]"`: our own chips are then mapped with a simpler tiler, and their numbers differ. Every answer then says so. The runs behind our main claims are in [bundles/](bundles/README.md), each with its inputs, its mapper and a check ([how](docs/BUNDLES.md)). [Everything else VLSR does](docs/OVERVIEW.md): the other commands, the workbench, Docker, the bundled models, how to uninstall.

## What to rely on

| | Use it for | Evidence |
|---|---|---|
| **Checked** | a training step or a vLLM decode step on one A100, with the calibrated files; our 45 nm array against its RTL | within 8% for forward, backward and AdamW; 13 to 15% too fast for Muon; the array 2 to 8% too fast |
| **Rough** | which of two GPUs or two ways of splitting a model is faster; what a circuit is worth on a 45 nm chip of ours, which nobody has built | the direction is mostly right, the size often is not |
| **Experimental** | racks, optics, packaging, 7 nm and below, thermal limits, serving fleets | parts are checked, whole answers are not |
| **Do not use** without a measured input of your own | chiplets, meshes of cores, wafers; eager PyTorch decoding; memory of a sharded training run | chiplets up to 25 times too fast and a wafer 19 times; a change in eager decoding off by 6.8 times; memory refused as shipped, or 18 to 21% too low after four edits by hand |

HBM energy is below an H200's by up to 38% for reads of random data, 44% for reads of zeros and 54% for writes, and we do not know why. HBM standby, a third of a token's energy on our chip, is 69% above an idle HBM3E stack, and nobody has published an HBM4 one: energy a token could be 12% less or 14% more. Our BF16 multiply-add is within 14% of four published chips and 6 to 7 times above two older ones, and probably 18% low: our own SPICE keeps more of its glitches than the engine charges ([page](docs/results/bf16_and_hbm_standby.md)). Our INT8 multiply-add takes 1.2 to 2.1 times what two NVIDIA chips spend on theirs. With it, and assuming that half of its data was zero, which Google does not say, its first TPU comes out at 37 to 40 W where 40 were measured: the arithmetic at least 1.5 times too high and idle a third too low. With no zeros it is 49 to 54 W ([page](docs/results/tpu_v1_power.md)). [Every comparison we have made](docs/ERRORS.md), the bad ones included.

MIT License. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).
