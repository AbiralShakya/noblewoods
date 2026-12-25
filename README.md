# VLSR: Very-Large-Scale Roofline

**Change one thing, and see what it does to a whole step of a language model:** its time, its energy, and which part sets them. The thing can be a circuit, a chip, a number format or a model.

VLSR prices each operation of a forward or backward pass at every boundary its data crosses, and says where each number comes from. It is a roofline worked out operation by operation, for early decisions. It is not cycle-accurate.

## Does it predict what a change does?

On one A100, from runs we made: yes, within a few percent. On other people's A100 results: the direction yes, the size about as well as a plain roofline.

| Test, all on A100s | Changes | VLSR, median error | Worst | Compared with |
|---|---:|---:|---:|---|
| Training steps we measured, predicted first ([page](docs/results/a100_changes.md)) | 18 | 2% | 7% | counting operations: 24% and 83%, on the 12 that can be counted |
| Serving steps we measured, held out ([page](docs/results/a100_changes.md)) | 9 | 1% | 11% | |
| **Published by others, predicted blind** ([page](docs/results/a100_published.md)) | 18 answered of 30 | **47%**, 3 in the wrong direction | **6.8 times** | a plain roofline: 53% and 8.7 times, none wrong |
| **The same, a second set, after fixing what the first found** ([page](docs/results/a100_published_2.md)) | 17 answered of 30 | **25%**, none wrong | **1.9 times** | a plain roofline: 28% and 6.5 times, 1 wrong |

The second set was also easier: the plain roofline, which did not change, went from 53% to 28% on it. What VLSR adds shows when a model is split over GPUs, and when start-up and small kernels count. For another batch or prompt on one GPU, a plain roofline does as well.

An example of what an operation count does not show: Llama-3.2-1B has twice the parameters of Qwen3-0.6B, and one training pass takes the same time on an A100, 43.7 ms against 42.8. VLSR said 0.98 of the time, and counting operations 1.83. [Why](docs/results/a100_changes.md#why-two-models-of-different-size-take-the-same-time).

## Try it

```bash
# in a clone of this repository, Python 3.12 or newer
pip install ".[ui,mapping]"
vlsr doctor                   # checks the install
vlsr roofline qwen3_8b nw45_vlsr_realistic --batch 16     # one screen: 261 tokens/s on a 45 nm chip of ours, and what limits it
python repro/eager_step.py data/models/qwen3_0p6b --context 2048      # a training step on an A100, by kind of kernel
```

Change one thing and compare, in Python:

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

On Python 3.10 and 3.11 use `".[ui]"`: our own chips are then mapped with a simpler tiler, and their numbers differ. [Everything else VLSR does](docs/OVERVIEW.md): the other commands, the workbench, Docker, the bundled models, how to uninstall.

## What to rely on

| | Use it for | Evidence |
|---|---|---|
| **Checked** | a training step or a vLLM decode step on one A100, with the calibrated files; our 45 nm array against its RTL | within 8% for forward, backward and AdamW; 13 to 15% too fast for Muon; the array 2 to 8% too fast |
| **Rough** | which of two GPUs or two ways of splitting a model is faster; what a circuit is worth on a 45 nm chip of ours, which nobody has built | the direction is mostly right, the size often is not |
| **Experimental** | racks, optics, packaging, 7 nm and below, thermal limits, serving fleets | parts are checked, whole answers are not |
| **Do not use** without a measured input of your own | chiplets, meshes of cores, wafers; eager PyTorch decoding; memory of a sharded training run | chiplets up to 25 times too fast and a wafer 208 times; a change in eager decoding off by 6.8 times; memory 18 to 21% too low |

HBM read energy is up to 38% below an H200's, and we do not know why. [Every comparison we have made](docs/ERRORS.md), the bad ones included.

MIT License. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).
