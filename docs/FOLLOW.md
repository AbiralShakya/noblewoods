# What is left of a gain at the other end?

`vlsr follow` takes one change and follows it from the circuit to the clock, one chip and hundreds of chips. In the app: Circuits, Follow a change.

## 1. Where to look

```bash
vlsr follow --chip nvidia_b200 --batch 4
```

A forward pass of Qwen3-8B, 4 sequences of 4,096 tokens on each NVIDIA B200, or 4 in all where the model is split by tensor. How much faster the whole step gets if one part takes no time at all:

| Part | Share | 1 chip | 8, by tensor | 32, by tensor | 576, by data |
|---|---:|---:|---:|---:|---:|
| Feed-forward | 49% | 1.98x | 1.23x | 1.05x | 1.98x |
| Attention | 39% | 1.65x | 1.18x | 1.04x | 1.65x |
| Network | | none | 2.63x | 10.3x | none |
| The step | | 175.2 ms | 57.6 ms | 56.4 ms | 175.2 ms |

**Nothing done to a part can give more than its row.** Split by tensor, 32 chips are hardly faster than 8, and from there on only the network matters. Split by data, every chip runs its own sequences and the network does not touch a forward pass.

## 2. An assumed gain

```bash
vlsr follow attention --faster 20% --chip nvidia_b200 --batch 4
vlsr follow network --faster 2x --chip nvidia_b200 --batch 4
```

| | 1 chip | 8, by tensor | 32, by tensor |
|---|---:|---:|---:|
| Attention 1.2 times as fast | 1.07x | 1.03x | 1.006x |
| The network 2 times as fast | none | 1.45x | 1.82x |

The gain is yours to assume. The answer is what it would be worth, not how to get it. The operations do the same work, so nothing is saved but standing power, 1.2% on one chip here, and that only while the chip has other work to go to. **At the same traffic an assumed gain saves no energy at all.**

A part is `attention`, `recurrence`, `feed-forward`, `experts`, `norms and sums`, `embedding`, `optimizer`, `network`, or one operation by its name.

## 3. A circuit

```bash
vlsr follow mac:bf16 --period x0.8 --energy -30%
```

The chip is simulated again with the circuit in it. Our 45 nm chip, a forward pass of 4,096 tokens:

| | Before | After | Faster | Energy, never idle | Energy, same traffic |
|---|---:|---:|---:|---:|---:|
| Clock of the chip | 6.02 ns | 4.92 ns | 1.22x | | |
| One chip | 17.99 s | 14.70 s | 1.22x | -18.1% | -10.2% |
| 32 chips, by tensor | 586.8 ms | 484.0 ms | 1.21x | -17.5% | -2.2% |

**Half of the saving is a chip that finishes sooner.** It is real if the chip then has other work or sleeps. If both chips get the same work at the same times, the faster one waits with its leakage and memory standby on, and only the cheaper multiplications are left: 10.2%. In the rack the network's power, which nobody saves, makes it 2.2%.

A period 0.8 times as long would be 1.25x. The clock stops at 1.22x because the vector lane sets it from there. Circuits go into our own designs only: which block sets the clock of a published chip is not published. The blocks and values are those of [CIRCUIT.md](CIRCUIT.md).

## 4. A forward and a backward pass on a rack

`vlsr follow` says what a gain is worth; `vlsr rack` prices the passes themselves. There the passes are called `train_fwd`, `train_bwd` and `train` (both and the optimizer), and the split is `--strategy`.

```bash
vlsr rack qwen3_8b nvidia_b200 --gpus 72 --topology nvl72 --strategy dp --batch 4 --phase train_fwd
vlsr rack qwen3_8b nvidia_b200 --gpus 72 --topology nvl72 --strategy dp --batch 4 --phase train_bwd
vlsr rack qwen3_8b nvidia_b200 --gpus 72 --topology nvl72 --strategy dp --batch 4 --phase train --recompute layers --zero
```

Simulated, Qwen3-8B on 72 B200s, every chip with 4 sequences of 4,096 tokens of its own: forward 175 ms; backward 450 ms, 120 of them the exchange of the gradients; a whole step 777 ms with each layer computed twice and the optimizer's state spread over the chips.

- **By tensor (`tp`, the default) `--batch` is the whole rack's; for the others it is one chip's.** By tensor a model goes to as many chips as it has attention heads: 32 here.
- **Memory decides what runs.** 16 sequences a chip need 452 GB in the backward pass, and a B200 has 193. The count keeps weights in BF16 and gradients, master weights and moments in FP32. It is above what frameworks that shard the state need ([ERRORS.md](ERRORS.md)).
- No answer for a B200 in training has been compared with a measurement.

## The rest of the command

`--phase` generating, prompt, forward (default), backward or training. `--chips 8,72,576`. `--split tp,dp,pp,ep`: by tensor, data, layers or experts. By tensor Qwen3-8B stops at its 32 heads; 64 chips of it are split by data. The answer says how far a split goes. `--topology`: the network between the chips, as in `vlsr rack`. `--json` for the numbers.

The first question about a step simulates one chip, 5 seconds to a few minutes. That step is kept in `~/.cache/vlsr/follow` until a file it rests on changes, and every further question about it takes under a second.

## How far to trust it

- **One chip** is as good as VLSR is for that chip and step, and the last lines of the answer say what is known: [every comparison](ERRORS.md). The A100 preset prices a compiled training step; ordinary PyTorch takes two to three times as long.
- **Many chips** are modelled. Our network times were measured on up to 4 GPUs. A step is split ideally, and failures, slow machines, storage and data loading are not in it.
- **The parts add up**: the engine runs the operations of a step one after another, so the shares are shares of the time. A gain in one part never moves work to another.
