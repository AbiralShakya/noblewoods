# Five people on clean installs, and two in the app (Dec 26, 2026)

One agent played all of them, each in a fresh Python 3.12 environment and a fresh clone, with the README and what it links to. It knew what each wanted and typed at once, so this finds what stops a person, not how long a person takes. Minutes are the commands' own on 16 cores, several at a time, without the minute each install took. Predictions, committed first: [five_users.md](../predictions/five_users.md), [five_users_memory.md](../predictions/five_users_memory.md).

| Job | Done | Min | What stopped them | Now |
|---|---|---:|---|---|
| 1. Their own BF16 and INT8 multiply-add in Verilog, to tokens/s and mJ | yes, both at the first try | 12 | The answer had ratios only; tokens/s and mJ were in a file asked for with `--save` | fixed |
| | | | Seven minutes of layout without a line | fixed on a terminal: a line a minute |
| 2. A chip with other SRAM ports and loader, against ours | yes, at the third file | 1.4 | `ports` is not a field, and no page said that ports are `regions` x `active_banks_per_region` | fixed: [a table of fields](../../examples/chips/README.md#change-the-arrays-the-ports-or-the-sram), linked from the README |
| | | | 848.9 of 840 mm2, and no word on what to give up | fixed |
| | | | `vlsr compare` ran 34 s before it said so | open |
| 3. An operation 20% faster, to 64 chips | yes, by data; by tensor there is no 64 | 1.2 | **`--faster 20` was taken for 20 times as fast** | fixed: it asks which |
| | | | "64 chips > 32 attention heads", and nothing after it | fixed: how far each split goes |
| | | | The command it suggested next was for another chip and another step | fixed |
| 4. A `config.json` we do not bundle, on three chips | yes, Qwen2.5-7B; that evening no for gpt-oss-20b, Phi-4, OLMo-2, Falcon-H1 and Granite 4 | 1.8 | Five of six families were refused, and no page listed the ones that work | fixed: [all five are read](five_families.md), and there is a list |
| | | | The three chips run in different formats, BF16 and INT8; only the first line of each report says so | open |
| 5. A forward and a backward pass on 72 chips | **worst: first answer at the ninth command** | 3.2 | **Memory of a backward pass counted twice: 237 GB where VLSR's own other count gives 149, so 4 sequences a chip were refused** | fixed |
| | | | By layers, with each chip's share simulated, a pass was refused for want of an `--optimizer` it does not use | fixed |
| | | | `vlsr follow` printed a table with empty rows, and exit code 0, when nothing fitted | fixed: a refusal, exit code 3 |
| | | | `--recompute`, a wrong `--topology`: messages in the program's own terms | fixed |
| | | | No page on it; `backward` in one command is `train_bwd` in the other | [page](../FOLLOW.md#4-a-forward-and-a-backward-pass-on-a-rack) written; two names: open |

**Job 5 again, clean install, after the fixes:** both passes priced at the third and fourth command, 0.7 minutes of commands. It found one more fault, of ours from that hour: a whole training step that did not fit ended with exit code 0. Fixed.

## What they got

Simulations, except the RTL and layout figures of job 1.

- **1.** A plain BF16 unit with three registers, laid out: 1.78 times our cell's period, 1.52 times its area, 1.83 times its energy. In the chip 5 arrays fit, not 8: Qwen3-8B generates 94.0 tokens/s at 464 mJ where ours gives 261.0 at 241. A plain INT8 unit costs 2.4% more energy a token at the same speed.
- **2.** Twice the ports, 16 rows, 8 MiB of shared SRAM: 410.0 tokens/s against 305.6, 1.34 times. 99, 94 and 82 of 100 assumed scenarios keep that order at x1.04, x1.10 and x1.22.
- **3.** Attention 20% faster, forward pass, Qwen3-8B, B200: 1.07 times on one chip and on 64 by data, 1.004 on 32 by tensor.
- **4.** Qwen2.5-7B, 16 users: the HBM binds on an A100 (1,533 tokens/s) and a B200 (5,938); the SRAM at the arrays on our 45 nm chip (310.5).
- **5.** Qwen3-8B on 72 B200s, 4 sequences each: forward 175 ms, backward 450 ms, 120 of it network.

## The predictions

Right: job 5 is the worst; period, area and speed of job 1; the direction and 1.34 of job 2; under 1.01 by tensor in job 3, though at 32 chips, since 64 do not exist; the three memory figures (150, 454 and 173 GB by hand; 149.0, 452.4 and 172.7). Wrong: the energy of the BF16 unit, 1.83 where at most 1.5 was predicted, because it glitches more; "nowhere" for job 1; backward over forward, 1.89 where 1.9 to 2.2 was predicted.

## The app, before its rebuilding

The app of the branch these runs started from, in Chrome, without the documents, Qwen4-35B-A3B. Seconds are waiting only.

| Question | Answered | Clicks | Wrong turns | Seconds | Where they got lost |
|---|---|---:|---:|---:|---|
| (a) Which of A100 and H100 is faster for my model, and why | **the wrong way round for one chip** | 4, and one line typed | 1 | 61 to the first number on the page, 75 for the two chips | Below |
| (b) This circuit 20% faster, on one chip and on 64 | **no** | 9 | 2 | 96 | Below |

(a)
- The table puts the H100 first, 2,149 tokens/s against 1,419. That is two H100s against one A100, in small grey text. A chip each, it is 1,075 against 1,419.
- Nothing says why one needs two: both hold 85.9 GB, but the H100's file states no link to a host, so its 41 GB table cannot go there.
- "Why" is the same words for both, the HBM's pin rate. The step in parts is a tab a chip, never side by side.
- The page opens on three chips nobody asked for, and is empty for a minute.

(b)
- "Follow a change" opens on attention and a B200, not on a circuit and the chip on the screen.
- 64 chips cannot be asked for: 8, 32 and 576 are fixed.
- With this model the rows for one chip, 32 and 576 are missing. The reason, 136.8 GB in 103.1, is behind "Scale, assumptions and sources".
- "20% faster" is a period of x 0.83; the slider goes in steps of 0.05, and it also starts with 30% less energy.
- The bar above says Decode and batch Peak; the answer is for a forward pass and one sequence.
- "Splitting a model" looks like the place for 64 chips, and stops at 16.

**After:** not measured yet.

## Open

Beside those in the table: `vlsr run --phase train` still counts saved activations and all their gradients together on one chip, and refuses with two totals in one message. `vlsr roofline` did too, and is fixed. The H100's missing host link was stated afterwards from its datasheet (PCIe 5.0 x16): at 16 users one H100 now runs the model, 823 tokens/s.
