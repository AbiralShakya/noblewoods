# Five strangers with a fresh clone (Dec 27, 2026)

**All five got an answer or a clear stop, and one answer was wrong without a sign of it: a study set to 64 chips gave the number of one.** That and the faults below are mended, except those listed at the end.

One agent played all five on a laptop without Docker, with a fresh clone of 80f97394, the README and what it links to. This finds what stops a person, not how long one takes. Minutes are the commands' own. Predictions, committed first: [next_stranger.md](../predictions/next_stranger.md). Install: 25 s on Python 3.12, 81 s on 3.14.

| Job | Done | Min | What stopped them | Now |
|---|---|---:|---|---|
| 1. Three attention layouts, a `config.json` of their own, two chips; one model imported in the app | yes; the import takes 4 s | 0.8 | `h100` is no name (it says which is) | as it was |
| | | | No row for 64 chips, and no word why | mended: the reason, and a split that works |
| 2. An SRAM of their own | yes, at the third try: numbers that are missing are named, and mm2 given as um2 is refused | 0.5 | nothing | |
| 3. A Verilog multiplier, no Docker | no | 0 | "needs Docker" before a look at the design, and nothing else to do | mended: with Yosys installed 65,536 operations are checked in 3 s; the error gives the command for numbers by hand |
| | | | A multiplier alone does not fit, and the message only asked for port names | mended |
| 4. A forward and a backward pass, 1 and 64 chips | one chip yes, 64 no | 0.5 | **`change(scale={"chips": 64}).run()` gave one chip's 42,723 tokens/s** | mended |
| | | | A changed split was shown as no change | mended |
| | | | `--phase forward` is refused by `vlsr rack` | mended: both names work everywhere |
| | | | In the app the chips below were compared generating while the page said backward pass | mended: it says so |
| | | | "The model needs 291 GB", then a button that said only "Qwen3-8B" | mended |
| | | | "tp: 64 chips > 32 attention heads", and nothing after it | mended: links that end at a priced row |
| 5. The app cold: what limits a chip, a change, what is left at 64 | yes: 39% weight loader, 35% sum ports; twice the ports is 1.20 times on one chip and 1.12 on 64 | 0.2 | "Weight loader" and "sum ports" explained only inside a row | mended: a line each under the sentence |
| | | | Nothing said where to change something | mended: a link |

`vlsr` alone said "the following arguments are required"; it now names five commands to begin with. Cut off, at 1440 and 1100 px alike: the notes on quality and on the proposed chip in the comparison, mended; in Circuits at 1100 px the name of the split in its menu, not mended. Light and dark were both looked at.

## What they got

**1. Fewer key-value heads pay on the H100 and hardly on our chip.** Decode, 16 users, 4,096 tokens, simulations; ours in INT8 with BF16 keys and values at the engine's 6.02 ns ([what that clock is worth](closed_loop.md)), the H100 in BF16. No chip of ours exists. `python repro/next_stranger/three_layouts.py`, half a minute.

| Key-value heads, of 32 | Our 45 nm chip, tokens/s | Attention, ms | H100, tokens/s | Attention, ms |
|---:|---:|---:|---:|---:|
| 32 | 227.8 | 52.3 | 1,241 | 10.0 |
| 8 | 433.1 | 20.5 | 3,108 | 2.56 |
| 1 | 456.4 | 18.9 | 5,499 | 0.39 |

From 8 heads to 1 is 1.05 times on ours: attention then waits for the ports of the SRAM at the arrays, which hold sums, not for keys and values. On the H100 it waits for the HBM all the way, and the step gains 1.77 times. Neither is settled by the errors we assume: 83 of 100 scenarios keep the order on ours at x1.04 and 93 on the H100 at x1.29, where 95 is clear. Quality is not in it. Other contexts and numbers of users were not run.

**2.** An invented macro with two ports and half of our energy: 1.28 times the speed on Qwen3-8B, 16 users, and the same energy for the same traffic. The ports do it, not the energy.

**4.** Qwen3-8B on H100s, one sequence of 4,096 tokens a chip, a copy on each:

| | One chip, ms (simulation) | 64 chips, ms (estimate) | tokens/s |
|---|---:|---:|---:|
| Forward | 95.9 | 95.9 | 2.73 million |
| Backward, network of `vlsr.study` (`nvl72`) | 341 | 461 | 0.57 million |
| Backward, default network of `vlsr rack` (`dgx_h100_nvswitch`) | 341 | 824 | 0.32 million |

**The network is worth 1.8 times here, and the study did not name its own.** It does now. An H100 is not sold with the first. The backward pass has not been compared with a measurement on this chip.

## Against the predictions

| | Predicted | Found |
|---|---|---|
| Job 1 | yes, two wrong turns, 15 minutes | yes, one wrong turn, under a minute of commands |
| Job 2 | stopped by units | **no: units are caught** |
| Job 3 | no layout, and it says what else to do | no layout, **and it did not say** |
| Job 4 | 64 chips unclear | **worse: a wrong number** |
| Job 5 | what is left at 64 not found without help | **found, two clicks** |
| Python 3.14 | a dependency has no wheel | **installs** |
| 1100 px | something cut off | three texts |

## Not mended

In files whose change would make stored results stale:

- `vlsr/workbench.py`, `_too_much`: the button "Qwen3-8B" should say that it changes the model, and training should be offered fewer sequences by that word, not "users".
- `vlsr/workbench.py`: the estimate prices a copy on each chip for 4 sequences of Qwen3-8B, forward; the engine then refuses it, 111.2 GB in 103.1. The row changes from a number to a refusal.
- `vlsr/rack.py`: "tp: 64 chips > 32 attention heads" could say "64 chips cannot share 32 attention heads". The app rewrites some of it; the commands do not.

Elsewhere:

- `vlsr.study` prices every chip on the network `nvl72`. Taking the chip's own would change published rows.
- One study call starts processes on three quarters of the cores. On a busy laptop two test files did little for eight minutes; `PYTHON_CPU_COUNT=2` (Python 3.13 and later) keeps it to one.
- A model too large for training on one chip, `work="train"`, lists formats to ask for in words that `vlsr.study` has no knob for.
- `run().sources` is a raw list, not a table.
- "Compare chips" has no training passes at all.
- Circuits at 1100 px: the menu "How the model is split" cuts off the split's name.
- The layout of a Verilog design was not run: no Docker here. SystemVerilog without the slang plug-in is read by Yosys' own reader, which knows less.
