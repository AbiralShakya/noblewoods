# What the simulator adds for a whole step, over a spreadsheet

27 December 2026 (UTC). The spreadsheet gives analytical estimates and the engine gives simulations; only the RTL clocks are independent of both. No chip exists. The spreadsheet and its answers were committed before the engine ran: [prediction](../predictions/what_vlsr_adds.md).

**For choosing a split, almost nothing. The spreadsheet calls 93% of 1,956 changes in the engine's direction and 17 in the opposite one. The engine's own two mappers agree with each other no more often: 89%, with 14 opposite.**

**The size of a gain is another matter.** For the best split D on Qwen4-35B-A3B at 16 users the spreadsheet says 1.81 times, the engine 1.61. Three lines of arithmetic bring the spreadsheet to 1.59. The main one is a design assumption that nobody has checked: HBM read requests take a fifth of the controller bus.

## The spreadsheet

[step_sheet.py](../../repro/what_vlsr_adds/step_sheet.py), one file. An operation takes the slowest of its tokens, loader, sum ports, wait for a sum, bus, HBM, shared SRAM or lanes. Refresh that the stream buffer does not cover is added, and the fill of the array once. The step is the sum over operations. It searches no plan. It reads the compiled chip file and the model's list of operations, and no time from the engine.

## How far apart

69 chips: every split of `repro/fixed_area`, and 24 changes of HBM, bus, lanes and buffers on the baseline A and on D. Four models; 1, 16 and 64 users, and a prompt of 4,096 tokens. A change under 3% counts as "the same".

| | Changes | Same direction | Opposite | Energy, same direction |
|---|---:|---:|---:|---:|
| Decode, analytic mapper | 810 | 778 (96%) | 3 | 761 |
| Decode, AccelForge | 810 | 712 (88%) | 14 | 695 |
| Prompts, analytic mapper | 270 | 268 (99%) | 0 | 262 |
| Prompts, AccelForge, Qwen4-35B-A3B only | 66 | 58 (88%) | 0 | 57 |
| **All** | **1,956** | **1,816 (93%)** | **17** | **1,775 (91%)** |
| of these, Qwen3.5-2B, never seen before | 476 | 435 (91%) | 4 | 436 |
| *Analytic mapper against AccelForge* | *876* | *784 (89%)* | *14* | |

- In 123 of the 140 lost directions one side says "the same".
- **Level:** the spreadsheet is 12% too fast at the median, 11% at 16 and 64 users and 23% at one user. Eight in ten points lie between 2 and 27%.
- **Energy** is 23 to 35% too low a token on A. Its directions hold.

**The choice.** Take the spreadsheet's best split and price it with the engine:

- **Analytic mapper:** within 1% of the engine's best at 11 of 12 decode points. The exception is Qwen3-8B at 16 users, 10% behind, where the spreadsheet has two splits level.
- **AccelForge:** within 3% at 9 of 13 points, and 4 to 9% behind at the rest: Qwen3-8B and Qwen3.5-2B at 16 and 64 users.
- At none of those 13 points does the analytic mapper choose better for AccelForge than the spreadsheet does.

**D against A,** times as fast:

| | Frozen spreadsheet | Second version | Engine, analytic | Engine, AccelForge |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, 1 user | 1.51 | 1.27 | 1.30 | 1.29 |
| **Qwen4-35B-A3B, 16** | **1.81** | **1.59** | **1.62** | **1.61** |
| Qwen4-35B-A3B, 64 | 1.90 | 1.69 | 1.74 | 1.74 |
| Qwen3-8B, 16 | 1.91 | 1.81 | 1.81 | 1.52 |
| Muse Glimmer, 16 | 1.94 | 1.94 | 1.96 | 1.56 |
| Qwen3.5-2B, 16 | 2.00 | 1.95 | 1.96 | 1.46 |

**Changes of bus, HBM, buffer and lanes on D,** Qwen4-35B-A3B, 16 users:

| | Frozen spreadsheet | Engine, both mappers |
|---|---:|---:|
| Half the bus | 0.68 | 0.67 |
| 1.5 times the bus | 1.09 | **1.17** |
| 512 KiB of stream buffer | 1.03 | 1.03 |
| Three HBM stacks | 1.02 | 1.02 |
| 1.5 times the lanes, not 2.5 | 0.92 | 0.92 |
| 8 rows loaded, not 16 | 0.79 | **0.87** |
| Half the ports | 0.75 | 0.78, 0.79 |

## Which operations, and who is right

| Where they part | Size | Who is right |
|---|---|---|
| **Experts on D.** The engine sends an 8-byte request for each 32 bytes read, over the wires of the data. The spreadsheet gives those wires to data alone | 2.75 of the 5.8 ms between them at 16 users (analytic) | **Nobody knows.** The repository's RTL gives the bus to data; it does not model requests. With one 8-byte request for each 256 bytes the engine itself gives D 526.7 tokens/s, not 485.7, and A the same 300.5 |
| **Mixing of the residual streams.** Products with 1 to 4 output blocks: the engine leaves arrays idle, the spreadsheet splits the sum between arrays | with the norms below, 1.4 of the 1.9 ms on A at one user, 2.0 ms on D at 16 | **Nobody knows.** Splitting needs one more addition across arrays, which is not in any RTL here |
| **Norms.** The engine's running sum on a lane waits 5 clocks a step | in the row above | **Nobody knows** |
| **Dense products, analytic mapper.** It reads activations from the local SRAM's ports for every tile | 7 to 13% of a product | **The spreadsheet, for the array built in RTL,** whose activations come from elsewhere. Reading them once a turn costs 2.3% in RTL ([full_rate.md](full_rate.md)) |
| **Dense products, AccelForge, Qwen3-8B, Qwen3.5-2B and Muse Glimmer on A.** It keeps sums in the shared SRAM, which has twice the ports | Qwen3-8B, 16 users: 10 ms of 61 | **Nobody knows.** No RTL keeps sums there. It is why D gains 1.5 with AccelForge and 1.8 to 2.0 without |
| **Attention with one sum a block, AccelForge.** One head at a time waits for its sums. The spreadsheet lets all heads take turns | tall array, Qwen3-8B: 147 against 360 tokens/s | **The engine, for that plan:** RTL clocks in its step give 142.5 ([attention_rtl.md](attention_rtl.md)). RTL also confirms that heads in turn remove the wait, if their scores fit. The analytic mapper says 322 |

Clocks of one array, Qwen4-35B-A3B, 16 users, error against RTL ([array_rtl.md](array_rtl.md), [fixed_area.md](fixed_area.md)):

| | RTL | Spreadsheet | Engine, analytic | Engine, AccelForge |
|---|---:|---:|---:|---:|
| Four expert products, 64 rows | 84,765 | -0.8 to -2.2% | -1.1 to -2.4% | the same |
| Four expert products, 128 rows | 85,134 | -0.8 to -2.8% | -1.1 to -3.0% | the same |
| Dense, 64 rows | 16,700 | -1.1% | +7.2% | -1.9% |
| Dense, 64 rows, twice the ports | 8,460 | -1.7% | +5.8% | -1.6% |
| Dense, 128 rows | 8,604 | -2.6% | +12.9% | -2.5% |

**Ramulator replay** ([hbm_replay.md](hbm_replay.md)): refresh costs experts 9% on A and 11 to 15% on D. The spreadsheet has 6 and 11%, the engine 6 and 8%. The replay took its bus rate from the engine, so it says nothing about requests.
**Published measurements:** none in this repository is of such a chip, so none can decide between the two.

## The second version, fitted after the fact

[step_sheet_fitted.py](../../repro/what_vlsr_adds/step_sheet_fitted.py) adds three lines, chosen after seeing the gaps on A and D: requests on the bus, whole output blocks, running sums that wait. It is no test of anything; it shows how little is missing.

| | Median level | Analytic: same direction, opposite | AccelForge: same direction, opposite |
|---|---:|---:|---:|
| Frozen | 12% fast | 1,046 of 1,080, 3 | 770 of 876, 14 |
| Fitted | 5% fast | 1,066 of 1,080, 0 | 779 of 876, 14 |

With AccelForge the three lines hardly help. What is left there is the choice of plan: which SRAM holds the sums, and which heads take turns.

## What it means for the split of 840 mm2

- **Multipliers against ports against loader against lanes: use the spreadsheet.** It takes ten seconds for all 1,104 points, and each answer names its term.
- **What the engine adds is a list of plans and small charges.** One of them moves D's gain on the hybrid model from 1.75 to 1.62: requests on the data wires. **Decide that in the controller's design before giving more area to the loader.** Request wires of their own, or one request for each 256-byte stripe, are worth 8% to D and nothing to A.
- **No figure for D on the dense models is firmer than the gap between the two mappers,** 1.5 to 1.8 on Qwen3-8B at 16 users.

## Against the prediction

- **Right:** level at 16 and 64 users; opposite directions under 3%; experts about half of D's gap; dense products on Qwen3-8B with AccelForge; half the bus, the buffer, three stacks; the choice at 11 of 12 points (10 predicted); energy 20 to 30% low, but 35% on Qwen4-35B-A3B at one user; within 4% of the RTL.
- **Too modest:** 96% of directions on the analytic mapper, not 90 to 95%; 88% on prompts with AccelForge, not 70 to 80%.
- **Miss:** D's gain on Qwen3.5-2B, 1.7 to 1.85 predicted. It is 1.96 with one mapper and 1.46 with the other.
- **Miss:** 1.5 times the bus on D, 1.10 to 1.15 predicted, 1.17 found.
- **Miss:** the level at one user, 25 to 35% predicted. It is 35 to 40% on Qwen4-35B-A3B and 6 to 34% on the others.
- **Miss:** the opposite directions. I expected eleven arrays and tall arrays at one user. Those are 4 of the 17; most are chips with one or two sums a block.
- **My mistake:** the prediction says the recurrent state itself parts by 15%. The 6.95 ms I had read includes the convolution. The state is within 1.5%; the convolution takes 2.3 times as long in the engine, and I have not explained it.

## Limits

- **Agreement is not proof.** The same people wrote the equation, the engine and the RTL. Both sides share the clock, the operation list and most rules.
- For three of the four models I had seen the engine's figures for most splits before I wrote the spreadsheet. The prediction lists what I knew.
- Many of the 69 chips are close relatives, so 1,956 is not a count of independent tests.
- **Area is not tested.** The spreadsheet does not say whether a chip fits; the areas are the engine's.
- Serving traffic, heat, training and several chips are not covered.
- One HBM stack cannot hold Qwen4-35B-A3B: 16 points have no answer. Prompts of the three other models were not run with AccelForge.

## Again

```bash
python repro/what_vlsr_adds/sheet_or_engine.py sheet      # ten seconds on 16 cores
python repro/what_vlsr_adds/sheet_or_engine.py engine     # every point: about twenty minutes on 16 cores
python repro/what_vlsr_adds/sheet_or_engine.py score      # the tables; score fitted for the second version
python repro/what_vlsr_adds/sheet_or_engine.py requests   # the control on the bus, half a minute
```
