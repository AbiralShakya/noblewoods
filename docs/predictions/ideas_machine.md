# A machine somebody else designed: verbs, algebra, and what the tests should show

Written on 23 December 2026, 10:35 AM Pacific, before the code. The published values below were read first, and the hand calculations were made with them in view. What is a prediction is the engine's answer, since none of it runs today.
No constant here is chosen to fit a result it is tested on. Each comes from the source named beside it.

## What stops a user today

Five machines were written as plain inputs (`compute`, `memory`) and run on SmolLM2 135M before anything was added. All five gave a number. Most of the numbers are wrong without saying so.

| Machine | What the engine does with it |
|---|---|
| Mesh, 4,096 cores, 256 KiB each, no HBM | Every core reads every other core's SRAM at the sum of all local rates. No network, no distance |
| One 256 MiB buffer, 8 x 2,048-lane SIMD | A matrix product is FLOPs over peak. Each operand is read once in total: no registers, no re-reads |
| Output-stationary array beside a weight-stationary one | Every product goes to the unit written first. The other array is idle, and its area and leakage would be paid for nothing |
| SIMD on the HBM base die | The base die sees the same memories as the logic die. It gets no product, and its reads would cross the PHY |
| Reconfigurable dataflow machine | As the mesh. No way to say what is spatial |

Walls: one memory path for all units; `count x bandwidth` as the rate from anywhere to anywhere; the unit chosen by its order in the file; no loop nest on a unit that is not a systolic array; time as the slowest resource of an operation, which leaves out one-shot stages.

## The mechanism

A **nest** is data: a list of levels from the outside in. Each names a memory, the loops that run over what it holds, the loops spread in space below it, the tensors it keeps, and the network of the fan-out.

For a tensor $t$ kept at level $P$ and next at level $L$, with temporal loops $l_1 \dots l_n$ outside $L$ (outermost first, sizes $b_i$) and box $V_t(L)$ of $t$ held at $L$:

$$\text{moved}_t(L) = V_t(L) + \sum_{i=1}^{n} (b_i - 1)\prod_{j<i} b_j \cdot \big|V_t(\text{new}) \setminus V_t(\text{old})\big|_i$$

where step $i$ advances loop $i$ and resets every loop inside it. A loop $t$ does not depend on moves nothing if all loops inside it are also irrelevant to $t$. A sliding window moves only its new rows. $P$ reads the box spread over the fan-out once if the network multicasts, once a child if not.
A partial sum is written back every time and read again every time but the first: $\text{reads} = \text{writes} - \text{distinct}$.

**Checks, each an error and not a warning.** The loops cover every dimension. What a level keeps fits it, instance by instance. The spatial loops fit the instances. The unit exists and multiplies in the format. A tensor is kept somewhere. A dimension or level that does not exist is named.

**Time.** With $a$, $o$ the seconds to bring one tile in and out at a level, $n$ its iterations, $S$ the steady time and $\Lambda$ the latency of what is inside:

| How tiles overlap | Steady | Latency |
|---|---|---|
| `stream` (words cut through) | $\max(nS, na, no)$ | $\Lambda + \lambda$ |
| `tile` (double buffer) | $n\max(a, S, o)$ | $\Lambda + a + S + o - \max(a,S,o) + \lambda$ |
| `none` | $n(a + S + \Lambda + o + \lambda)$ | 0 |

The operation takes $S + \Lambda$ of the outermost level, and never less than any port's total bytes over its rate, which stays with the engine. The slowest-resource model is the first row with $\lambda = 0$.

**Networks.** On a line of $P$ stops, $B$ words, hop $h$, ramp $T_R$ each way ([Luczynski et al., HPDC 2024](https://arxiv.org/abs/2404.15888), Lemmas 4.1, 5.2, 5.4):
broadcast $B + hP + 2T_R$; chain reduce $B + (2T_R + 2)(P - 1)$; two-phase reduce $\max(2B, 2B - 2B/\sqrt P + P) + (2\sqrt P - 2)(2T_R + 1)$. A systolic array is the same line with no ramp and one add a hop. Energy and port load go by byte-hops.

## Verbs

| Verb | On | Books |
|---|---|---|
| `resize`, `add`, `remove` | a memory, unit or link of the machine | area, leakage, energy and latency from the process pack. A vendor's typed value is moved by the pack's ratio between the two sizes, so no change gives back the same bits |
| `place`, `bypass` | tensors and levels | a bypassed level has zero bytes of the tensor, and the next level out has what the inner one asks |
| `dataflow` | operations, by name | a nest, or a rule with the tile size left open |
| `split` | one operation over two units | FLOPs and written bytes add up to the original. A shared input is read by each part |

## Predictions

**TPU v1** ([Jouppi et al., ISCA 2017](https://arxiv.org/abs/1704.04760), Tables 1 and 3). 256 x 256 at 700 MHz, 34 GB/s of weights, tiles of 64 KiB, 256 clocks to shift one in. Layers taken as equal squares, weights over layers, since the shapes are not published.
Shares are of matrix time: the published rows with "non-matrix cycles" taken out.

| | TOPS, predicted | Published | Active / shift / stall, predicted | Published |
|---|---:|---:|---|---|
| MLP0 | 13.0 | 12.3 | 14.8 / 19.0 / 66.2 | 15.4 / 19.3 / 65.3 |
| MLP1 | 8.7 | 9.7 | 12.5 / 19.0 / 68.6 | 15.6 / 19.7 / 64.9 |
| LSTM0 | 4.0 | 3.7 | 4.7 / 19.0 / 76.3 | 10.0 / 19.2 / 70.8 |
| LSTM1 | 5.7 | 2.8 | 7.1 / 19.0 / 73.9 | 11.7 / 19.1 / 69.2 |
| CNN0 | 88 to 92 | 86.0 | 100 / 0 / 0 | 100 / 0 / 0 |

LSTM1 should miss by two: 40% of its matrix is empty in the paper and 13% in equal squares. CNN1 is not attempted: its answer is in layer shapes the paper does not give.

**Eyeriss, AlexNet** ([Chen et al., JSSC 2017](https://eems.mit.edu/wp-content/uploads/2016/11/eyeriss_jssc_2017.pdf), Tables III and V, Fig. 9 before compression). The published mapping goes in as a nest.

| | DRAM MB | Published | Buffer MB | Published | Processing ms | Published |
|---|---:|---:|---:|---:|---:|---:|
| CONV1 | 6.08 | 6.05 | 16 to 20 | 18.5 | 15.1 | 16.5 |
| CONV2 | 5.43 | 5.43 | 76 to 79 | 77.6 | 34.7 | 39.2 |
| CONV3 | 5.05 | 5.07 | 69 to 72 | **50.2** | 20.3 | 21.8 |
| CONV4 | 3.92 | 3.93 | 37 to 40 | 37.4 | 15.2 | 16.0 |
| CONV5 | 2.61 | 2.61 | 25 to 26 | 24.9 | 10.1 | 10.0 |

CONV3's buffer traffic should be 37% too high. Table III's mapping cannot give 50.2 MB by this count, and the other four layers can.

**A wafer** ([WaferLLM, OSDI 2025](https://arxiv.org/abs/2502.04563), Fig. 10 read from its vectors, Table 4). WSE-2, 1.1 GHz, 2 products of 16-bit values a clock (two 32-bit operands), 4 bytes a clock a link, $T_R = 2$.

| Matrix-vector product, clocks, on P x P cores | 120 | 240 | 360 | 480 | 600 |
|---|---:|---:|---:|---:|---:|
| 4K, chain reduce and broadcast (vendor's) | 1,504 | 1,858 | 2,602 | 3,413 | 4,234 |
| measured | 1,585 | 2,006 | 2,462 | 3,210 | 4,226 |
| 16K, chain | 10,429 | 4,163 | 3,622 | 4,024 | 4,618 |
| measured | 10,300 | 4,200 | 3,716 | 4,004 | 4,928 |
| 4K, two-phase reduce, no broadcast | 882 | 563 | 623 | 743 | 870 |
| measured | 1,049 | 741 | 663 | 774 | 918 |
| 16K, two-phase | 9,797 | 2,865 | 1,641 | 1,353 | 1,253 |
| measured | 10,000 | 3,087 | 1,812 | 1,469 | 1,426 |

Every one of the 30 points within 25%, the vendor's 15 within 10%, the two-phase ones low at every point.
Llama 3 8B, one user, whole decode step: 3,570, 3,010 and 2,560 tokens/s on 420, 540 and 660 squared, against 2,700, 2,502 and 2,243 published. Too fast by 10 to 40%, and slower with more cores, as measured.
The WSE-3 preset gives 219 times the published 1,800 tokens/s. With distances: 1,000 to 2,600.

**The arrays in this repository** ([array_rtl.md](../results/array_rtl.md)). The dense product as a nest: within 3% of the RTL's 16,700 and 8,604 clocks. Experts: 6 to 8% fast, since refresh is not in a nest. The value product with one sum, 64 rows: within 5% of 12,632.

**SCALE-Sim v3**, three dataflows on 32 x 32: compute clocks within 2%, SRAM accesses equal.

**Where the slowest resource fails.** On the wafer it gives the larger of compute and network. That loses up to 50% where the two are equal, and it cannot see a reduce at all. On a systolic array fed by a stream it loses under 3%.

**Resizing.** Twice the SRAM costs twice the leakage and area within 5%, and 1.2 to 1.5 times the energy of a bit, from longer wires.

## Added at 11:35 AM Pacific, before reading the bars: both inputs travel

The second idea, written from the documentation alone: a matrix-matrix product on the mesh, rows and columns spread over the cores, the inner dimension in as many turns as a side has cores. The output stays; at every turn one tile of each input arrives
(WaferLLM's MeshGEMM, Fig. 9, of which only the axis labels have been seen).

| Clocks, P x P cores | 180 | 360 | 540 | 720 |
|---|---:|---:|---:|---:|
| 2K | 155,000 | 39,000 | 17,000 | 13,000 |
| 4K | | 311,000 | 138,000 | 78,000 |
| 8K | | 2,285,000 | 1,106,000 | 622,000 |

These are compute with whole-numbered tiles; the transfers should hide behind it. Too fast by 10 to 40% on large tiles, and by up to 3 times on tiles of 3 to 6, where the fixed cost of a turn is most of it.
Table 3, prompts of 4,096 tokens on Llama 3 8B: 2 to 3 times too fast at 480 squared, 3 to 5 at 720, for the same reason.

One engine change it asks for: inputs that travel along x and along y use different wires. Today they share one lane.
