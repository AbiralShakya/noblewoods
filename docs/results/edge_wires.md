# The bus counted from the memory stacks (Dec 27, 2026)

**No published chip moves. At 45 nm a chip with one stack on a large die loses up to 15% of its speed, and small dies with two stacks gain up to 11%. At 7 nm the smallest die gains up to 1.54 times.** The engine counted the wires of the bus along the whole side of the die, and at 7 nm of a die four times too large. They start under the stacks.

16 users, decode, 4,096 tokens, INT8 weights, 25 C, the engine's published clock. Speeds are **simulations** by this engine, wire counts a routing **bound**, and no chip exists. Predictions, written first: [edge_wires.md](../predictions/edge_wires.md).
`python repro/edge_wires/run.py published`, `sizes`, `nodes`, then `tables`: about an hour on two workers of a busy laptop, and it resumes.

## The count

On a side of $S$ mm that carries $k$ stacks, wires start along

$$\min\left(S,\ 12.8\,k + 0.5\,(k-1) + 2d\right)\ \text{mm}, \qquad d = \frac{8 + \text{controllers of one stack, mm}^2}{12.8}$$

12.8 mm is an HBM4 stack (JESD270-4A), 8 mm2 its interface on this repository's floorplan, and $d$ the depth of the block it makes with its controllers: 2.24 mm at 45 nm, 0.79 at 7. Wires leave straight in through its width and sideways through its two ends, on half of the tracks: 937 a mm at 45 nm, 1,562 at 7. As few sides as hold the stacks carry them, two at most; a chip that needs a third is refused.
It gives the wires of the linear program in [two_sides.md](two_sides.md) within 0.2%, for the eight dies tested.

| | Turns it on | Left out |
|---|---|---|
| Counted from the stacks, on the die after it has shrunk | `accuracy: {use: corrected, bus_edge: stacks}` | the old count |
| Only the die mended, one whole side of it | `bus_edge: outline` | |
| A die of stated width and height | `floorplan: {outline_mm: [26.0, 32.3]}` | a square of its area |

**It is not the default and not in `corrected`,** because it moves stored results of chips with one stack or a small die by more than 1%. An outline is held to a scanner's field of 26 x 33 mm. At 7 nm it is the die's own and does not shrink. The memory stands on the sides of its width.

## The published chips

<!-- table:published -->

| 16 users, tokens/s | Model | As published | Counted from the stacks | 32.3 mm wide, 26.0 high | 26.0 wide, 32.3 high |
|---|---|---:|---:|---:|---:|
| nw45_vlsr_realistic | Qwen4-35B-A3B | 305.6 | the same | the same | the same |
| nw45_vlsr_realistic | Qwen3-8B | 261.0 | the same | the same | the same |
| nw45_vlsr_realistic_128 | Qwen4-35B-A3B | 351.2 | the same | - | - |
| nw45_vlsr_realistic_128 | Qwen3-8B | 326.7 | the same | - | - |
| nw45_vlsr2 | Qwen4-35B-A3B | 435.3 | the same | the same | 435.3 (+0.01%) |
| nw45_vlsr2 | Qwen3-8B | 378.1 | the same | 378.3 (+0.04%) | 378.3 (+0.04%) |
| nw7_vlsr_realistic | Qwen4-35B-A3B | 346.8 | the same | - | - |
| nw7_vlsr_realistic | Qwen3-8B | 296.9 | the same | - | - |

<!-- end -->

- At 45 nm two stacks on one side of 29.0 mm have the 27,168 wires they had.
- `nw7_vlsr_realistic` goes from 45,280 wires to 44,370, since its two stacks need both sides. With one whole side of its own die, 22,180, it would still lose only 0.01 to 0.03%: its eight arrays do not wait for the bus.
- **The printed die in place of the square moves them by at most 0.05%.** So the square stays the default: it cannot be printed, and it costs these chips nothing. It costs a chip that waits for its bus 2 to 8%, below.
- Chips without `bus_cross_section` (`nw45_vlsr`, `nw7`, every 5 and 3 nm file) hold the bus to no edge at all, as before.

## Die sizes at 45 nm

<!-- table:sizes -->

| Die, mm2 | Model | Plain: before, now | Rebalanced: before, now | Waits for the edge, before, now | Rebalanced, 26.0 mm wide |
|---:|---|---:|---:|---:|---:|
| 210 | Qwen4-35B-A3B | 80.3, 80.3 | 79.9, 79.9 | 0%, 0% | - |
| 300 | Qwen4-35B-A3B | 119.5, 119.5 | 158.0, 158.0 | 0%, 0% | - |
| 400 | Qwen4-35B-A3B | 158.8, 158.8 | 274.2, 281.7 | 37%, 0% | - |
| 500 | Qwen4-35B-A3B | 196.4, 196.4 | 340.2, 364.3 | 42%, 0% | - |
| 600 | Qwen4-35B-A3B | 266.2, 266.2 | 383.1, 424.9 | 43%, 0% | - |
| 720 | Qwen4-35B-A3B | 305.7, 305.7 | 437.8, 437.8 | 45%, 45% | 484.0 |
| 840 | Qwen4-35B-A3B | 369.8, 369.8 | 492.9, 492.9 | 48%, 48% | 531.2 |
| 210 | Qwen3-8B | 68.4, 68.4 | 105.8, 105.8 | 0%, 0% | - |
| 300 | Qwen3-8B | 100.5, 100.5 | 153.9, 153.9 | 0%, 0% | - |
| 400 | Qwen3-8B | 162.3, 162.3 | 204.3, 204.1 | 0%, 0% | - |
| 500 | Qwen3-8B | 191.9, 191.8 | 246.5, 245.7 | 0%, 0% | - |
| 600 | Qwen3-8B | 217.6, 217.1 | 320.7, 300.8 | 0%, 42% | - |
| 720 | Qwen3-8B | 270.3, 268.0 | 376.1, 334.2 | 0%, 45% | - |
| 840 | Qwen3-8B | 300.0, 296.2 | 395.3, 334.5 | 0%, 48% | - |

<!-- end -->

Two stacks for Qwen4-35B-A3B, one for Qwen3-8B. The whole page is corrected: [die_size.md](die_size.md).

- **From 400 to 600 mm2 two stacks stand on two sides** and the wait for the edge is gone.
- **One stack on a large die is starved.** It brings in 16,200 wires whatever the die. At 840 mm2 the rebalanced chip loses 15%, and a second stack is now worth 24% and not 5%.
- **It turns round at 681 mm2,** where two stacks just fit one side of a square: 720 mm2 then has fewer wires than 600. A die 26.0 mm wide keeps one on each side.

## 7 and 5 nm

<!-- table:nodes -->

| Model | Node, die mm2 | Best plain: arrays, tokens/s | Best rebalanced | Ratio | Ratio before | Plain waits for | Rebalanced waits for |
|---|---|---:|---:|---:|---:|---|---|
| Qwen4-35B-A3B | 7 nm, 202 | 28, 757 | 23, 858 | 1.13 | 1.09 | the bus 41%, sums at the local SRAM 24% | the bus 53%, loading and multiplying 26% |
| Qwen4-35B-A3B | 5 nm, 202 | 32, 1177 | 32, 1343 | 1.14 | 1.08 | the bus 38%, sums at the local SRAM 26% | the bus 46%, vector lanes 18% |
| Qwen4-35B-A3B | 7 nm, 400 | 40, 784 | 32, 871 | 1.11 | 1.09 | the bus 53%, vector lanes 20% | the bus 53%, loading and multiplying 20% |
| Qwen4-35B-A3B | 7 nm, 840 | 32, 778 | 32, 871 | 1.12 | 1.12 | the bus 42%, vector lanes 24% | the bus 53%, loading and multiplying 20% |
| Qwen3-8B | 7 nm, 202 | 28, 710 | 23, 872 | 1.23 | 1.12 | sums at the local SRAM 99%, vector lanes 1% | loading and multiplying 51%, the bus 48% |
| Qwen3-8B | 5 nm, 202 | 64, 1503 | 64, 1693 | 1.13 | 1.06 | the bus 53%, sums at the local SRAM 44% | the bus 96%, shared SRAM 3% |
| Qwen3-8B | 7 nm, 400 | 48, 899 | 32, 1080 | 1.20 | 1.17 | the bus 54%, sums at the local SRAM 44% | the bus 52%, loading and multiplying 47% |
| Qwen3-8B | 7 nm, 840 | 64, 1066 | 64, 1145 | 1.07 | 1.08 | the bus 54%, sums at the local SRAM 43% | the bus 95%, shared SRAM 3% |
| Muse Glimmer 30B | 7 nm, 202 | 28, 296 | 23, 431 | 1.45 | 1.25 | sums at the local SRAM 96%, vector lanes 2% | loading and multiplying 80%, sums at the local SRAM 18% |
| Muse Glimmer 30B | 5 nm, 202 | 64, 777 | 64, 857 | 1.10 | 1.12 | sums at the local SRAM 61%, the bus 37% | the bus 97%, vector lanes 2% |
| Muse Glimmer 30B | 7 nm, 400 | 56, 493 | 48, 570 | 1.16 | 1.13 | sums at the local SRAM 89%, the bus 9% | the bus 82%, sums at the local SRAM 12% |
| Muse Glimmer 30B | 7 nm, 840 | 64, 554 | 64, 585 | 1.06 | 1.06 | sums at the local SRAM 56%, the bus 41% | the bus 97%, vector lanes 2% |

<!-- end -->

"Before" is one whole side of the die. 5 nm is 7 nm's wire and count with ASAP5's area and an assumed period, from outside the engine. The whole page is corrected: [split_by_node.md](split_by_node.md).

- **Two stacks feed every 7 nm die alike,** 1.68 to 1.70 TB/s. So 202, 400 and 840 mm2 give the same chip but for the arrays that fit: 858, 871 and 871 tokens/s on Qwen4-35B-A3B.
- On 202 mm2 the dense models no longer wait for the bus most, and the split is worth what it is at 45 nm on Muse Glimmer and more than it was on Qwen3-8B.

## Where it turns round

- **More stacks.** Each brings 17.3 mm of edge at 45 nm and 14.4 at 7, until a side is full. Four on 840 mm2 give twice the wires.
- **A chip that loads slowly** hardly asks for them: with 8 rows a clock at 45 nm the count moves no chip by more than 1.3%.

## Against the predictions

| | Predicted | Found |
|---|---|---|
| Published 45 nm chips | none moves | none, to the last digit |
| nw7_vlsr_realistic | 0 to -0.5% | -0.0003% at most |
| The same with one whole side of its own die | -1 to -6%, 0 to -2% | -0.01%, -0.03%. **Miss:** I took a plain chip's wait at 12 arrays for its wait at 8 |
| The printed die | 0 to +0.5%, vlsr2 to +2% | +0.00 to +0.04% |
| Rebalanced at 210, 300, 400, 500, 600 | 79 to 81, 158 to 160, 280 to 284, 355 to 375, 410 to 430 | 79.9, 158.0, 281.7, 364.3, 424.9 |
| 720 and 840, square; 26.0 wide | the same; 465 to 485, 531 | the same; 484.0, 531.2 |
| Experts wait for the edge at 600 | some or all | **none, miss** |
| Qwen3-8B with one stack | at most 2% down | **15% down at 840, 11% at 720, 6% at 600: miss.** I had the bus free there because it was free with 1.7 times the wires |
| Best size for each mm2 | 400 to 500 | 500 |
| 7 nm, 202 mm2 | the rows with two sides | the same to 0.1%; 23 arrays, not run before, give 858 on Qwen4-35B-A3B |
| 7 nm, 400: Qwen4-35B-A3B | 720 to 790, 855 to 870 | 784, 871, just over |
| Qwen3-8B; Muse Glimmer | 820 to 900, 1,020 to 1,120; 418 to 435, 530 to 565 | 899, 1,080; **493, 570: miss** |
| 7 nm, 840 | -1 to -4% | **-0.3 to -0.7%, miss:** run at 26.0 wide, where two sides give 0.99 of the old count and not 0.95 |

## Not shown

- A layout, vias or the detours sideways. The two ends of the block use half of the sideways metals beside it, and at 45 nm one of those carries power.
- The wire's length, still the chip file's 7.25 mm or a quarter of the side. The routing bound has 14 to 18 mm on 840 mm2, 3 to 5% more energy a token ([two_sides.md](two_sides.md)).
- An edge at 5 and 3 nm in the engine itself: there is no wire for it. The drawings of the app still show a square.
- The engine's own package outline takes 14.2 mm a stack where the count takes JEDEC's 12.8. By 14.2 two stacks fit one side only from 835 mm2 on, and the square of 720 would have two sides too.
