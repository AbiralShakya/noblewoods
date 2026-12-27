# The bus counted from the memory stacks (Dec 27, 2026)

**No published chip moves. Chips with one stack on a large die lose up to 15% of their speed, and small dies with two stacks gain up to 11% at 45 nm.** The engine counted the wires of the bus along the whole side of the die, and at 7 nm of a die four times too large. They start under the stacks.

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
<!-- end -->

- At 45 nm two stacks on one side of 29.0 mm have the 27,168 wires they had.
- `nw7_vlsr_realistic` goes from 45,280 wires to 44,370, since its two stacks need both sides. With one whole side of its own die, 22,180, it would still lose only 0.01 to 0.03%: its eight arrays do not wait for the bus.
- **The printed die in place of the square moves them by at most 0.05%.** So the square stays the default: it cannot be printed, and it costs these chips nothing. It costs a chip that waits for its bus 2 to 8%, below.
- Chips without `bus_cross_section` (`nw45_vlsr`, `nw7`, every 5 and 3 nm file) hold the bus to no edge at all, as before.

## Die sizes at 45 nm

<!-- table:sizes -->
<!-- end -->

Two stacks for Qwen4-35B-A3B, one for Qwen3-8B. The whole page is corrected: [die_size.md](die_size.md).

- **From 400 to 600 mm2 two stacks stand on two sides** and the wait for the edge is gone.
- **One stack on a large die is starved.** It brings in 16,200 wires whatever the die. At 840 mm2 the rebalanced chip loses 15%, and a second stack is now worth 24% and not 5%.
- **It turns round at 681 mm2,** where two stacks just fit one side of a square: 720 mm2 then has fewer wires than 600. A die 26.0 mm wide keeps one on each side.

## 7 and 5 nm

<!-- table:nodes -->
<!-- end -->
