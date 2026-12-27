# Twice the sum ports at 7 and at 5 nm (Dec 27, 2026, before any run)

At 45 nm the best plain chip on its die gains 1.16 (Qwen4-35B-A3B), 1.36 (Qwen3-8B) and 1.60 (Muse Glimmer) times from 64 partial-sum ports an array in place of 32, at 16 users ([fair_baseline.md](../results/fair_baseline.md)). The same change, and nothing else, at 7 nm on 202 and 840 mm2 and at 5 nm on 202 mm2; two HBM4 stacks; wires counted from the stacks.

**Seen before this was written:** the split of [split_by_node.md](../results/split_by_node.md), in which ports, loader and lanes change together; not the ports alone.

Smaller nodes fit more arrays behind the same two stacks. The bus term of a tile, 4,096 A over B, grows with the arrays and the sums' term does not. So the ports should be worth less, and least on the large die.

| Times as fast, 16 users | Qwen4-35B-A3B | Qwen3-8B | Muse Glimmer |
|---|---:|---:|---:|
| 7 nm, 202 mm2 | 1.04 to 1.10 | 1.15 to 1.25 | 1.35 to 1.50 |
| 7 nm, 840 mm2 | 1.00 to 1.05 | 1.00 to 1.08 | 1.05 to 1.20 |
| 5 nm, 202 mm2 | 1.02 to 1.10 | 1.03 to 1.15 | 1.10 to 1.35 |

**What would make the idea wrong:** a gain at 7 or 5 nm as large as at 45 nm on Qwen4-35B-A3B or Qwen3-8B, or a loss anywhere.
