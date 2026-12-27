# The best plain chip against the best rebalanced one, same die: rules and predictions (Dec 27, 2026, before the runs)

So far the split was compared with a chip that leaves room on its die. Here both sides get all of 840 mm2 and their best plan. The areas are the engine's.

**Plain**: arrays of 64x64 as published, each with its 32 sum ports and an 8-row loader. Free: how many arrays, how many lanes, how much shared SRAM. That is what a designer does who scales a chip without a new idea.
**Rebalanced**: the same, and also twice the sum ports for each array and a 16-row loader, together or alone, or five arrays of 128x64.
Both: the sums may live beside the arrays or in the shared SRAM. The engine's default plan fills the shared SRAM with recurrent state first, which holds the hybrid model's plain chips back, so each design is also run with state and caches kept in HBM, and the faster plan counts.
A chip is chosen for each model at 16 users, then the same chips are run at 1 and 64 users, and with the second mapper.

| Best rebalanced over best plain, 16 users | Predicted |
|---|---:|
| Qwen4-35B-A3B (experts, recurrent) | 1.20 to 1.40 |
| Qwen3-8B (dense) | 1.00 to 1.30 |
| Muse Glimmer 30B (dense) | 1.00 to 1.30 |

1. The gain is largest for the model with experts, since only the loader helps them.
2. On the dense models most of it comes from the ports, and a plain chip with enough shared SRAM for its sums takes much of that away.
3. No one chip is the best for all three models, but one rebalanced chip is within 5% of the best for each.
