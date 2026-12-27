# Prediction: a two-port SRAM macro against a taller array

26 December 2026, before the engine priced any chip with this macro. Script: `examples/experiments/two_port_macro.py`. Numbers here are analytical estimates (`vlsr/estimate.py`); what will be compared are simulations.

**Question.** On `nw45_vlsr_realistic`, the 2 MiB of local SRAM are built of a 4 KiB macro with two ports, 1.3 times the area and an access of 1.6 ns. The macro is invented. Against four 128x64 arrays loaded 16 rows a clock, for which models, users and contexts is it worth more? Both fit 840 mm2: 828 and 824 (estimates).

**What I had seen.** `docs/results/fixed_area.md` prices 512 one-port accesses a clock ("ports") and this taller array ("tall") at 4,096 tokens and 1, 16 and 64 users on Qwen4-35B-A3B and Qwen3-8B. A two-port macro has the same bytes a clock as "ports", so those six points are checks and not predictions: 1.02, 1.20, 1.26 against 1.00, 1.15, 1.21, and 1.02, 1.28, 1.32 against 0.85, 1.25, 1.32. Everything at 4 users, at other contexts and on Qwen3.5-2B is a prediction.

**Predicted**

1. Speed is that of 512 one-port accesses to the digit: 1.6 ns at the slow corner is 3.1 ns, inside the clock of 6.0.
2. The macro gains where a tile serves more tokens than the sums' ports can pass in the time the loader takes: 128 M / 64 > 8 clocks, M > 4 users. Below that, under 5% on every model.
3. Macro over taller array stays between 0.97 and 1.06 at 16 and 64 users on all three models: the same term removed twice. At 1 and 4 users on the two dense models the estimate says a tie; I expect the engine to put the taller array 10 to 20% behind, as it does at one user of Qwen3-8B, because of the wait for a sum that the estimate thinks smaller.
4. Longer context shrinks both gains on the dense models (Qwen3-8B, 16 users: 1.49 at 4,096 tokens, 1.11 at 32,768) and leaves the hybrid's at 1.20: its attention reads 2,048 selected keys whatever the context.
5. No turn in users or context where the taller array is more than 3% ahead of the macro on Qwen4-35B-A3B. Energy at the same traffic: within 3%.
