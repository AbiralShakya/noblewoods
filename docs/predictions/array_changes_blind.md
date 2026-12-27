# Changes to our own array: three predictions of clocks, before the RTL

27 December 2026 (UTC). Committed before any case below ran in RTL. Results: [array_changes_blind.md](../results/array_changes_blind.md).

**Cases.** 8 starts and 39 changes, listed in `repro/array_changes/cases.py`. The chip is fixed at 32,768 INT8 cells and 512 local macros; the work is fixed too. Each change is compared with 64 rows, 8 loaded, ports x1, at the same tokens and format.
None of the 39 is published in array_rtl, tile_schedule, sum_ports or full_rate. One is nearly so: INT8, 128 rows, 16 loaded, 16 tokens, ports x2 is published at x1, and an array of 128 rows cannot use the second set. Three starts are published there, and one in BF16.

**Predictions**, clocks of one array, in `repro/array_changes/predictions.json`:

- (a) Roofline: tiles x max(M, R/r).
- (b) Spreadsheet: tiles x max(M, R/r, 8CMA/P).
- (c) The engine: its analytic mapper with sum_readback counted, one sum a block, and the sums' bytes over the local SRAM's bytes a clock. Asked for one product at a time where the case finishes one at a time. `c_as_shipped` is the engine without that hint.
- Not asked for, frozen as well: (b) and one more line. A turn of the blocks that may be mixed lasts at least hR + 2 clocks, h = 1 for INT8 and 3 for BF16.

**Score.** Error factor max(p/m, m/p): median and worst over the 39 changes. Direction: faster, slower or the same as the start, where less than 3% is the same. Also every pair of cases with the same tokens and format.

**What I expect.**

1. (a) is wrong by up to 4 where sums bind, mostly 16 tokens or 32 rows.
2. (b) and (c) are the same within 4% in every case but the seven that finish one product at a time. There (b) is up to 1.5 times too fast, and (c) is within 7%.
3. Median error of (b) and of (c) below 1.03. (b) gets as many directions right as (c), or two fewer.
4. (b) with the wait is as good as (c) everywhere.
5. All sums right in every scheduled case, and wrong in all seven controls whose tiles do not wait.

**Known before.** The scheduler (`schedule.py`) was tried on four points that are published: 64 rows with 8 loaded at ports x2, 16 tokens; 16 loaded at x2, 1 token, one and two in turn; and the BF16 start with 16 tokens. All sums were right. The clocks come from a table that this scheduler writes, under the rules of the published pages; the RTL
adds none of its own and shows only whether the table works. It is frozen in the same commit.

## Second set, with the memory: frozen while the first set was running

About 25 of the first set's cases had finished when this was written; none of what follows had run. 3 starts and 11 changes, INT8, in the full array of [array_rtl.md](../results/array_rtl.md): its own sequencer and loader, 256 KiB of stripe buffer on the chip, HBM that refreshes on all channels
together, and a bus of 1.127 TB/s. No table sets its clocks. Two of the starts, with 1 and 16 tokens, are published there for other sizes of product.

Predictions in `repro/array_changes/with_memory_predictions.json`. (a) and (b) get the bus as well: RC bytes a tile over the bus's bytes a clock. (c) is the engine's array and port times, the bus, and its refresh rule (`hbm_refresh_gap: counted`), whose 130 ns was set from this same HBM model.

**What I expect.** Loading 16 rows into 64 gives 1.6 times, not 2, for every predictor, since the bus binds. (a) and (b) are 6 to 12% too fast wherever weights move at more than about half of the bus's rate; (c) is within 4%. Directions: (b) and (c) equal.
