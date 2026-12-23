# Predictions for the engine fixes (Dec 22, 2026)

Each section was written before its runs. Misses stay. All tok/s are decode at 4,096 context on `nw45_vlsr` with the die at 25 C.
Known before any of this: the unchanged chip gives 331.5, 624.0 and 778.8 tok/s on Qwen4-35B-A3B at 1, 16 and 64 users.

## 1. Loading weights into the arrays

Already seen, so not blind: `docs/results/arch_arrays.md`, where one row a clock (64 clocks a tile) gave 27, 328 and 779, and
draining the array on every tile (about 142 to 190 clocks) gave 14, 179 and 514.

**How far apart tiles must start.** Every cell has a shadow weight and a swap bit rides the activation wave. The shadow of the last
column is free C - 1 clocks after that of the first, and row n - 1 swaps hop x (n - 1) clocks after row 0. A bus that writes n
whole rows in one clock therefore needs P >= C + hop (n - 1): 95 clocks for int8 (64 columns, hop 1) and 125 for bf16 (32
columns, hop 3) at 32 rows a clock. The register simulation should find exactly these, and fail one clock below.

**`weight_load: together`** (the circuit as drawn). Step time is a + b P. From 48.8 ms at 64 clocks and 89.4 ms at 142, b is 0.52 ms a
clock at 16 users.

| Users | today | predicted |
|---|---|---|
| 1 | 332 | 18 |
| 16 | 624 | 230 |
| 64 | 779 | 640 |

**`weight_load: skewed`** (delay registers added). Tok/s within 1% of today, if the die still has room. Registers: 770,048 bits for the int8 mesh
and 1,015,808 for bf16, 8.1 mm2 of flip-flops an array and about 16 mm2 at the routed blocks' 50% density, 130 mm2 for eight arrays.
A delayed int8 weight passes 47 registers on average, 5.1 pJ, against 0.74 pJ for the write itself. J/token up 7% at 1 user, 4% at 16.

**`array_drain: by_format`.** bf16 panels gain 98 clocks each, only where the systolic mapper's plan wins. Under 2% on tok/s.

### Outcome of the first four runs (misses kept)

`together` gave 26 tok/s at 1 user and 94 at 16, not 18 and 230. The 16-user guess was badly wrong: at 125 clocks a bf16 key block with one
query wastes far more than my straight line through int8 runs allowed. `skewed` at 32 rows a clock does not fit the die at all (914 mm2
needed, 840 available), which I had flagged as a condition but not predicted. Also found: with one row a clock the engine shrinks the
controller bus to match, so the chain has to be run with the bus held at 16,384 bytes a clock to compare loaders and not buses.

## 2. HBM4 bank groups, in Ramulator 2.1

Not blind: SPIRE-HBM's four numbers (47.74% for 256 B random, 60.53% for 4 KB, 62.25% for 64 KB, 57.70% for a stream) were in the brief. What
is fixed before the run is the setup: its Table I timings, 4 stack IDs of 2 groups of 8 banks, tCCDR 3 clocks, tRFCab 490 ns every 3,900 ns, a
256-read queue for the channel, consecutive bursts filling a 1 KiB page before moving to the other bank group (`page`). Nothing will be
adjusted afterwards. The paper's mapping and queue are not known to me, so `group` and `sid` mappings are reported beside it.

By hand: a pseudochannel moves a burst in 2 clocks. Inside one stack ID two groups give 2 bursts every tCCDL = 5 clocks, 80%. Alternating stack
IDs with a gap of G clocks gives 2 bursts every 2 + G clocks: 100% at G = 2, 80% at 3, 67% at 4. Refresh takes 11.5% (450 ns) for a 12-high stack and
12.6% (490 ns) for a 16-high one, and closing and opening rows round it about 1% more.

| Read | 8 groups (engine) | 2 groups, one stack ID | stack IDs alternate, gap 2 | gap 3 | gap 4 |
|---|---|---|---|---|---|
| stream | 0.89 | 0.70 | 0.87 | 0.70 | 0.58 |
| 3 MiB expert | 0.89 | 0.69 | 0.86 | 0.69 | 0.58 |
| 256 B random | 0.65 | 0.55 | 0.55 | 0.50 | 0.48 |

SPIRE's four with the setup above: 0.52, 0.62, 0.66, 0.69. I expect the stream to be the miss: a stream should not be slower than 64 KB random
reads in a plain mapping, so the paper's mapping must be doing something else.

### Outcome in Ramulator

Good: stream 0.88 and 0.70 at gaps 2 and 3, experts 0.88 and 0.69. Missed: at a gap of 4 the controller simply stays in one stack ID (0.69, not
0.58). 256 B random reads do better than I said: 0.70 and 0.66 for our budgets, not 0.55 and 0.50. SPIRE's four with the setup I had fixed: 0.66, 0.69,
0.69, 0.69, all well above the paper's. The queue is why: with 64 reads instead of 256, 0.58, 0.60, 0.63, 0.62. That was run afterwards, so it explains and does not predict.

### The same corrections in the engine (before these runs)

Experts of Qwen4-35B-A3B move 321 MB a layer in 218 us at 16 users: 1.47 TB/s of 4.10, 36%. HBM is 8.7 of the 25.6 ms step.

Each alone, at 16 users, tok/s from 624. `hbm_row_limits`: a 256 B stripe costs 10 ns of tFAW, not 20, for 8 ns of data: 72% and HBM 4.4 ms, but the
random bank groups then hold it at 1.5 ns a burst: 60%, 5.2 ms, 720. `hbm_pages`: rows stop binding, the bank groups still do: 60%, 720.
`hbm_objects`: rows still bind: 624. `hbm_controller_energy`: tok/s unchanged; J/token -8% (11.0 of 123 mJ is the controller; most of it goes).

| All together | 1 user | 16 | 64 |
|---|---|---|---|
| 8 bank groups (today's organization): 90% | 385 | 780 | 880 |
| 2 groups, stack IDs 2 clocks apart: 88% | 385 | 775 | 875 |
| 2 groups, 3 clocks apart: 71% | 370 | 745 | 850 |

The two groups by themselves (no other fix) should cost streams 2% at a gap of 2 and 21% at 3, and change experts little, since rows bind them.
Qwen3-8B on one user reads its weights as a stream: -1% at gap 2 and about -15% at gap 3 if HBM binds it, less if the bus does.

### Outcome in the engine

At 16 users: 736 for `hbm_row_limits` and for `hbm_pages` (said 720), 624 for `hbm_objects` (right), J/token -7.7% for the controller energy (said -8%).
All four: 767 with 8 groups (780), 767 at gap 2 (775), 749 at gap 3 (745). At 1 user 378, 378 and 363 (385, 385, 370). What I missed: at 88 to 90% of its pins the HBM
no longer binds, the controller bus does.

## 3. The controller bus

ngspice at the slow corner (0.99 V, 125 C, slow card), 7.25 mm of M8 in four repeated segments, 1,287 ps allowed at twice the core clock: size 4 takes
1,465 ps between two opposite neighbours and 1,581 when every other wire opposes it; size 6 takes 1,093 and 1,178. (Run before this was written.)

- `bus_repeaters: coupled`: size 6. The same study's table prices that at 430.7 against 411.9 fJ a bit, +4.6%. The bus is 4.8 of 123 mJ a token: J/token +0.2%, tok/s unchanged.
- `bus_cross_section`: every controller sits on one edge, so all lanes cross a line one die side long (29.0 mm). Half the M8 tracks there are 18,114
  lanes, 1.44 TB/s at twice the core clock; with half of M10 as well, 27,171 and 2.16 TB/s. Today's 51,232 lanes and 4.08 TB/s need 41 mm of M8.
  With M8: 175 tok/s at 1 user and 500 at 16. With M8 and M10: 240 and 580. With all HBM fixes too, 16 users stay near 500: the bus takes the whole gain.

## 4. Glitches in the arrays

Our INT8 cell was run both ways: 0.94 pJ a multiply-add at zero delay and 2.36 with cell delays (Gemmini-shaped cell, 32-bit sum), so 1.42 pJ of glitches.
bf16 was never run with delays. The nearest measured floating-point multiplier, our E4M3 cell, takes 1.90 times its zero-delay energy, and I borrow that ratio.
`array_glitches: counted`: array switching energy up 2.2 times for INT8, 1.9 for bf16. It is 6.1 of 123 mJ a token at 16 users: J/token +5%, tok/s unchanged.

## 5. Power gating at 7 nm

`power_gate_breakeven: by_node`: an ASAP7 header over one int8 array breaks even in 5.9 us at 27 C, not 0.39. Fewer idle stretches are worth it: J/token +3% on `nw7_vlsr` at 16 users.

## 6. Long package wires

`package_wires: solved`: the last driver and the wire solved as a coupled lossy line (own resistance, inductance, skin effect, reflections), in place of the
same stretch's Elmore delay; and the lane may run no faster than its worst-case eye stays open. Seen before this: the solver's stored table, where a 15 mm organic trace
takes 95 ps with quiet neighbours against 26, and has no open eye at 8 Gb/s. Prediction: at the 2 mm our packages use, the delay moves by under
10 ps, so rates fall 0 to 10% and lanes sized exactly at 8 Gb/s are refused or widened. Every organic and RDL route of 8 mm or more loses its rate.

## 7. Rack

`nvlink5_latency: fitted`: a0 and a1 of the ring all-reduce from two GB200 points only, 128 B at 2 and at 64 GPUs, 900 GB/s and our 4-GPU bandwidth efficiency kept; the
other collectives keep their A100 shape and scale with the same two ratios. Seen: 5.2 us at 2 GPUs, about 2.5 us a GPU up to 16. Prediction: a1 = 2.7 us, median error on
the other ring points under 25% (from 139%), worst between 256 KB and 16 MB where the protocol changes. 64-chip all-to-all of 64 KiB: 350 to about 150 us.
`switch_chips: published`: 18 for 72 GPUs, so 7.2 TB/s chips with 72 ports of 100 GB/s; power per lane kept as assumed, so rack switch power hardly moves (41 x 128 lanes against 18 x 288).

## 8. Optics

`optics: measured_ring`: insertion 6.9 dB (0.9 off resonance and 6.0 at the bias), heater 39 mW per pi, and 3.3 pJ/bit of clocking and digital from TeraPHY where an engine is
built from parts. +4.9 dB is 3.1 times the laser. At 112 Gb/s: heater 0.17 to 0.35 pJ/bit, laser about 0.13 to 0.4, link total 3.0 to 6.7 pJ/bit.

## 9. Bonds in the heat model

`bond_heat: measured`: microbump layer 4.2 to 8.0 mm2K/W, not 26; hybrid bond 0.8 to 1.3, not 0.15. For a 50 W, 100 mm2 die under another, 26 to 8 is -9 C on a microbump stack at 0.5 W/mm2,
and 0.15 to 0.95 is +0.4 C on a hybrid one. So the gap between the two shrinks by about 9 C.

### Outcome of 3 to 9 so far

Package wires: 15 mm organic 65 to 134 ps, 8.1 to 3.0 Gb/s; 8 mm organic 6.7, 8 mm RDL 6.4, 6 mm RDL 7.4. At 2 mm the solved delay is usually shorter than Elmore's, not longer: rates rise
4 to 16%, except on the HBM interposer wire, 8.09 to 7.75. I said they would fall. NVLink 5: a1 is 2.31 us, not 2.7, and the median error 12% on the 112 points left out. The tree form gets
worse, 53% to 65%: on this machine its latency grows with the GPUs, not with their logarithm. All-to-all: 352 to 121 us. Rack switches: 15.3 to 7.6 kW, not "hardly
moves": I had doubled the lanes of the newer chip. Optics at 112 Gb/s: 2.97 to 6.79 pJ/bit. Bonds: 91.4 to 82.4 C and 78.5 to 78.9 C.

## 10. Everything together (before these runs)

Skewed loader at 16 rows a clock, all HBM read fixes, two bank groups, drain, glitches, coupled repeaters, solved package lanes, and the bus held to M8 and M10 at one die edge.
At a gap of 2, tok/s at 1, 16 and 64 users: 215, 555 and 740. At a gap of 3: 215, 550 and 735, because the narrower bus hides the memory. J/token at 16 users 0.135.
Without the bus limit: 310, 690, 850 at gap 2 and 300, 675, 840 at gap 3.

### Outcome

| tok/s | 1 user | 16 | 64 |
|---|---|---|---|
| Everything, gap 2 or 3 (said 215, 555, 740) | 259 | 601 | 775 |
| Without the bus limit, gap 2 (310, 690, 850) | 309 | 691 | 857 |
| Without the bus limit, gap 3 (300, 675, 840) | 305 | 677 | 845 |

J/token at 16 users 0.126 (said 0.135). The bus limit costs less than I said, alone too: M8 gives 220 and 570 (175 and 500), M8 with M10 275 and 624 (240 and 580). I had scaled
kernels the bus does not bind. Coupled repeaters +0.2% J/token (right), glitches +4.9% (5%), the bf16 drain nothing at all (under 2%). Power gating at 7 nm +0.07%, not +3%:
leakage there is too small a share to matter.

## 11. HBM4 timing from Ramulator itself (before the sweep; two trial runs seen)

Direction from the owner: use Ramulator's HBM4 model for HBM4 and keep our closed form as the fast path. Seen first: a stream at a gap of 3 with 128 reads queued, 0.680, and the same with SPIRE's timings, 0.673.
Also found first: our stacks are twelve 32 Gb dice (48 GB), so all-bank refresh is 490 ns, not the 450 ns of my first two-group runs. Those runs are being replaced; every share falls about 1%.

Queue of 128, the size this repository's other tables use, stock row timings:

| Pattern | gap 3 | gap 2 |
|---|---|---|
| weight stream | 0.68 | 0.86 |
| 3 MiB expert (24 KiB a pseudochannel) | 0.67 | 0.85 |
| 256 B pieces | 0.64 | 0.72 |
| half read, half written, two streams | 0.52 | 0.62 |
| state: 16 KiB read, then written | 0.60 | 0.75 |
| real steps with KV writes beside the weights | 0.66 | 0.83 |

SPIRE's four (0.477, 0.605, 0.623, 0.577) with its Table I timings and the stock 16-high device: at 128 reads I predict 0.63, 0.66, 0.67, 0.67; at 64, 0.57, 0.60, 0.62, 0.62; at 256, 0.65, 0.68, 0.69, 0.69.
The numbers were known, and earlier runs with 24 Gb refresh were seen, so this tests nothing but the change of device.

Closed form against the table, same row budgets: within 4% on streams and experts, 15% on small pieces, and worst on mixed traffic, where it charges every change of direction and the controller batches them: I expect it 15 to 25% low at half and half.

Qwen4-35B-A3B with only `memory.hbm.timing: ramulator` on: gap 3: 355, 735 and 860 tok/s at 1, 16 and 64 users; gap 2: 372, 762 and 885.

## 12. A torus in the rack (before any run of it)

By hand from the formulas in `vlsr/torus.py`, beside measurements read first:

| Published measurement | Measured | Ours should give |
|---|---|---|
| TPU v5e, all-gather of 34 MB over a 4-chip mesh axis (scaling book, part 3) | 680 us | 562 us, their own theory is 560 |
| Same, 32 kB a chip | about 8 us | 5.2 us |
| TPU v4, all-to-all, 4x4x8 and 4x8x8 (Jouppi 2023, Fig. 6) | 40.0 and 39.6 GB/s a chip | 50 and 50 at the nominal link rate; equal to each other, as measured |
| Trainium2, 16 chips, all-reduce, bytes leaving a chip | 325 GB/s | 512 GB/s |
| Trainium2, 16 chips, all-to-all, bytes leaving a chip | 84 GB/s | 240 GB/s |

ASTRA-sim, one direction, one axis after another: the same to rounding, since it is the same algorithm. Its torus all-to-all is a different one and is not a check.

**Qwen4-35B-A3B, expert parallel, 64 of our chips, 900 GB/s a chip each way.** An all-to-all carries about 262 KB a chip. Switched, published GB200 times: about 6 us. 8x8: 8 hops and 1.2 us of bytes, 9.2 us. 4x4x4: 6 hops and
0.9 us, 6.9 us. A step is about 17 ms with two all-to-alls a layer, so the three are within 3% at full port, the switch first. At an eighth of the port: 8, 17 and 13 us, the switch ahead by 3 to 6%.
Energy: the switches are 13 kW for 64 chips with our derived count, 0.2 J a token. Without them a torus should take about a third of the switched rack's 0.31 J at full port, and about 20% less at an eighth.

### Outcome of 11 and 12

Ramulator: streams 0.68 and 0.86 (right), experts 0.68 and 0.85 (right), 256 B 0.64 (right) and 0.83 (said 0.72), half reads and half writes 0.57 (said 0.52) and 0.62 (right), state 0.74 and 0.83 (said 0.60 and 0.75), real steps 0.65 and 0.83 (right). SPIRE at 128 reads: 0.62, 0.68, 0.68,
0.67; at 64: 0.57, 0.60, 0.62, 0.60. The first sweep's writes came out at 0.04 of the pins, which could not be right: the controller had merged them all. That led to the patch. On mixed traffic our closed form is 15% too fast, where I had said 15 to 25% too slow.
On the chip: 359, 743 and 874 tok/s at gap 3 (said 355, 735, 860), 378, 767 and 892 at gap 2 (372, 762, 885).

Torus: the switched rack is 0.5 to 3.5% faster (said within 3% and 3 to 6%). Energy at full port 81 against 305 mJ a token (said a third; it is a quarter), and 28% less at an eighth (said 20%).

## 13. Five errors from the architects' review (before these runs)

Known from the review: streaming the experts makes the 16-user step 9% shorter in its own event simulator; one SRAM read a port each array clock gives 541 tok/s, not 624.

- **`expert_weights: streamed`.** The products read their weights from HBM as they run, so a kernel takes the longer of the two and not the sum. They still need somewhere to put reads that return out of order: 128 requests of 32 bytes on each of 64 channels, 256 KiB.
  It must take 4 TB/s in and give 4 TB/s out. Our 8-byte SRAM ports would need about 1,600 macros for that, so I charge registers: 2.1 Mbit, 19 mm2 at the arrays' density. That no longer fits beside the 16-row loader registers (785 + 46 + 19 = 850 of 840 mm2), so the loader drops to 8 rows a clock.
  Alone, on today's chip: 624 to 690 at 16 users, 332 to 350 at 1.
- **`sram_clock: array`.** 624 to 541, and 779 to about 660 at 64 users, where local SRAM binds most. One user hardly moves, 325.
- **`kernel_concurrency` with dataflow** refuses a model whose fetch has no output tensor.
- **Everything, 64x64, 8 rows a clock:** 235, 510 and 640 tok/s at 1, 16 and 64 users, J/token 0.145 at 16.
- **Height, with everything on.** Loading now takes R / 8 clocks and binds experts again. 32x32 should win at 16 users if its registers fit: 32 arrays carry more skew registers in all than 8 do only in the row part, less in the column part, so they should. I expect 32x32 ahead of 64x64 by 5% and 128x64
  behind by 5%, all inside the 15% the review says to call a tie.

## 14. The circuits review (before these runs)

Known from the review: 427 tok/s at 16 users with the arrays and vector lanes 1.92 times slower, 389 with the SRAM too, 195 at one user.

**Why the slow library gives 3.5 and our bus 1.92** (measured first, no prediction). It is not wires or the block: in the libraries themselves an inverter at fanout 4 slows 3.1 times, a full adder 3.4, an XOR 3.7. Our SPICE, with the low-threshold FreePDK45 cards the bus was sized on,
gives 1.95 at 0.99 V and 125 C and 2.02 at the library's 0.95 V. The supply is therefore not the reason. The transistors are: the library's typical inverter takes 22.1 ps, our cards' 11.5. A slower device has a higher threshold, so losing supply and mobility costs it more.

- `corner: slow` (1.92 for arrays, vector lanes and SRAM; the bus is already there): 389 at 16 users, 195 at 1, as the review found, and 490 at 64. `corner: slow_library` (3.5): 230 at 16.
- `weight_load: dot_tiles`: INT8 in routed 8x8 dot-product tiles, bf16 still skewed. Speed as skewed at the same rows a clock. The array shrinks by 57% in INT8 cells, so 16 rows a clock fit again beside the stream buffer. J/token -5% at 16 users, from the clock.
- `node_sram_energy: published`: SRAM at 7 nm is 1.6 of 74 mJ... times 8: +15% J/token on `nw7_vlsr` at 16 users. The review says the token barely moves; 1.6 of 1,180 mJ a step is 0.1 mJ a token, so I follow it: +1%.
- `array_glitches: spice`: 42% of the gate-level extra: J/token +2%, not +5%.

### Outcome of 13 and 14

- Streamed experts on the closed form: 881 at 16 users, not 690. Most of it is that a stream escapes the mispriced gather; with Ramulator's HBM, 743 to 848. At one user 390, not 350.
- SRAM on the array clock: 541 and 640 (541 and 660). Corner: 389, 195 and 456 (389, 195, 490); slow library 220 (230).
- Dot-product tiles: 628 tok/s at 32 rows a clock, which fits, and 118 mJ, -4% (-5%). Published SRAM energy at 7 nm: +0.5% (+1%). Glitches at SPICE's share: +2.0% (right).
- Everything, 64x64, 8 rows: 115, 303 and 367 with the slow corner. My 235, 510 and 640 were written before the corner option existed; without it the runs give 221, 581 and 705.
- **Height: wrong.** I said 32x32 ahead by 5% and 128x64 behind by 5%. It is 128x64 ahead by 15 to 19% at 16 users and 32x32 behind by 21 to 28%. I had loading as the limit; with SRAM at the array clock it is the partial sums.
