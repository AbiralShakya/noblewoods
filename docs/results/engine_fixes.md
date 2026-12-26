# Engine fixes: what was wrong, what each fix changes (Dec 22, 2026)

<!-- bundles: dated, a record of December 2026 -->
*A record, kept as it was: these results come from the engine as each fix went in. Today's: [bundles](../../bundles/README.md).*

Everything here is modelled; no such chip exists. The chip is `nw45_vlsr`, die held at 25 C, decode at 4,096 context, unless a line says otherwise. Every fix is
an option that is off by default (`accuracy:` in a chip file, `vlsr/accuracy.py`); with none stated, seven reports are identical to those of the
code before in every value but the run's own wall time. Predictions, with the misses: [engine_fixes.md](../predictions/engine_fixes.md).

## The answer

Qwen4-35B-A3B on `nw45_vlsr`, tok/s and mJ per token:

| | 1 user | 16 users | 64 users |
|---|---|---|---|
| As published | 331.5, 260 | 624.0, 123 | 778.8, 91 |
| The array's loader as drawn, nothing else changed | 26.1, 2,441 | 94.3, 678 | 173.6, 368 |
| **Everything on, skewed loader** | **115.4, 510** | **302.8, 184** | **367.3, 139** |
| **Everything on, dot-product tiles** | **158.2, 336** | **335.0, 152** | **390.0, 124** |
| Everything but the slow corner, skewed loader | 220.7, 376 | 580.8, 134 | 704.9, 99 |
| Everything but the slow corner, dot-product tiles | 301.5, 245 | 642.6, 109 | 748.6, 86 |

"Everything": one slow corner (1.92 times the typical period) for arrays, vector lanes and SRAM; one SRAM access a port each array clock; experts streamed, with their reorder buffer; HBM4 from Ramulator with the controller energy corrected; bf16 drain;
glitches at the share SPICE keeps; coupled repeaters; solved package lanes; and a bus that fits one die edge on metal 8 and 10. The skewed loader runs at 8 rows a clock, the most that fits beside the buffer. Whether HBM needs 2 or 3 clocks
between stack IDs makes no difference to any row marked "everything": the bus is slower than both.

What changes in what we have said:

1. **332 and 624 tok/s are not this chip.** They need a loader that was not drawn, a clock the die does not meet at its slow corner, storage it does not have, and wires that do not fit. About 300 to 335 at 16 users is what our own evidence supports.
2. **"64 rows is already the right height" is wrong.** 128x64 beats 64x64 by 9%, 19% and 23% at 1, 16 and 64 users ([section 12](#12-the-height-of-the-array-again)). 32x32 loses by 21% or more at 16 users and up.
3. **The chip is no longer bound by HBM.** It waits for local SRAM, the bus and the vector lanes. "Add HBM" is not the first advice any more.
4. **Expert reads were priced 2 to 2.5 times too slow, HBM streams perhaps too fast** (90% of the pins; 86% or 68% by Ramulator).
5. **Torus against switches on 64 chips: speed is within 0.5 to 4%, and which one uses less energy is not established.** An earlier version of this page said that the torus takes a quarter of the energy.
   It priced switches as products, at the wall, and the torus as bare links without the router each chip needs. With the same kind of evidence on both sides the switched rack takes 1.19 times the torus's energy
   (both from circuits) or 0.63 times (both from products): `repro/architecture_review/attacks.py`. A port of one eighth saves most of the network's energy with either.
6. **Two chiplets do not pay at 5 nm and 16 users** once their links have silicon.

The rows below up to section 10 change one thing at a time on the published chip, at its typical corner.

## 1. Loading weights into the arrays

**What was wrong.** The engine starts a new tile every `max(M, load)` clocks: 2 for one query at 32 rows a clock. Each cell has a spare weight register, and a swap bit
rides the activation wave, as in the TPU and Gemmini. That is still not enough. A bus that writes a row in all columns at once must wait until the last column has swapped,
and be done before the first column swaps again. Tiles are then at least `columns + hop x (rows per clock - 1)` clocks apart: **95 for int8, 125 for bf16** (whose sums
take 3 clocks a row). Writing more rows per clock makes it worse.

**Evidence.** `vlsr/derivations/weight_load_sim.py` moves every register each clock and checks the products. It finds these spacings and fails one clock below them. A second
simulation, written separately for the drawing of the array, also gives 95. The circuit in `ch4_hand_022.json`, and the column we routed, has one write enable a row and no delay:
it is this broadcast loader.

| Loader | Clocks between tiles | tok/s, 1 user | 16 users | mJ/token, 1 | 16 | Added per array |
|---|---|---|---|---|---|---|
| Broadcast as drawn, 32 rows | 95 int8, 125 bf16 | 26.1 | 94.3 | 2,441 | 678 | nothing |
| Broadcast, 4 rows | 67 and 41 | not run | 131.8 | | 492 | nothing |
| Gemmini's chain, 1 row | 64 | 37.9 | 135.0 | 1,731 | 489 | nothing |
| Skewed, 32 rows | 2 | does not fit | does not fit | | | 1.79 Mbit, 8.1 mm2 of flip-flops |
| **Skewed, 16 rows** | 4 | **277.0** | **573.1** | 317 | 137 | 0.63 Mbit, 2.9 mm2 of flip-flops |

(All with today's 16,384-byte bus. Without stating it, the engine shrinks the bus to the loader and the chain falls to 33.0 and 96.7.)

- At 32 rows the die needs 914 mm2 at the routed blocks' 50% density, and has 840. It would not fit even with the flip-flops packed solid.
- At 16 rows, eight arrays grow by 46 mm2 placed. A weight passes 39 registers on the way in: 4.3 pJ in int8, 11.9 in bf16, against 0.74 and 7.3 for the write alone. That is
  4.7 mJ per token at 16 users, most of it in `compute:mxu`. Leakage adds 0.45 W. Their clock is taken as gated between loads.
- **Dot-product tiles** (`weight_load: dot_tiles`). The circuits review routed an 8x8 INT8 tile that takes 64 new weights at once: 23 flip-flops a cell, not 144, and 57% less cell area. Only whole tiles then need skewing. With bf16 still skewed it fits at 32 rows a clock and gives 628.4 tok/s and 118 mJ at
  16 users, 296.8 and 275 at one (16 rows). Not priced: spreading 8 weights to each cell inside a tile, and its extra pins. It glitches more than the cell it replaces: 3.9 pJ a multiply-add at gate level, 1.6 at SPICE's share, against 1.4 and 0.6.
- **Which to build: the tiles, if their weight wiring closes; otherwise the skewed loader at 16 rows.** The skewed loader keeps 92% of the published speed at 16 users, is four times the chain, and everything in it is priced.
- Cheaper still, not modelled: let each 8-column slice of SRAM read its address 8 clocks after the slice before. Only the skew inside a slice then needs registers, about 9 times fewer for
  the column part. Someone should design that before laying out the registers.
- The register count assumes the loader reads a tile's second group of rows later, between other tiles. A loader that reads tiles strictly in order needs about twice as many.

**bf16 drain** (`array_drain`). `systolic.py` used 126 clocks for both formats, `accelforge.py` 224 for bf16. 224 is right: 64 rows of 3 clocks and 32 columns. It changes nothing
here (624.0 either way): the other mapper's plans win on this chip.

## 2. HBM reads

**(a) Row limits.** `_row_command_ns` multiplied tRRD and tFAW by the two pseudochannels of a channel. Ramulator 2.1 applies both to each pseudochannel, for HBM3 as for HBM4. What they share is the
row command bus, 2 clocks for each open and close, which the option counts instead. The HBM3 records use the same code and had the same error.

**(b) Pages.** Every 256-byte stripe of an expert opened its own row. A 3 MiB expert puts 24 KiB in each pseudochannel, in 24 pages, not 96 stripes: 3,072 openings, not 12,288.

**(c) Bank groups.** Long contiguous reads were given random bank groups. They alternate, like a stream.

**(d) Controller energy.** 416 pJ a burst was measured on a trace that opened a row for every burst (162 opens for 160 reads). The option charges 7.7 pJ a burst and 408 per opened row.

| tok/s, mJ/token | Qwen4, 1 user | 16 | 64 | Qwen3-8B, 1 user |
|---|---|---|---|---|
| Today | 331.5, 260 | 624.0, 123 | 778.8, 91 | 280.5, 455 |
| (a) alone | 369.0, 251 | 736.5, 116 | 869.1, 87 | 280.5, 455 |
| (b) alone | 369.0, 246 | 736.5, 112 | 869.1, 85 | 280.5, 455 |
| (c) alone | 331.5, 260 | 624.0, 123 | 778.8, 91 | 280.5, 455 |
| (d) alone | 331.5, 248 | 624.0, 114 | 778.8, 86 | 280.5, 455 |
| All four | 378.4, 231 | 766.7, 100 | 891.7, 78 | 280.5, 455 |
| Two bank groups alone, closed form, 2 clocks | 329.4, 261 | 617.9, 124 | 773.5, 92 | 280.5, 455 |
| Two bank groups alone, closed form, 3 clocks | 321.2, 263 | 617.9, 124 | 773.5, 92 | 267.3, 461 |
| All four and two groups, closed form, 2 clocks | 378.4, 231 | 766.7, 100 | 891.7, 78 | 280.5, 455 |
| All four and two groups, closed form, 3 clocks | 361.9, 234 | 747.1, 101 | 877.1, 79 | 267.3, 461 |
| **Ramulator and (d), 2 clocks** | 378.4, 231 | 766.7, 100 | 891.7, 78 | 280.5, 455 |
| **Ramulator and (d), 3 clocks** | 358.5, 235 | 743.4, 101 | 874.3, 79 | 264.4, 462 |

Qwen3-8B has no gathers of this kind, so (a) to (d) cannot move it. At 2 clocks both ways of timing give the same speed because the controller bus is then the slower of the two.

**The other half: two bank groups.** Our HBM4 record has 8 groups in a pseudochannel, labelled a design assumption. SPIRE-HBM (IEEE CAL 2026, doi 10.1109/LCA.2026.3705360), quoting JESD270-4A, gives
two groups of eight banks in each stack ID, tCCDL of max(4 clocks, 2.5 ns), and a gap between stack IDs, tCCDR, of 3 or 4 clocks. Samsung's part (ISSCC 2026 15.6, doi 10.1109/ISSCC49663.2026.11409139)
meets 2 clocks up to 9.4 Gb/s. At a gap of 3, alternating stack IDs gains nothing over staying in one: both give 80% before refresh. At 2 it gives 100%.

### HBM4 from Ramulator itself

`memory.hbm.timing: ramulator` (gap 3) or `ramulator_gap_2` prices HBM4 from 208 stored runs of Ramulator 2.1's own HBM4 model (`physical/ramulator/hbm4_sweep.py`,
`vlsr/backends/ramulator_data/hbm4.json`). `dram_timing.py` stays as the fast path. The device is our chip's: twelve 32 Gb dice, 8 Gb/s, which is both the standard rate asked for and our chip file's. Requests come from
real decode steps, read off the engine as it prices them (`hbm_requests.py`), in the engine's address mapping. Share of the pins, refresh included:

| Pattern | Gap 3 | Gap 2 | Our closed form, same row timings, against its own run |
|---|---|---|---|
| Weight stream | 0.68 | 0.86 | 4% and 6% too fast |
| 3 MiB experts | 0.68 | 0.85 | 3%, 6% |
| 256 B pieces | 0.64 | 0.83 | 13%, 3% |
| 1 KB pieces | 0.58 | 0.71 | 22%, 25% |
| State, 16 KiB read then written | 0.74 | 0.83 | not a separate case |
| Reads and writes, half each | 0.57 | 0.62 | 15%, 17% |
| Writes only | 0.87 | 0.87 | 7% |
| 36 largest request groups of steps at 1, 16 and 64 users | 0.57 to 0.87 | 0.62 to 0.87 | median 3%, 2% (stock row timings) |

- The lookup gives those 36 groups within 0.5% (median) and 5% (worst) of simulating each one whole.
- Key and value reads need no case of their own: they are streams beside the weights, with 0.2% to 11% writes.
- **Mapping.** Moving on every 4 bursts beats filling a page first: 0.69 against 0.68 on streams and 0.63 against 0.57 on half-and-half traffic at gap 3. Alternating stack IDs burst by burst ruins 256 B
  reads (0.30). The option keeps the engine's mapping.
- **Requests queued** matters more than the mapping. Streams at gap 3 give 0.43, 0.57, 0.68 and 0.68 with 32, 64, 128 and 256. The option uses 128, as our other tables do. Our controller has no design that says how many it holds.
- **What Ramulator lacked.** Its HBM4 model needed nothing: stack IDs, die density and tCCDR are override arguments. No stack-ID aware scheduler is needed either, since plain first-ready scheduling is within 3% of the ceiling. One
  thing was wrong: a trace that gives bank addresses has no linear address, so the controller merged 19,884 of 20,000 writes. `physical/ramulator/readwrite_trace_addr.patch` (8 lines, on commit 7bead6cb) fixes it and could be offered upstream.
- The row timings in Ramulator's preset are its authors' guesses at vendor values.

**Other speeds, heights and dies** (`vlsr/hbm4_live.py`). The table is one device. `memory.hbm.pin_rate_gbps`, `stack_dice` and `die_gibit` ask for another, which runs once in an installed Ramulator
(`sh physical/ramulator/install.sh`), about ten seconds on a laptop, and is then kept in `~/.cache/vlsr`. Without Ramulator the chip is refused with that command; nothing falls back. Share of the pins:

| Stack | Stream, gap 3 / 2 | 256 B, gap 2 | Half reads, half writes, gap 2 |
|---|---|---|---|
| 12 dice, 32 Gb, 6.4 Gb/s | 0.83 / 0.85 | not listed | 0.70 |
| 8 dice, 32 Gb, 8 Gb/s | 0.68 / 0.86 | 0.79 | 0.62 |
| 12 dice, 32 Gb, 8 Gb/s (the table) | 0.68 / 0.86 | 0.83 | 0.62 |
| 16 dice, 32 Gb, 8 Gb/s | 0.67 / 0.84 | 0.83 | 0.62 |
| 12 dice, 24 Gb, 8 Gb/s | not run / 0.86 | 0.84 | 0.63 |

- Run live, the table's own device gives all 34 stored numbers (17 patterns, two gaps) to the last digit (`tests/test_hbm4_live.py`).
- At a gap of 3, 6.4 Gb/s delivers 98% of what 8 Gb/s does on streams. tCCDL is max(4 clocks, 2.5 ns): four clocks at 6.4 Gb/s, which two bank groups fill, and five at 8, which they don't.
- Row timings at another speed are the 8 Gb/s ones held in nanoseconds, as Ramulator's own 16 Gb/s preset does. That preset is its authors' guess too.
- From one starting place in eight, a read stream and a write stream share a bank and lose up to a quarter. Live mixes are the middle of five places. The stored table has one place each; its half-and-half
  value at gap 2, 0.624, is 2% above the mean of eight.
- `nw45_vlsr` hardly notices: Qwen3-8B at 16 users with every correction on gives 620 tok/s at 8 Gb/s, 620 at 6.4 and 618 at 4. The on-die bus is the limit. Above 8 Gb/s the chip is refused, since its 4 mm interposer
  lanes close at 8.
- How DRAM energy changes with speed and height is this engine's scaling, not a measurement. No HBM4 figure is published.

**Against SPIRE-HBM** (its Table I timings, stock 16-high device, gap 3). We knew its numbers, so this is a check and not a blind prediction:

| | 256 B | 4 KB | 64 KB | Stream |
|---|---|---|---|---|
| SPIRE-HBM, Fig. 5b | 0.477 | 0.605 | 0.623 | 0.577 |
| Predicted, 128 queued | 0.63 | 0.66 | 0.67 | 0.67 |
| Run, 128 queued | 0.620 | 0.676 | 0.677 | 0.673 |
| Run, 64 queued | 0.571 | 0.596 | 0.616 | 0.597 |

With 64 queued, Ramulator's own test setting, three of the four agree within 4%. Its 256 B reads are 20% slower than ours, and we do not know its mapping. If a real controller holds 64, take 0.57 for our streams at gap 3, not 0.68.

With it on alone, energy left as it was: 358.5, 743.4 and 874.3 tok/s at gap 3, 378.4, 766.7 and 891.7 at gap 2. The closed form is within about 1% of that everywhere, because by then HBM is one limit among several.

### Would the same arrangement help elsewhere?

**Arrays (SCALE-Sim): no.** SCALE-Sim v3 loads one row a clock and fills and drains the array on every block, which our formula already matches to one clock in a whole run. The hard case here is a second weight register loading while the first
computes, and it has no such register. The tool that settles it is register-level: our own simulation now, and Gemmini's RTL under Verilator if we want an outside judge. That is worth doing once, for the loader we choose, not as a table behind every run.

**Networks (ASTRA-sim): it exists; extend it only for shared links.** `vlsr/backends/astrasim.py` already keeps ASTRA-sim runs for the cases it models and closed forms for the rest. What our racks get wrong is software latency on NVLink 5, and ASTRA-sim
takes that as an input. Measured curves fix it (section 7). Its packet-level backend would earn its place where flows share links and queues build: all-to-all across racks in a leaf and spine network, which we now price with no queueing at all. Do that when a claim depends on more than 72 chips.

## 3. The controller bus

**Repeaters** (`bus_repeaters`). At twice the core clock a wire has 1,287 ps. ngspice at the slow corner: size 4 takes 1,465 to 1,581 with neighbours switching the other way and misses; size 6 takes 1,093 to 1,178 and closes. The
3x clock misses at size 4 too (718 to 750 of 718) and closes at size 6. Cost: 4.6% more bus energy, 0.2 mJ a token at 16 users.

**Width** (`bus_cross_section`). The check compared wire area with die area. But both HBM stacks sit on one side, so every wire crosses one line 29.0 mm long. Half of each layer is allowed to the bus, as today:

| Layers | Lanes | TB/s at 2x clock | 1 user | 16 users |
|---|---|---|---|---|
| Today, unchecked | 51,232 | 4.08 | 331.5 | 624.0 |
| Metal 8 | 18,112 | 1.44 | 220.3 | 569.9 |
| Metal 8 and 10 | 27,168 | 2.16 | 275.3 | 624.0 |

- Alone it looks mild at 16 users, because the expert reads were priced below 1.5 TB/s. With the HBM fixes on it is the main limit.
- Metal 6 cannot help at this clock: 1,897 ps with 10 repeaters of size 12, and twice the energy a bit. At the core clock, half of it would add about 2.1 TB/s.
- Lanes on metal 10 are priced as metal 8. Metal 10 also carries power, which this ignores.
- Better: put a stack on each of two sides, which doubles the edge. Not modelled.

**7 nm.** The bus kept 45 nm wires: 51,232 of them are 297 mm2 of track on a 202 mm2 die. With 45 nm pitch through its 14.2 mm edge, `nw7_vlsr` falls from 655.8 to 628.3 at 16 users. With ASAP7 metal 9 at 0.32 um pitch
(`asap7_m9`) it keeps 655.8, but that wire has 12 times the resistance and has not been closed at the slow corner. At 5 and 3 nm we have no wire to offer.

## 4. Glitches in the arrays

The routed blocks' energy comes from zero-delay activity, which cannot glitch. Our INT8 cell in Gemmini's shape was run both ways: 0.94 pJ a multiply-add without, 2.36 with cell delays, so 1.42 pJ of glitches
(1.40 for the leaner cell in `mac.py`). bf16 was never run with delays: the option borrows the ratio of our E4M3 cell, 1.90. Effect: array energy doubles, 6.1 to 12.2 mJ a token at 16 users, J/token +4.9%.
Limits: cell delays only, no wire delays; bf16 has pipeline registers that should cut glitches, so 1.90 is probably high for it. The circuits review then ran the same multiplier in SPICE: gate-level simulation turns partial swings into full ones, and only 42% of the
extra survives. `array_glitches: spice` uses that: +2.0% J/token, and it is the one in "everything".

## 5. Power gating at 7 nm

The 7 nm chip used the 45 nm break-even, 0.39 us. Ours for ASAP7 at 27 C is 5.9 us, 0.43 us at 85 C (`data/techpacks/asap7.yaml`). J/token on `nw7_vlsr` rises 0.07%. It does not matter.

## 6. Long package wires

Elmore's delay lets an edge arrive faster than light. Solved as a line with resistance, inductance and reflections, and held to an open eye. Rates in Gb/s, with an 8 GHz limit in the design:

| Wire | Length | Elmore | Solved | At 8 Gb/s |
|---|---|---|---|---|
| Organic, C4 | 2, 4 mm | 8.1, 8.3 | 9.4, 8.6 | holds |
| Organic, C4 | 8 mm | 8.2 | 6.7 | **fails** |
| Organic, C4 | 15 mm | 8.1 | 3.0 | **fails** (eye) |
| RDL interposer | 4 mm | 8.1 | 8.6 | holds |
| RDL interposer | 6, 8 mm | 8.1, 8.1 | 7.4, 6.4 | **fail** |
| Silicon, HBM route | 2, 4 mm | 8.1, 8.0 | 7.8, 7.99 | **fail**, by 3% and 0.1% |
| Silicon bridge, and the default | up to 4 mm | 8.1 to 8.2 | 8.3 to 8.5 | holds |
| Silicon bridge, and the default | 6, 8 mm | 7.5, 6.6 | 7.0, 6.2 | failed already |

`nw45_vlsr` uses the default wire at 4 mm and keeps its result. The engine allows one bit in flight, so flight time costs rate; a link that forwards its clock would only have to keep the eye.

## 7. Rack

- **Latency** (`nvlink5_latency`). 6.76 us per extra GPU came from four A100s. Fitted on two GB200 points (128 bytes, 2 and 64 GPUs) it is 2.31 us. On the other 112 ring points the median error goes from 141% to 12%, worst 64%
  at 4 MB. The tree gets worse, 53% to 65%: measured, it grows with the GPU count, not its logarithm. All-to-all of 64 KiB on 64 chips: 352 to 121 us, but that scales an A100 shape and was not measured.
  `arch_scale --latency gb200` reads the measured curves and is the better choice where they exist.
- **Switches** (`switch_chips`). 18 for 72 GPUs, as NVIDIA states, against 41 derived. Power 15.3 to 7.6 kW, still our assumption: scaled by lanes from a switch whose lanes run at half the rate, so possibly twice that.

## 8. Optics

A measured ring (Yuan et al., Nature Communications 2024) loses 6.9 dB at its working point, not 2, and its heater needs 39 mW per pi, not 19.5. Clocking and digital circuits, 3.3 pJ/bit in TeraPHY at 25 Gb/s, were missing.
A link built from parts at 112 Gb/s: 2.97 to 6.79 pJ/bit. Co-packaged links in the field state about 6.3. The rack's optical links start from measured engines, so only laser and heater move: 5.70 to 6.04.
TeraPHY's figure is an older process at a quarter of the rate; per bit it should fall at 112.

## 9. Heat between bonded dies

| Two 50 W dies, 100 mm2 | Layer, mm2K/W | Hotter die |
|---|---|---|
| Microbumps, packaging comparison | 26 | 91.4 C |
| Microbumps, IBM at 50 um | 8.0 | 82.4 C |
| Hybrid bond, packaging comparison | 0.15 | 78.5 C |
| Hybrid bond, imec, 17% copper | 0.95 | 78.9 C |

Hybrid bonding's advantage falls from 12.9 to 3.5 C. The 26 and 0.15 are only in the packaging comparison (`physical/packaging/thermal.py --bonds measured`). The engine's own stacks use 5.0 for both kinds,
which is fair for microbumps and five times too high for a hybrid bond; `bond_heat: measured` replaces it.

In the engine, `nw45_vlsr` with its package swapped, HotSpot solving every die, 16 users:

| Package | Bond layer, mm2K/W | Hottest die |
|---|---|---|
| Hybrid bond (SRAM die over logic, HBM beside) | 5.0 today | HBM base, 55.4 C |
| Same | 0.95 measured | HBM base, 55.4 C (logic 44.8 to 44.4) |
| Microbumps (HBM on the logic die) | 5.0 today | logic, 77.7 C |
| Same | 8.0 measured | logic, 78.0 C |

Tok/s do not move. The microbump package is refused in both cases for a reason that has nothing to do with the bond: how the HBM's power splits between base and core dice is not qualified.

Imec's microbump figure (4.2) comes from the audit; we did not read the paper.

## Also corrected

`examples/chips/a100_class.yaml` said a fitted matrix efficiency was included. None is; the comment now says so.

## 10. A torus in the rack

`vlsr rack --topology torus2d:8x8`, `torus3d:4x4x4+ocs`, `torus2d:16x16@v5e` and so on (`vlsr/torus.py`). No default names one. Reductions and gathers cut the data into one part per axis and use every axis at once, both ways round each ring, as
Google counts it. All-to-all goes the shortest way, one axis after another, and takes the time of the busiest link; walking every route gives the same loads. Every link crossed costs a transmitter and a receiver, all lanes stay on, and there is no switch. TPU v4 and
v5p links that leave a 4x4x4 cube are optical, through 48 circuit switches of at most 108 W for 64 cubes.

**Checks.** ASTRA-sim, told to do the same thing (one direction, one axis after another): every stored torus run for reductions and gathers matches within 0.01%. Its torus all-to-all is a different algorithm. Against measurements, ours is always the faster:

| Measurement | Measured | Ours |
|---|---|---|
| TPU v5e, all-gather of 34 MB over 4 chips in a line (How to Scale Your Model, part 3) | 680 us | 562 us |
| Same, 128 KB in all | about 8 us | 5.2 us |
| TPU v4, all-to-all, 4x4x8 and 4x8x8 (Jouppi et al., ISCA 2023, Fig. 6) | 40.0, 39.6 GB/s a chip | 50, 50 |
| Trainium2, 16 chips, all-reduce (trn2-bench) | 325 GB/s leaving a chip | 512 |
| Trainium2, 16 chips, all-to-all | 84 GB/s leaving a chip | 240 |

Google's own ideal for the third row is 41.7, so its links carry about 83% of their nominal 50 GB/s in payload. Trainium's all-to-all is a software result far below its links. **Hop latency stays a rule of thumb:** 1 us. We found no measurement of one hop; the 8 us over
3 hops above says it could be nearly 3 with software.

**Qwen4-35B-A3B, one expert set over 64 of our chips, 900 GB/s a chip each way on all three.** Chip steps are the stored ones of the engine of December 22; made again on December 26, the torus rows cost 1 mJ more and the order is the same. Switched times are published GB200 ones.

| | Full port: tok/s | mJ/token | of it switches | One eighth: tok/s | mJ/token | of it switches |
|---|---|---|---|---|---|---|
| Switched, 41 chips for 72 (derived) | **59,870** | 305 | 225 | **58,875** | 103 | 32 |
| Switched, 18 chips (published) | **59,870** | 193 | 112 | **58,875** | 93 | 21 |
| Torus 8x8 | 58,932 | 81 | 0 | 56,799 | 73 | 0 |
| Torus 4x4x4, copper | 59,560 | **81** | 0 | 57,912 | **72** | 0 |
| Torus 4x4x4, optical switches | 59,560 | 90 | 1 | 57,912 | 75 | 1 |

- **Speed: the switch wins, by 0.5 to 1.6% at full port and 1.6 to 3.5% at an eighth.** All-to-all is the switch's best case. With hops of 2.7 us it wins by 5 to 7% and 6 to 9%.
- **Energy: withdrawn.** The table gives the torus 2.1 to 3.8 times less at full port, but leaves out its routers while the switches are priced as whole products. See point 5 at the top.
- **Shrinking the port narrows it.** A switched rack at an eighth takes 93 to 103 mJ, close to the torus's 81 at full port. The mistake is a full port on a switch, more than the switch itself.
- **What this rests on:** switch power. NVIDIA publishes none. We scale a 747 W, 256-lane InfiniBand switch by lanes: 374 W a chip for the older switch, 420 W for the newer, always on whatever the load. The routers of the torus are not in the table at all.
- The torus has no software overhead and the switched times do, which favours the torus. Copper is assumed to reach every link in the rack, wraparounds included.

## 11. What two reviews found

**One corner for the whole die** (`corner`). Which corner each of our numbers used:

| Number | Corner |
|---|---|
| Matrix arrays, 2.254 and 3.138 ns; vector lanes | typical, 1.1 V, 25 C |
| SRAM, 2.0 ns | typical, 1.0 V, 25 C (its shortest period there is 1.953) |
| Controller bus | slow, 0.99 V, 125 C |
| Special-function unit; the routed loader column | slow library |
| Every energy | typical |
| 7 nm blocks | typical, except the clock-gate and power-gate rows that say otherwise |

With the bus's own factor, 1.92, on the rest: 624.0 to **388.6** tok/s at 16 users, 331.5 to 195.1 at one, 778.8 to 456.2 at 64. This is what the review found by another route.

*Why the slow library says 3.5 and not 1.92.* Not wires, and not the block. In the library files themselves an inverter at fanout 4 slows 3.1 times, a full adder 3.4 and an XOR 3.7. Our SPICE, on the low-threshold FreePDK45 cards the bus was sized with, gives 1.95 at 0.99 V and 125 C, and 2.02 at the library's own 0.95 V, so the supply is not
the reason either. The transistors are. NanGate45's typical inverter takes 22.1 ps where our cards take 11.5. A transistor with a higher threshold is slower to begin with and loses more when the supply and the mobility fall. So the bus and the arrays are not in the same process today, whatever corner we name. `slow_library`
applies 3.5 to the arrays, lanes and SRAM: 219.8 tok/s at 16 users. We use 1.92 in "everything" because it is the kinder one and the bus already has it.

**Expert storage** (`expert_weights: streamed`). A layer fetched 320.7 MB of experts before multiplying, into a die with 18.9 MB. The products now read their weights as they run. HBM returns requests out of order, so 256 KiB of buffer puts them back: 128 requests on each of 64 channels. It has to move HBM's full rate, more ports than SRAM macros
of that size have, so it is priced in flip-flops: 19 mm2, 0.2 pJ a byte. That assumes all channels refresh together; if not, it needs about 2 MB more, which does not fit. With Ramulator's HBM: 848.5 tok/s at 16 users where holding them gave 743.4, and 389.9 against 358.5 at one. On today's closed form the option gives 880.7, because
streamed weights also escape the mispriced gather.

**SRAM on its own clock** (`sram_clock: array`). 500 MHz macros beside 318.7 MHz arrays, with no crossing charged. One access a port each array clock: 540.8 tok/s at 16 users, 640.1 at 64.

**Concurrent kernels.** With `dependencies: dataflow` the engine let products finish before their weights arrived. It now refuses a step whose fetch names no output, and accepts the same step with streamed experts. This is the one change that is not behind an option: the setting was already opt-in, and its answers for these models were impossible.

**Chiplets.** `split_chip` charged no silicon for die-to-die links. `link_area` (or `--link-area 0.10`) does; Chiplet Actuary (arXiv:2203.12268) assumes 10%. Saving in $ per token of two chiplets, 1 and 16 users: at 5 nm +5.2 and +2.5% become +2.2 and **-0.7%**; at 3 nm +6.5 and +3.8% become +3.1 and +0.2%; at 7 nm +0.7 and -2.2% become -1.1 and -4.1%.

**7 nm SRAM energy** (`node_sram_energy: published`). Our rule divides SRAM energy by 11 to 13 from 45 nm; Google's table divides an 8 KB read by 1.33 (10 to 7.5 pJ for 64 bits). With it `nw7_vlsr` goes from 73.7 to 74.1 mJ a token at 16 users. The token barely moves; a study of SRAM size at 7 nm would.

**A label.** `physical/power/operating_point.json` and `power_modes.json` called 0.95 V a "Liberty corner". It was typical SPICE at 25 C, which gives 0.908 of the clock; the 0.95 V library gives 0.286. The text now says so.

## 12. The height of the array, again

Everything on, 32,768 INT8 multipliers in each row, the bus held at the same width. Tok/s, and mJ per token at 16 users. Each shape has the fastest loader that fits.

| Array | Loader | 1 user | 16 users | 64 users | mJ, 16 | Held back at 16 by |
|---|---|---|---|---|---|---|
| 8 of 64x64 | skewed, 8 rows | 115.4 | 302.8 | 367.3 | 184 | arrays and local SRAM |
| **4 of 128x64** | skewed, 16 rows | **120.7** | **349.2** | **443.6** | 170 | arrays |
| 32 of 32x32 | skewed, 8 rows | 98.6 | 239.1 | 261.0 | 198 | local SRAM |
| 8 of 64x64 | tiles, 32 rows | 158.2 | 335.0 | 390.0 | 152 | local SRAM |
| **4 of 128x64** | tiles, 32 rows | **171.9** | **398.2** | **481.0** | **142** | the bus |
| 32 of 32x32 | tiles, 16 rows | 102.6 | 240.3 | 261.1 | 188 | local SRAM |

- **128 rows win with either loader, by 5 to 9% at one user, 15 to 19% at 16 and 21 to 23% at 64.** A weight-stationary array rereads its partial sums every R rows, 8 / R bytes a multiply. With SRAM held to one access an array clock the ports carry 2,048 bytes a clock, not 3,213, so the array waits for them below 128 rows, not below 82.
- The architects' review calls gaps under 15% a tie. By that rule 16 and 64 users are decided and one user is not. Without the slow corner the order at 16 users is the same: 763.6, 642.6 and 461.0 with tiles.
- We predicted 32x32 ahead. Loading no longer decides; partial sums do.
- 128x64 has not been laid out at this size, and neither have its loaders.

## What stays uncertain

- **tCCDR and the bank groups** are read from two papers and Ramulator, not from JESD270-4A itself, and Ramulator's row timings are guesses. The standard would settle the layout; only a datasheet settles 2 or 3 clocks.
- **How many requests our HBM controller holds.** With 64 and not 128, streams at a gap of 3 fall from 0.68 to 0.57 of the pins.
- **The skew registers, the stream buffer, the tiles' weight wiring and the wider bus are not laid out.** Registers take the arrays' own density, 50%; at 16 skewed rows the die misses by under 1%.
- **The corner.** Settled for the library since: [one_corner.md](one_corner.md). Every block was routed against its slow corner; the clock is 10.8 ns with today's pipelines and 6.8 with one more register in two of them.
- **Glitches in bf16**, switch power, and clocking energy at 112 Gb/s are borrowed or assumed, as said above.

## Reproduce

```
python -m pytest tests/test_engine_fixes.py tests/test_torus.py
RAMULATOR_PYTHON=<ramulator2>/python python physical/ramulator/hbm4_sweep.py run ramulator:3:page:128:read
python repro/torus_rack.py
```

A chip file with everything on adds `weight_load: {rows_per_cycle: 8, mode: broadcast}` and `bus_bytes_per_cycle: 16384` under `compute.arrays` (32 rows with `dot_tiles`), `timing: ramulator` under `memory.hbm`, and

```yaml
accuracy: {corner: slow, sram_clock: array, weight_load: skewed, expert_weights: streamed, array_drain: by_format, array_glitches: spice,
           hbm_controller_energy: by_activation, bus_repeaters: coupled, bus_cross_section: m8_m10, package_wires: solved}
```
