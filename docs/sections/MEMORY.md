# On-die memory in depth: where a bit's energy goes

A 16 MiB on-die SRAM pool is not one memory. It is about four thousand small macros, each a grid of six-transistor
cells, plus the wires that carry a word from whichever macro holds it to the pool's port. Reading one bit costs
energy in three places:

1. **inside the macro**: the cells, the bitlines they discharge, the sense amplifiers and the decoders;
2. **in the macro's own wires**, which the generated netlists leave out;
3. **on the H-tree**, the distribution network from the macros to the port.

The study estimates the three terms separately and compares representative circuits with ngspice. It uses a
hypothetical 45 nm pool to compare macro tilings and independently ported regions. The calculated intra-macro wire
increments, stream-specific H-tree energies and partial cache logic estimate are offline study results. A design
run uses the characterized macro table, configured distribution model and declared cache control costs.

Everything below is produced by one command from data in the repository:

```
python -m noblewoods.derivations.memory_depth --write-docs
```

It writes `data/derivations/memory_depth.json`, every table between the `BEGIN … (generated)` / `END …` markers,
and every figure in `docs/figures/memory/`. `tests/test_derivations_memory_depth.py` checks that the document, the
figures and the JSON agree and recomputes the hand cases. The wire estimate uses the geometry and technology
inputs directly. The macro table and silicon card retain their own characterization bases. The paired ngspice
runs come from `physical/openram/intra_macro_wires.py` (commands in §2.4).

Run the tagged SRAM example to see the evaluated capacity, service and energy. The cache traffic analysis uses
the pinned [HayStack counts adapter](../backends/HARDWARE_CACHE.md). The result identifies uncovered traffic and
retains its backing-tier charge when the adapter is unavailable.

```sh
noblewoods design examples/design/on_die_tagged_cache.yaml --detail --json-out tagged-cache.json
```

<!-- BEGIN SUMMARY (generated) -->
* **Intra-macro wires.** The bitline, wordline and control-net wire the netlists leave out adds 1-7.53 pJ per access to the 9 single-port macros, 36% (256 x 32) to 56% (1024 x 32) of the table's read energy; 96% or more of it is bitline. Array efficiency 35%-69%.
* **SPICE, w32_d512_b1_1rw, T = 1.484 ns, edge 5 ps:** the wires add 1.97 pJ per read and 2.45 pJ per write against 1.93 pJ estimated (measured / estimated 1.02, 1.27); clk->dout 0.534 -> 0.646 ns; sampled output bit in every read correct.
* **Delay, w32_d512_b1_1rw:** the wires slow clk->dout by 113 ps in ngspice; the hand estimate (the bitline's added charge to the output's trip through one cell) gives 87.1 ps.
* **Tiling.** In the 16 MiB pool the H-tree costs 5.6-16x the macro per bit for every shape admitted by the table's minimum periods. Lowest estimated energy w64_d512_b1_1rw without the intra-macro wires, w64_d512_b1_1rw with them.
* **H-tree, 1 region.** 0.931 pJ/bit of 1.05 (89%); balanced whole-word routing uses 88% of an ideal directional layer pair and each root arm needs 43,520 tracks, or 87,040 for arbitrary bank selections, against 50,004 ideal tracks of one layer across the cut. The steered address is 0.23 pJ/bit of it; a broadcast address for lock-step reads would be 0.0111.
* **16 regions:** distribution 0.2 pJ/bit, total 0.321, 22% of a layer pair.
* **Measured data on the tree.** Stream activity and the stated coupling factors put the 1-region tree at 0.8-0.918x the random-bit control; sizing its repeaters for the worst-case neighbour (Miller 2, which real weights do reach) costs 1.44x.
* **Tags (example 2 KiB, 32-way).** Lookup as charged 238 pJ: state read + write 138 + declared control 100. Derived compare + encode + LRU logic 7.59 pJ (18x less than the state array, 13x less than the budget).
<!-- END SUMMARY -->

## 1. The circuit: one OpenRAM bank

An OpenRAM 1.2.48 FreePDK45 macro ([OPENRAM.md](../backends/OPENRAM.md)) is one bank. Each column is a bitline
pair running past every row; each row is a wordline running past every column:

```
             VDD                           p_en_bar ──┤ precharge PMOS on bl and br
              │
   wl_k ──────┼──────────────── (one wordline per row, metal1, w per cell)
            ┌─┴─────────────┐
   bl ──────┤ access  6T    ├────── br        bl, br: metal2, h per cell, one pair per column
            │  Q ⟷ Q_bar   │                  N_bl cells on each bitline
            └───────────────┘
              ⋮  (rows)
   column mux ── sense amplifier (fires on s_en) ── dout flop
   write driver (fires on w_en)

   replica column: a bitline of cells that always store 0; it falls when a read starts and, through the delay
   chain, raises s_en. The macro times its own sense amplifier.
   sense amplifier: a cross-coupled latch joined to bl/br by PMOS isolation devices that are on until s_en.
```

A read: `wl_en` raises one data wordline and the replica wordline. In every column of the open row one bitline of
the pair discharges through the access and pull-down transistors of its cell. The replica bitline discharges
through two always-0 replica cells (the one on the replica wordline and the one in the selected row). When it has
fallen by about half the supply, the delay chain's first inverter trips and `s_en` fires, isolating the sense
amplifiers from the bitlines and latching them; until then each sense amplifier's latch node follows its bitline,
and `dout` follows the latch node. Precharge then restores every bitline that moved.

The cell and the wire it brings with it:

<!-- BEGIN CELL (generated) -->
| quantity | value | source |
|---|---|---|
| cell pitch along the wordline x along the bitline | 0.705 um x 1.345 um (0.948 um^2 per bit) | OpenRAM gds_lib/cell_1rw.gds boundary |
| pin layers bl / br / wl | m2 / m2 / m1 | GDS pin labels |
| bitline per cell: R / C | 4.8 ohm / 0.112 fF (M2) | tech card |
| wordline per cell: R / C | 3.83 ohm / 0.0523 fF (M1) | tech card |
| access / pull-down NMOS (W/L) | 135/50 nm, 205/50 nm (NMOS_VTG) | cell_1rw subcircuit |
| read current, bitline 1 -> 0.5 V | 84.3 uA (effective) | ngspice DC (ngspice-42) |
<!-- END CELL -->

The cell pitch is the GDS `boundary` shape OpenRAM itself tiles the array at, read by
`physical/openram/intra_macro_wires.py` from OpenRAM's own cell library; the pin labels give the layers. Per-µm wire
R and C are the silicon tech card's (`silicon/presets/45nm_ptm.yaml`: NanGate45 LEF `RESISTANCE RPERSQ`,
`CPERSQDIST`, `EDGECAPACITANCE`, OpenROAD `setRC`), taken at the quiet-neighbour total \(c = c_g + 2c_c\): a
bitline's neighbours are a supply stripe and its complementary bitline, which stays at the precharge level while
this one moves.

## 2. The wires inside a macro

OpenRAM's FreePDK45 netlists carry no wire parasitics, so the SPICE energies of the macro table are lower bounds
([OPENRAM.md](../backends/OPENRAM.md), "Not modelled"). How large is the missing term?

### 2.1 Energy, by hand

A bitline of \(N_\text{bl}\) cells is \(N_\text{bl}\,h\) of metal2; a wordline of \(N_\text{wl}\) cells is
\(N_\text{wl}\,w\) of metal1; a control net that spans the bank (`p_en_bar`, `s_en`, `w_en`, the column selects)
is \(N_\text{wl}\,w\) on the local routing layer (metal3). The counts include the replica and dummy rows and columns,
read from each generated netlist:

$$C_\text{BL} = N_\text{bl}\, h\, c_{M2},\qquad C_\text{WL} = N_\text{wl}\, w\, c_{M1},\qquad
C_\text{ctl} = N_\text{wl}\, w\, c_{M3}.$$

A capacitor that swings by \(\Delta V\) and is restored from a supply \(V\) draws \(C V \Delta V\).
This scenario charges one data bitline per column and one replica bitline at full swing, one data wordline,
and the precharge, sense or write-enable, and changed column-select nets. OpenRAM's parasitic-free 1 KiB
listing reports −0.011 V on the selected read-zero bitline at its measurement point
(`data/openram/runs/freepdk45_w32_d256_b1_1rw_spice/full_energy_tmin_full_timing.lis.gz`,
`v_bl_read_zero0`). Extending that swing across columns, writes and macro shapes is an assumption.

$$\Delta E = V^2\left[(N_\text{cols}+1)\,C_\text{BL} + C_\text{WL} + 3\,C_\text{ctl}\right].$$

A repeated access to the same column select removes one \(C_\text{ctl}V^2\) charging term.
The replica wordline is outside this single-wordline estimate.

<!-- BEGIN INTRA (generated) -->
| macro (words x bits) | rows x cols | cells on a bitline / wordline | bitline / wordline (um) | C bitline / wordline / control net (fF) | added E per access (pJ) | of which bitlines | table read E (pJ) [basis] | added / read | array efficiency |
|---|---|---|---|---|---|---|---|---|---|
| 256 x 32 | 64 x 128 | 67 / 131 | 90.1 / 92.4 | 7.51 / 6.85 / 9.6 | 1 | 96% | 2.83 [spice_full] | 36% | 52% |
| 512 x 32 | 128 x 128 | 131 / 131 | 176 / 92.4 | 14.7 / 6.85 / 9.6 | 1.93 | 98% | 3.78 [spice_full] | 51% | 58% |
| 1024 x 32 | 128 x 256 | 131 / 259 | 176 / 183 | 14.7 / 13.5 / 19 | 3.85 | 98% | 6.86 [spice_full] | 56% | 64% |
| 2048 x 32 | 256 x 256 | 259 / 259 | 348 / 183 | 29 / 13.5 / 19 | 7.53 | 99% | 16.4 [analytical_calibrated] | 46% | 69% |
| 256 x 64 | 128 x 128 | 131 / 131 | 176 / 92.4 | 14.7 / 6.85 / 9.6 | 1.93 | 98% | 4.89 [spice_full] | 40% | 35% |
| 512 x 64 | 128 x 256 | 131 / 259 | 176 / 183 | 14.7 / 13.5 / 19 | 3.85 | 98% | 7.73 [spice_full] | 50% | 65% |
| 1024 x 64 | 256 x 256 | 259 / 259 | 348 / 183 | 29 / 13.5 / 19 | 7.53 | 99% | 16.5 [analytical_calibrated] | 46% | 69% |
| 256 x 128 | 128 x 256 | 131 / 259 | 176 / 183 | 14.7 / 13.5 / 19 | 3.85 | 98% | 10.7 [spice_full] | 36% | 35% |
| 512 x 128 | 256 x 256 | 259 / 259 | 348 / 183 | 29 / 13.5 / 19 | 7.53 | 99% | 16.7 [analytical_calibrated] | 45% | 39% |
<!-- END INTRA -->

![Added wire energy against the macro's read energy](../figures/memory/intra_macro_wires.svg)

The added energy grows with the macro's bits (rows × columns), the parasitic-free SPICE energy more slowly: the
larger the macro, the larger the share the netlist leaves out.

### 2.2 Delay, by hand

An ideal open-ended distributed line with total \(R\) and \(C\) reaches 50% at about
\(0.38RC\). The first diffusion mode gives \(4RC\ln(8/\pi)/\pi^2\). This line-only delay
omits driver resistance and loads. See Table 4.7 in
[*Digital Integrated Circuits*, ch. 4](https://booksonweb.wordpress.com/wp-content/uploads/2011/11/digital-integrated-circuits-a-design-perspective-by-jan-m-rabaey.pdf#page=152).

The sense amplifier connects its latch to the selected bitlines through PMOS isolation devices, with
output inverters on the latch. If the output follows the discharging bitline through a trip near
\(V/2\), the added capacitance gives a lumped delay of
\(C_\text{BL}\int_{V/2}^{V} dV'/I_\text{cell}(V')\). The calculation integrates reciprocal current
from the DC bitcell sweep. The replica path has its own initial margin, distributed loads, and sense-enable
timing. Its relative delay requires those waveforms.

### 2.3 Where the simplifications break

<!-- BEGIN REGIME (generated) -->
Cell read current 84.3 uA (ngspice DC, effective over the full modeled swing), bitline wire 4.8 ohm per cell.

| sense swing dV | wire RC / discharge per row | rows where the wire RC is 10 % | rows where it equals the discharge | at the deepest characterized bitline |
|---|---|---|---|---|
| full swing trip (0.5 V) | 0.000307 | 326 | 3.26e+03 | 8% |
| low swing 100mV (0.1 V) | 0.0016 | 62.6 | 626 | 41% |
<!-- END REGIME -->

- **Wire RC.** In the constant-capacitance approximation, the ratio of distributed RC delay to
  cell discharge time grows linearly with the number of rows. The 100 mV case uses the sampled current over
  its own discharge interval.
- **Bitline swing.** A 100 mV drop at 1.0 V scales the bitline charging term by 0.1. Wordline and
  control costs retain their stated swing assumptions.
- **Quiet neighbours.** Opposite switching of the complementary bitline can increase the coupling load. The
  hand estimate and the SPICE ladder use ground-referenced quiet-neighbour capacitance. An explicit coupling
  sweep would be needed to quantify the extra term.

### 2.4 ngspice check

`physical/openram/intra_macro_wires.py` simulates netlists generated by the same OpenRAM 1.2.48 configuration as
the published table (`netlist_only = True`, its SPICE mode) in three variants:

- **base**: the netlist as generated;
- **wire**: a distributed RC ladder of one segment per cell on every bitline of the array and the replica column
  and on every wordline (segment R and C from the tech card, as above), the cells outside the main array lumped at
  the ladder's port, and each control net's wire lumped at the bank;
- **wire_bl**: the bitline and replica-bitline ladders only, to split the bitlines' share from the rest.

The 2 KiB (128 × 128 array) macro is checked with all wires and the 1 KiB (64 × 128) macro with the bitline ladders
alone. The wire inputs come from the geometry and technology card. These archived regressions use closely
related circuit assumptions and synthetic patterns. An independently locked measurement protocol is unavailable.

**Stimulus.** Ideal 1.0 V supply at 25 °C, TT FreePDK45 VTG cards (OpenRAM's own), clock period \(T\) at OpenRAM's
characterized minimum period of each macro, 50 % duty, input edges 5 ps, every input changed at the falling edge
before the rising edge that registers it, and a bench load of 0.2091 fF on each output. Cycles: two
idle, write the top address (the row farthest from the sense amplifiers) with 0101…, write address 0 with 1010…,
read both twice, write both with the opposite patterns, read both, idle. Every data bit flips between consecutive
reads. **Window.** The supply charge of each cycle from its registering clock edge to the next; the same waveform is
also integrated over windows moved by \(T/4\). **Strobe.** None for energy. For delay, the first 50 % crossing of
`dout[0]` after the registering clock's 50 % rise, for reads of 0, less \(T/2\): OpenRAM senses in the clock's
second half, and a read of 1 leaves `dout` high from precharge, so only falling outputs carry the timing. Each
read's `dout[0]` is checked against the written value at \(0.95\,T\). The window shift is
applied to the same waveform in every run. The longer period (\(1.5\,T\)) and slower input edge (20 ps) were run
on the parasitic-free 1 KiB macro only (its files are in `data/openram/intra_macro/`); their wired counterparts
were not completed, so the wire increment's sensitivity to period and edge is not yet shown. The increment (wire
minus base, same bench) is what is compared; the bench's absolute energies differ from the table's own OpenRAM
bench, whose stimulus differs.

For paired regeneration, set `OPENRAM_TECH` to the FreePDK45 directory from OpenRAM 1.2.48 and
give the generated SPICE netlists through `OPENRAM_NETLIST_DIR`. The archived macro configuration and
tool versions are in the corresponding `data/openram/runs/` entries. Generate a 32-bit, 1RW, one-bank macro
at each depth with the archived words-per-row geometry and name each top `sram_w32_d256` or
`sram_w32_d512`. Confirm geometry and netlist digests against the committed receipts when reproducing
the archived inputs. The versioned bench uses a directional read-zero delay and retains its own artifacts.

```bash
set -euo pipefail
: "${OPENRAM_TECH:?Set the OpenRAM FreePDK45 directory}"
: "${OPENRAM_NETLIST_DIR:?Set the directory with the two OpenRAM SPICE netlists}"
for depth in 256 512; do
    top="sram_w32_d${depth}"
    folder="runs/${top}"
    args=(--openram-tech "$OPENRAM_TECH" --netlist "$OPENRAM_NETLIST_DIR/$top.sp"
          --top "$top" --out "$folder")
    python physical/openram/intra_macro_wires.py "${args[@]}" --geometry-only
    python -m noblewoods.derivations.memory_depth --segments "$folder/geometry.json" "$folder/segments.json"
    case "$depth" in
        256) period=1.406; wired=wire_bl ;;
        512) period=1.484; wired=wire ;;
    esac
    python physical/openram/intra_macro_wires.py "${args[@]}" --period-ns "$period" --variant base
    python physical/openram/intra_macro_wires.py "${args[@]}" --period-ns "$period" --variant "$wired" \
        --segments "$folder/segments.json"
done
```

Each transient keeps its generated deck, netlist, cards and receipt in a distinct run directory. The same
inputs in that directory cause a collision error. Add `--prepare-only` for a dry run in a separate output
directory. Compare completed runs by giving the command the bench output directories with their run bundles intact.
The comparison checks the staged deck and cards, verifies the original netlist in the base arm, and rebuilds
the expected wired netlist from that base and the declared RC before admitting a pair.

```bash
python -m noblewoods.derivations.memory_depth --out runs/memory_depth.json \
    --spice-runs runs/sram_w32_d256 --spice-runs runs/sram_w32_d512
```

Archived simulations took 26–61 minutes per arm.
Archived receipts lack deck and card hashes and pair only within the archived set. Their reported column-zero
minima cannot establish which bitline switched or when it crossed. The read strobe tests one bit on this address
and pattern sequence. Whole-bus timing, write coverage, disturb and wired minimum period remain unqualified.

<!-- BEGIN SPICE (generated) -->
| macro | T (ns) | edge (ps) | window | read E base / wire (pJ) | write E base / wire (pJ) | d read / d write (pJ) | predicted (pJ) | measured / predicted (read, write) | clk->dout base / wire (ns) | shallowest bitline minimum base / wire (V) | sampled output bit correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w32_d512_b1_1rw | 1.484 | 5 | +0T | 4.12 / 6.09 | 4.99 / 7.45 | 1.97 / 2.45 | 1.93 | 1.02, 1.27 | 0.534 / 0.646 | 0.0014 / 0.053 | yes |
| w32_d512_b1_1rw | 1.484 | 5 | +0.25T | 3.72 / 5.49 | 4.94 / 7.52 | 1.77 / 2.59 | 1.93 | 0.916, 1.34 | 0.534 / 0.646 | 0.0014 / 0.053 | yes |

Over 1 settings: read increment 1.02-1.02x the estimate, write 1.27-1.27x; moving the window by T/4 changes the read increment by -0.196 to -0.196 pJ (the spread of the wired macro's read cycles is 0.458-0.458 pJ). All sampled read bits match the written values: yes.
<!-- END SPICE -->

![ngspice increment against the hand estimate](../figures/memory/intra_macro_spice.svg)

**Delay.**

<!-- BEGIN DELAY (generated) -->
| macro | T (ns) | edge (ps) | added delay, hand: C_BL (V/2) / I_cell (ps) | clk->dout increase, ngspice, all wires (ps) | bitlines only: d read (pJ) / clk->dout increase (ps) |
|---|---|---|---|---|---|
| w32_d512_b1_1rw | 1.484 | 5 | 87.1 | 113 | – / – |
| w32_d256_b1_1rw (bitline ladders only) | 1.406 | 5 | 44.6 | – | 1.02 (bitline estimate 0.969) / 63 |
Hand / ngspice, bitlines only: 0.708-0.708. Hand / ngspice, all wires: 0.774-0.774.

| receipt | basis | comparison status |
|---|---|---|
| freepdk45_w32_d256_b1_1rw.spice_base_T1.406_e20_w0.json | legacy archive | unpaired (no matching base or wired arm) |
| freepdk45_w32_d256_b1_1rw.spice_base_T1.406_e5_w0.json | legacy archive | paired |
| freepdk45_w32_d256_b1_1rw.spice_base_T2.109_e5_w0.json | legacy archive | unpaired (no matching base or wired arm) |
| freepdk45_w32_d256_b1_1rw.spice_wire_bl_T1.406_e5_w0.json | legacy archive | paired |
| freepdk45_w32_d512_b1_1rw.spice_base_T1.484_e5_w0.json | legacy archive | paired |
| freepdk45_w32_d512_b1_1rw.spice_wire_T1.484_e5_w0.json | legacy archive | paired |
<!-- END DELAY -->

The shifted window attributes some precharge to a neighboring cycle. The measured supply energy also
includes changes in the circuit's internal switching and drive. The bitline-only and all-wire measurements
used different macro shapes. Their difference cannot isolate the wordline and control contribution.

## 3. Tiling a 16 MiB pool

OpenRAM builds one subarray per bank: the bitlines span every row and the wordlines every column
([OPENRAM.md](../backends/OPENRAM.md), "Multi-bank macros are composed"). CACTI 7 instead partitions each bank into
mats of short subarrays (`Ndwl` wordline and `Ndbl` bitline divisions, `Nspd` sets per wordline) and picks the
partition its cost function prefers. The two tables below compare them.

**The pool.** The compute tile's 16 MiB pool (`noblewoods/presets/tile_derivations.py`) targets 65,536 bits per
cycle at 0.5 GHz from one H-tree region. For every characterized single-port macro shape the pool is rebuilt with
that macro: area from the layout, macro read energy from the table, H-tree energy from
`openram.htree_distribution` at the resulting area (the evaluator's own path), and §2's wire energy added per bit
(\(\Delta E / \text{word bits}\)). The parasitic-free macro table screens shapes against a 2 ns minimum period.
The wire increment is an energy sensitivity on that screen. A wired macro requires its own minimum-period
characterization at the target load before it can be accepted at 0.5 GHz. \* marks the lowest energy estimate
under the table model. † marks the lowest estimate after adding the wire energy sensitivity.

<!-- BEGIN TILING (generated) -->
| macro (words x bits) | rows x cols | macros | pool area (mm²) | macro pJ/bit [basis] | H-tree (mm) | H-tree pJ/bit | total pJ/bit | + intra-macro wires pJ/bit | total with wires | array efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 x 32 | 64 x 128 | 16384 | 244 | 0.0883 [table:spice_full] | 15.6 | 1.37 | 1.46 | 0.0314 | 1.49 | 52% |
| 512 x 32 | 128 x 128 | 8192 | 219 | 0.118 [table:spice_full] | 14.8 | 1.27 | 1.39 | 0.0603 | 1.45 | 58% |
| 1024 x 32 | 128 x 256 | 4096 | 200 | 0.214 [table:spice_full] | 14.1 | 1.2 | 1.41 | 0.12 | 1.53 | 64% |
| 2048 x 32 | 256 x 256 | excluded: 0.5 GHz exceeds the macro's characterized maximum 0.491 GHz (min period 2.038 ns); use smaller macros or a lower clock | | | | | | | | |
| 256 x 64 | 128 x 128 | excluded: 0.5 GHz exceeds the macro's characterized maximum 0.492 GHz (min period 2.031 ns); use smaller macros or a lower clock | | | | | | | | |
| 512 x 64 * † | 128 x 256 | 4096 | 196 | 0.121 [table:spice_full] | 14 | 0.931 | 1.05 | 0.0601 | 1.11 | 65% |
| 1024 x 64 | 256 x 256 | excluded: 0.5 GHz exceeds the macro's characterized maximum 0.471 GHz (min period 2.121 ns); use smaller macros or a lower clock | | | | | | | | |
| 256 x 128 | 128 x 256 | excluded: 0.5 GHz exceeds the macro's characterized maximum 0.305 GHz (min period 3.281 ns); use smaller macros or a lower clock | | | | | | | | |
| 512 x 128 | 256 x 256 | excluded: 0.5 GHz exceeds the macro's characterized maximum 0.451 GHz (min period 2.216 ns); use smaller macros or a lower clock | | | | | | | | |
| 1024 x 128 | 256 x 512 | excluded: 0.5 GHz exceeds the macro's characterized maximum 0.339 GHz (min period 2.953 ns); use smaller macros or a lower clock | | | | | | | | |
| 256 x 256 | 256 x 256 | excluded: 0.5 GHz exceeds the macro's characterized maximum 0.468 GHz (min period 2.138 ns); use smaller macros or a lower clock | | | | | | | | |
<!-- END TILING -->

![Pool energy per bit by macro shape](../figures/memory/tiling.svg)

The intuition: every bit read crosses the H-tree, whose length is \(\sqrt{A}\) of the pool. A shape that packs
more cells per mm² shortens the tree for every bit, which outweighs a cheaper macro access. The intra-macro wires
move totals by a few percent and change the ranking only where two shapes were within that.

**CACTI's choice.** The [CACTI 7 analytical tool](https://github.com/HewlettPackard/cacti#readme) takes capacity,
port geometry and technology as inputs. In the recorded 45 nm ITRS-HP runs (`data/cacti/cacti7_45nm.json`),
it partitions the arrays into mats with shorter bitlines. The reported area fractions and energy splits are a
model comparison across different process and layout assumptions. The recorded bitline-plus-precharge share is
38–82% for the 8 and 64 KiB rows. The H-tree accounts for 55–92% in the 1 and 16 MiB rows shown below. The 16 MiB CACTI
fixtures model a 256-bit access. The pool study targets a 65,536-bit aggregate port, so these results
compare partitioning and reported energy shares across models.

<!-- BEGIN CACTI (generated) -->
| CACTI run | Ndwl | Ndbl | Nspd | area efficiency | bitline + precharge share of read | H-tree share | read (pJ) |
|---|---|---|---|---|---|---|---|
| cacti_8KB_w64_1rw_b1 | 2 | 2 | 4 | 73.7% | 69% | 0% | 5.29 |
| cacti_8KB_w64_1rw1r_b1 | 2 | 2 | 4 | 72.2% | 67% | 0% | 6.5 |
| cacti_8KB_w256_1rw_b1 | 2 | 2 | 1 | 62.9% | 41% | 0% | 9.06 |
| cacti_8KB_w256_1rw1r_b1 | 2 | 2 | 1 | 57.9% | 38% | 0% | 11.7 |
| cacti_64KB_w64_1rw_b1 | 2 | 2 | 16 | 84.4% | 82% | 0% | 29 |
| cacti_64KB_w64_1rw1r_b1 | 2 | 2 | 16 | 83.9% | 79% | 0% | 36.2 |
| cacti_64KB_w256_1rw_b1 | 2 | 2 | 4 | 77.9% | 57% | 0% | 41.7 |
| cacti_64KB_w256_1rw1r_b1 | 2 | 2 | 4 | 74.8% | 53% | 0% | 54.7 |
| cacti_1024KB_w64_1rw_b1 | 4 | 16 | 32 | 78.2% | 35% | 57% | 67.7 |
| cacti_1024KB_w64_1rw1r_b1 | 4 | 16 | 32 | 78.3% | 20% | 74% | 143 |
| cacti_1024KB_w256_1rw_b1 | 2 | 16 | 8 | 67.5% | 26% | 55% | 180 |
| cacti_1024KB_w256_1rw1r_b1 | 2 | 8 | 8 | 73.2% | 29% | 58% | 367 |
| cacti_16384KB_w256_1rw_b16 | 2 | 8 | 8 | 71.6% | 12% | 84% | 735 |
| cacti_16384KB_w256_1rw_b32 | 2 | 4 | 4 | 70.6% | 11% | 86% | 726 |
| cacti_16384KB_w256_1rw_b64 | 2 | 2 | 4 | 83% | 12% | 85% | 680 |
| cacti_16384KB_w256_1rw_b128 | 2 | 2 | 2 | 79.8% | 6% | 92% | 658 |
| cacti_16384KB_w256_1rw_b256 | 2 | 2 | 2 | 76.5% | 3% | 95% | 675 |
<!-- END CACTI -->

## 4. The distribution H-tree

### 4.1 Geometry

A region of side \(S\) holds \(N\) equal macros. The tree splits the longer side first; a split of a side \(a\) puts
the two children's centres \(a/4\) from the parent's, so each of the \(\lceil\log_2 N\rceil\) binary levels adds
one arm of \(a/4\) to every root-to-leaf path and \(2^j\) arms at level \(j\). For a square with \(N = 4^L\) leaves
(\(L\) H-levels, as in [the clock tree](../backends/CLOCK_TREE.md)):

$$\ell_\text{root→leaf} = S\,(1 - 2^{-L}),\qquad \ell_\text{tree} = \tfrac32\,S\,(2^L - 1).$$

The backend's `htree_distribution` uses \(\ell = S\): slightly long for many leaves, up to 2× long for four.

### 4.2 Bits on the tree, and the wire it needs

An active bank sends a whole word. The balanced scheduling contract assigns at most
\(\lceil N_\text{active}/2^j\rceil\) active banks to each subtree at level \(j\). The study allocates
one data and address lane bundle per simultaneous word, with the address width from the region's capacity.
The arbitrary-selection width of each arm is bounded by the smaller of the region's active-bank target
and the banks installed below that arm. At one region, all 1,024 active banks fit below one root arm and
would require 65,536 data tracks before the steered address. Balanced routing needs 43,520 tracks per root
arm including addresses. The ideal cut has about 50,000 tracks on a single directional layer at 0.28 µm pitch.
This is a geometry bound. Actual track supply depends on power, clocks, memory pin access, blockages and
the routing stack. Layer-pair area averages the demand across two ideal directional layers.

### 4.3 Energy and delay

Per bit, the data wire is `characterize_link(kind="wire_2d")` on the semi-global layer at \(\ell\): a repeated line
whose repeaters are the minimum-energy design that meets the clock (the same sizing objective as every link in the
project), charged \(E = E_\text{fixed} + \alpha E_\text{sw}\), \(E_\text{sw} = \tfrac12 C_\text{sw} V^2(1+s)\).
The steered address adds \(a/w\) of that. If instead all active macros read the same row in lock step (a weight
stream), one address is broadcast over the whole tree once per cycle.

**By hand.** Most of a repeated line's energy is the wire's own charge: a bit that toggles with probability
\(\alpha\) moves \(c\,\ell\) through \(V\) at a cost of \(\tfrac12 c\,\ell\,V^2\), so

$$E_\text{wire} \approx \tfrac{\alpha}{2}\, c\,\ell\, V^2 .$$

The repeaters add their own input and output capacitance and short-circuit current on top. The last column of the
table compares the model with this hand value; the gap is the repeaters' share, larger on the longest tree (more,
larger repeaters to meet the clock) and on the shortest (fixed driver and receiver cost). The model's repeated-line
delay and energy are checked against ngspice over full sweeps in `results/silicon_validation.json`
([01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md](../01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md)); §4.5 repeats that
comparison at the model's square-side proxy lengths.

**Regions.** Splitting the pool into \(R\) regions, each with its own port (the tile preset's
`distribution_regions`), divides every length by \(\sqrt R\) and the bits per region by \(R\):

Repeater sizes, whole-word rounding, address width and fixed gate costs also affect the trend.

<!-- BEGIN HTREE (generated) -->
Pool: 16 MiB of 4096 x 4 KB macros, target 65536 bits per cycle from 1024 active macros at 0.5 GHz, macro area 196 mm², macro read 0.121 pJ/bit; tree on M6 (pitch 0.28 um), random data (activity 0.5).

| regions | macros / region | region side (mm) | levels | root-to-leaf exact / model (mm) | tree length per track (mm) | distribution pJ/bit (model) | of which steered address | broadcast address instead | latency (ns) | balanced wire area / region (mm²) | fraction of an x+y layer pair | root arm tracks balanced / arbitrary / ideal capacity | total pJ/bit | data wire pJ/bit: model / hand (wire charge only) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | 14 | 12 | 13.8 / 14 | 1.32e+03 | 0.931 | 0.23 | 0.0111 | 1.62 | 347 | 88% | 43520 / 87040 / 50004 | 1.05 | 0.701 / 0.549 |
| 4 | 1024 | 7 | 10 | 6.78 / 7 | 326 | 0.408 | 0.0935 | 0.00983 | 1.61 | 43 | 44% | 10624 / 21248 / 25002 | 0.529 | 0.315 / 0.275 |
| 16 | 256 | 3.5 | 8 | 3.28 / 3.5 | 78.8 | 0.2 | 0.042 | 0.00955 | 0.883 | 5.4 | 22% | 2592 / 5184 / 12501 | 0.321 | 0.158 / 0.137 |
| 64 | 64 | 1.75 | 6 | 1.53 / 1.75 | 18.4 | 0.0994 | 0.0189 | 0.00908 | 0.438 | 0.697 | 11% | 632 / 1264 / 6250 | 0.22 | 0.0805 / 0.0687 |
| 256 | 16 | 0.875 | 4 | 0.656 / 0.875 | 3.94 | 0.0501 | 0.00845 | 0.00805 | 0.202 | 0.0943 | 6% | 154 / 308 / 3125 | 0.171 | 0.0416 / 0.0343 |
| 1024 | 4 | 0.438 | 2 | 0.219 / 0.438 | 0.656 | 0.0254 | 0.00373 | 0.00559 | 0.0807 | 0.0138 | 4% | 75 / 75 / 1562 | 0.146 | 0.0217 / 0.0172 |
<!-- END HTREE -->

![H-tree energy and wire area against regions](../figures/memory/htree_regions.svg)

The pool target corresponds to 4.096 TB/s before timing and routing limits. The port-to-port path includes
consumer address launch and steering, bank decode and wired SRAM access, data selection and steering, repeated
transport, and capture at the consumer. The one-region archived repeated-wire delay is 1.81 ns. Adding the winning
macro's 0.672 ns bare clk-to-dout gives about 2.48 ns for those two serial terms alone, under their own model
conditions, against the nominal 2 ns cycle. Pipelining or overlap would require explicit register cuts, their timing
and energy, and a schedule that enforces locality and fits the consumer's intake. The region estimates cover local
ports, with no qualified route or end-to-end service rate.

### 4.4 On real data

The table above charges random bits (\(\alpha = 0.5\), Miller factor 1). Real tensors toggle less, and their
neighbouring lanes switch together or against each other at measured rates. The weight toggle probabilities and
energy Miller factors come from the same word-contiguous, line-topology samples in
`data/derivations/link_coupling.json`. The KV and activation rows use the combined Qwen3-0.6B and SmolLM2-135M
activity in `data/derivations/link_activity.json` and assume independent-neighbour coupling (Miller 1).
The repeaters stay sized for the clock at Miller 1 in the stream rows, so only the estimated
energy moves; the address stays at the control. The last row resizes a repeated wire at the maximum Miller factor of 2,
which real weights do reach ([link_coupling.md](../derivations/link_coupling.md), §6).

<!-- BEGIN HTREE_REAL (generated) -->
| stream | toggle probability | energy Miller factor | 1 region: pJ/bit (x control) | 16 regions: pJ/bit (x control) |
|---|---|---|---|---|
| random-bit control | 0.5 | 1 | 0.931 (1) | 0.2 (1) |
| weight int8 | 0.4994 | 0.8115 | 0.854 (0.918) | 0.181 (0.904) |
| weight fp8_e4m3 | 0.4214 | 1.088 | 0.851 (0.914) | 0.183 (0.913) |
| weight bf16 | 0.3595 | 1.037 | 0.745 (0.8) | 0.158 (0.791) |
| kv_cache bf16 | 0.3753 | 1 (not measured) | 0.756 (0.812) | 0.161 (0.803) |
| activation bf16 | 0.3917 | 1 (not measured) | 0.779 (0.837) | 0.166 (0.829) |
| random bits, repeaters sized for the worst-case Miller factor 2 | 0.5 | 1 | 1.34 (1.44), 1.62 ns | 0.213 (1.06), 1.45 ns |

Energy changes from random control in pJ/bit, at fixed sizing and address energy.

| regions | stream | activity only Δ | Miller only Δ | interaction Δ |
|---|---|---|---|---|
| 1 | weight int8 | -0.000841 | -0.075923 | +0.000091 |
| 1 | weight fp8_e4m3 | -0.110170 | +0.035484 | -0.005578 |
| 1 | weight bf16 | -0.196933 | +0.014822 | -0.004165 |
| 1 | kv_cache bf16 | -0.174786 | +0.000000 | +0.000000 |
| 1 | activation bf16 | -0.151799 | +0.000000 | +0.000000 |
| 16 | weight int8 | -0.000190 | -0.018981 | +0.000023 |
| 16 | weight fp8_e4m3 | -0.024848 | +0.008871 | -0.001395 |
| 16 | weight bf16 | -0.044417 | +0.003706 | -0.001041 |
| 16 | kv_cache bf16 | -0.039422 | +0.000000 | +0.000000 |
| 16 | activation bf16 | -0.034237 | +0.000000 | +0.000000 |
<!-- END HTREE_REAL -->

![H-tree energy on real data](../figures/memory/htree_real_data.svg)

The int8 estimate moves mainly through coupling at nearly constant activity. For FP8 and BF16
weights, lower activity outweighs higher coupling. The KV and activation rows use the assumed Miller factor,
so their changes come from activity alone. The stream data does not specify physical bank-to-lane placement
through the levels of the tree.

### 4.5 Repeated-wire circuit comparison

The archived comparison uses the square-side proxy and two sizing passes. The nominal analytical arm uses the
committed device model. The SPICE arm refits the device model and sizes again before simulation. This comparison
covers a repeated wire with a quiet-neighbor load and analytically supplemented boundary flop energy.

To generate a fixed-size comparison, run
`python -m noblewoods.derivations.memory_depth --htree-spice runs/htree-wire`. It uses the geometric
root-to-leaf lengths, one TT analytical sizing per length and neighbor condition, and runs that same sizing in
SPICE. It writes the deck, device card digests, sizes, measurement windows and raw results. The
opposite-switching arm drives an explicit neighboring line for the maximum-coupling case. Add `--prepare-only`
to produce decks without simulation. Both modes cover a wire and loaded receiver, with no tree branch loading
or boundary flops.

<!-- BEGIN HTREE_SPICE (generated) -->
M6, 0.5 GHz, activity 0.5, 1 V, meet-clock repeaters; ngspice-42.

| regions | square-side proxy (mm) | energy nominal / refitted ngspice (pJ/bit) | ratio | delay nominal / refitted ngspice (ns) | ratio |
|---|---|---|---|---|---|
| 16 | 3.5 | 0.1581 / 0.1565 | 1.01 | 0.883 / 0.978 | 0.902 |
| 1 | 14 | 0.7008 / 0.6953 | 1.01 | 1.62 / 1.81 | 0.893 |

This archived comparison uses separate sizing passes, quiet neighbors and a single repeated wire. Its energy includes analytic boundary flop terms.
<!-- END HTREE_SPICE -->

**Where the repeated-wire model breaks.** The delay is Elmore on lumped stages with the alpha-power device fit; its
guard band is set from the ngspice sweeps of `results/silicon_validation.json`. Neither it nor the ngspice bench
models inductance, which matters once a segment's \(L/R\) time approaches its edge rate, nor crosstalk delay beyond
the Miller factor the line is sized for (§4.4's last row).

## 5. Cache tags

The tagged cache tier ([HARDWARE_CACHE.md](../backends/HARDWARE_CACHE.md), `noblewoods/cache_tier.py`) keeps, per
set, every way's tag, a valid and a dirty bit and an exact LRU rank, in OpenRAM macros of `tag_word_bits`:

$$t = A - \log_2 S - \log_2 L,\qquad s = W\,(t + 2 + \lceil\log_2 W\rceil),\qquad
n_\text{state} = \lceil s / w_\text{tag}\rceil,$$

for an \(A\)-bit address, \(S\) sets, \(L\)-byte lines, \(W\) ways. A lookup reads and writes back the
\(n_\text{state}\) state words and adds a declared control budget for tag comparison, way selection, LRU update and
routing; in the example (`examples/design/on_die_tagged_cache.yaml`) that budget is an exploratory input.

**The logic, by hand.** The compare, hit-encode and LRU logic can be priced from the tech's own device units. A
minimum gate of logical effort \(g\) presents \(g\,C_0\) per input and has the output parasitic \(p\,\gamma\,C_0\),
with \(C_0\) and \(\gamma\) the calibrated unit-inverter input and diffusion capacitances
(`silicon/presets/45nm_freepdk45_vtl.calibration.yaml`) and \(g\), \(p\) from Sutherland, Sproull and Harris,
[*Logical Effort*, ch. 1, Tables 1.1–1.2](https://www.eng.utah.edu/~cs6710/handouts/Sutherland_Ch1.pdf#page=7) (NAND\(_n\) \((n+2)/3\), NOR\(_n\) \((2n+1)/3\),
multiplexer 2, XOR2 4) and Table 1.2 (parasitic delay: NAND\(_n\) and NOR\(_n\) \(n\), \(n\)-way multiplexer
\(2n\), XOR 4, in units of \(p_\text{inv}\)). Per way: \(t\) XNOR2 into an AND tree (NAND2 + inverter per merge);
each AND reduction includes the valid bit; the hit encoder: \(\lceil\log_2 W\rceil\) ORs of \(W/2\) match lines; the counted LRU subtotal: per way an \(r\)-bit rank
comparison (\(r\) XNOR2, \(2r\) NAND2), an \(r\)-bit incrementer and \(r\) 2:1 multiplexers. Every node is
charged as toggling with probability \(\alpha = 0.5\) and dissipating \(\alpha C V^2/2\). This hypothetical
activity applies to the counted nodes. Real tag matches, rank updates and hazards depend on request order and
cache contents. The calculation covers only the listed logic gates and omits broadcast, routing, driver sizing,
rank selection, writeback enables and timing closure. The one-hot encoding assumes at most one valid match.
The evaluator charges the declared control budget.

<!-- BEGIN TAGS (generated) -->
| quantity | value |
|---|---|
| capacity, line, ways, sets | 2048 B, 64 B, 32, 1 |
| address bits -> tag bits | 20 -> 14 |
| state bits per set (tag + valid + dirty + 5-bit LRU rank, per way) | 672 (11 words of 64 b); 4% of the data bits |
| tag/state macro read / write per word (pJ) [basis] | 4.89 / 7.7 [table:spice_full] |
| state read + write per lookup (pJ) | 138 |
| control budget per lookup, as declared (pJ) | 100 (Explicit exploratory control budgets for routing, tag comparison, way selection and LRU update.) |
| lookup as charged (pJ) | 238 |
| derived logic: tag compare / hit encode / LRU update (pJ) | 4.26 / 0.279 / 3.05 (activity 0.5, 1.1 V, C0 1.76 fF, 2614 gates) |
| state-array energy plus partial logic estimate (pJ) | 146 |
| one line read from the data macros (pJ) | 39.1 (8 x 4.89) |

| uniform activity | gate size multiple | counted-gate pJ/lookup |
|---|---|---|
| 0.0 | 1 | 0 |
| 0.0 | 2 | 0 |
| 0.5 | 1 | 7.59 |
| 0.5 | 2 | 15.2 |
| 1.0 | 1 | 15.2 |
| 1.0 | 2 | 30.4 |
<!-- END TAGS -->

![Tag lookup energy](../figures/memory/tags.svg)

The gate subtotal is conditional on the example and its gate loads. The activity and size sweep scales only
those counted capacitances. For the example's single
set, the state is one row spread over several 64-bit macros of the smallest characterized depth, nearly all of whose
rows are unused (the tier charges them as area and leakage). A register file would be the natural circuit for so
small a state; it is not characterized here. The tag overhead over line sizes and associativity:

<!-- BEGIN TAGSWEEP (generated) -->
| capacity | line (B) | ways | sets | tag bits | state bits / set | state / data |
|---|---|---|---|---|---|---|
| 2 KiB | 32 | 4 | 16 | 11 | 60 | 6% |
| 64 KiB | 32 | 4 | 512 | 26 | 120 | 12% |
| 2048 KiB | 32 | 4 | 16384 | 21 | 100 | 10% |
| 2 KiB | 32 | 32 | 2 | 14 | 672 | 8% |
| 64 KiB | 32 | 32 | 64 | 29 | 1152 | 14% |
| 2048 KiB | 32 | 32 | 2048 | 24 | 992 | 12% |
| 2 KiB | 64 | 1 | 32 | 9 | 11 | 2% |
| 64 KiB | 64 | 1 | 1024 | 24 | 26 | 5% |
| 2048 KiB | 64 | 1 | 32768 | 19 | 21 | 4% |
| 2 KiB | 64 | 4 | 8 | 11 | 60 | 3% |
| 64 KiB | 64 | 4 | 256 | 26 | 120 | 6% |
| 2048 KiB | 64 | 4 | 8192 | 21 | 100 | 5% |
| 2 KiB | 64 | 8 | 4 | 12 | 136 | 3% |
| 64 KiB | 64 | 8 | 128 | 27 | 256 | 6% |
| 2048 KiB | 64 | 8 | 4096 | 22 | 216 | 5% |
| 2 KiB | 64 | 32 | 1 | 14 | 672 | 4% |
| 64 KiB | 64 | 32 | 32 | 29 | 1152 | 7% |
| 2048 KiB | 64 | 32 | 1024 | 24 | 992 | 6% |
| 2 KiB | 128 | 4 | 4 | 11 | 60 | 1% |
| 64 KiB | 128 | 4 | 128 | 26 | 120 | 3% |
| 2048 KiB | 128 | 4 | 4096 | 21 | 100 | 2% |
| 64 KiB | 128 | 32 | 16 | 29 | 1152 | 4% |
| 2048 KiB | 128 | 32 | 512 | 24 | 992 | 3% |
| 2 KiB | 256 | 4 | 2 | 11 | 60 | 1% |
| 64 KiB | 256 | 4 | 64 | 26 | 120 | 1% |
| 2048 KiB | 256 | 4 | 2048 | 21 | 100 | 1% |
| 64 KiB | 256 | 32 | 8 | 29 | 1152 | 2% |
| 2048 KiB | 256 | 32 | 256 | 24 | 992 | 2% |
<!-- END TAGSWEEP -->

(The 64 KiB and 2 MiB rows use a 40-bit address; the 2 KiB rows the example's 20 bits.)

## 6. What is not included

- **One corner.** TT, 1.0 V, 25 °C for the macros and the wire check; the tag logic at the tech's nominal Vdd.
- **No via or contact resistance** in the bitline and wordline ladders, and no wire on the decoder's predecode
  lines or on the data bus between the column multiplexer and the flops.
- **Driver sizing for the added load.** The wordline drivers, control buffers and delay chain are OpenRAM's as
  generated for the parasitic-free netlist; a layout-aware flow would resize them.
- **The H-tree's routing area** is reported, not charged. Whether two semi-global layers over the pool are
  available is a floorplan decision.
- **Address and control activity** on the tree stay at the random-bit control; only data streams were measured.
- **Tag logic** is a logical-effort estimate (no synthesis, no wire), reported beside the declared budget.
