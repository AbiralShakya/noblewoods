# OpenRAM backend: characterized SRAM macros and on-chip SRAM levels

> This page records how the tables were made. The scripts it names under `physical/openram/`, `validation/sram/`,
> `third_party/openram/` and `third_party/cacti/`, and `tests/test_backend_openram.py`, are not part of this repository. The results ship as package data, so a VLSR run does not need them.

Stream `physical-openram`. Replaces the old SRAM constant (`e_sram_bit_pj_nom = 0.065 pJ/bit`,
miscited as Horowitz) with SRAM macros that OpenRAM compiled, laid out and characterized
in FreePDK45, and gives the evaluator a function that derives an on-chip SRAM level from
capacity and banking.

| | |
|---|---|
| Module | `vlsr/backends/openram.py` (plain functions; slot: memory-level derivation) |
| Data | `data/openram/freepdk45.json` (macro table + validation + provenance), `data/cacti/cacti7_45nm.json` |
| Flows | `physical/openram/{run_macro,sweep,build_table}.py`, `validation/sram/{cacti_run,solver_check,report}.py` |
| Install | `third_party/openram/install.sh`, `third_party/cacti/install.sh` |
| Tests | `tests/test_backend_openram.py` (offline against the table; tool tests skip if not installed) |
| Python deps | none beyond the repo's (`json`, `math`); the flows need the OpenRAM venv from `install.sh` |

## Results

How to read the numbers (details and every caveat in the sections below; the bullets after this list
are generated from the data by `validation/sram/report.py`, so they are the numbers of record):

1. **A bare FreePDK45 macro access is cheap; an SRAM level is not.** At-speed ngspice on the full
   netlist puts single-bank reads at 0.06-0.2 pJ/bit from 1 KiB to 4 KiB (table below), a lower bound
   for silicon: OpenRAM's FreePDK45 netlists have no wire or junction-area parasitics. From about
   256 KiB up, the wiring that brings the bits to a port costs more than the bank access, and at
   16 MiB it is ~80 % of the total.
2. **OpenRAM's analytical model is not usable on its own, but it scales usefully for energy.**
   Against ngspice it overestimates read energy 4-8x, underestimates the idle leakage ~8-17x (a
   1 nW-per-cell placeholder) and the minimum period by 12-28 % at OpenRAM's default control timing.
   Across the SPICE-characterized macros (1-4 KiB, 32-128-bit words, 1rw and 1rw1r) the
   ngspice/analytical energy ratio is stable enough to calibrate the rest of the table: every macro
   without SPICE uses the analytical value times the fitted ratio, labelled `analytical_calibrated`,
   with the fit's leave-one-out error (each SPICE macro predicted from the others) as its error.
   Banks larger than the largest SPICE macro are extrapolations in size beyond what that error covers.
   **Leakage is not calibrated from OpenRAM at all** (its "leakage" is power-up settling with the
   precharge off, see below): it is the structural idle measurement where one exists and otherwise a
   linear fit in cell count with its leave-one-out error. The at-speed energies subtract that
   structural leakage (OpenRAM's settling power had been subtracted before, which understated
   E_dyn by up to 25 %).
3. **Some default OpenRAM macros do not work.** 64x256 and 128x256 fail OpenRAM's own SPICE write
   check at its default control timing (9 delay-chain stages): the written 0 is not stored. 64x256
   passes with 15 stages; 128x256 fails at 15 and passes at 25 (a 35-stage run also passed its first
   check before it was stopped). Their SPICE numbers are for those designs. Analytical-only numbers for wide words (2:1 or no column mux) therefore describe
   macros that may not function as generated.
4. **Comparison (64-bit words, read per access).** Charging the wiring the way CACTI does (every wire
   bit every access), the OpenRAM-based composition is within ~0.8-1.2x of Horowitz 2014 (a cache)
   and 1.2-2.2x of CACTI 7 from 8 KiB to 1 MiB; with the silicon layer's wire at random-data activity
   it is 2-5x lower at >= 32 KiB, i.e. the wiring accounting (4x) explains most of the gap to both
   references. For 256-bit words OpenRAM's macros are 4-10x larger than CACTI's (wide flop/driver rows,
   ~0.7 um^2 FreePDK45 cell), which lengthens the wiring. The replaced constant (0.065 pJ/bit for
   every size) is below even the bare 1 KiB macro and ~10x below the 16 MiB level.

<!-- BEGIN SUMMARY (validation/sram/report.py) -->
* Table: 21 single-bank macros (['1rw', '1rw1r']), 8 with at-speed ngspice energy on the untrimmed netlist.
* Calibration read_energy_pj: ngspice/analytical = 0.215, 0.16, 0.123, 0.147, 0.153, 0.164, 0.222, 0.192 over 8 macros; model constant, error +44% (leave-one-out max).
* Calibration write_energy_pj: ngspice/analytical = 0.262, 0.171, 0.121, 0.151, 0.178, 0.194, 0.373, 0.303 over 8 macros; model power_law_bits, error +83% (leave-one-out max).
* Calibration leakage_w: ngspice/analytical = 10.2, 17, 13.3, 8.13, 9.58 over 5 macros; model constant, error +50% (leave-one-out max).
* Calibration min_period_ns: ngspice/analytical = 1.18, 1.21, 1.24, 1.12, 1.24, 1.28, 2.06, 1.61 over 8 macros; model constant, error +39% (leave-one-out max).
* Calibration clk_to_dout_ns: ngspice/analytical = 1.5, 1.56, 1.76, 1.64, 1.66, 1.63, 1.56 over 7 macros; model constant, error +9% (leave-one-out max).
* Macros without SPICE use analytical x the fitted ratio, flagged `analytical_calibrated`.
* Leakage (1rw): structural idle measurement at 25 C on 3 macros; the others from a linear fit in cells (leave-one-out max +18%). OpenRAM's own 'leakage' (power-up settling, precharge off) is no longer used.
* 64 KiB macro, 64-bit word: 0.143 pJ/bit read (32 x 256-word banks: bank 0.0764 + wiring 0.067 [silicon M6, random data]; 0.434 with CACTI's wire accounting; basis table:spice_full); CACTI 7 macro: 0.453 pJ/bit.
* 64 KiB macro, 256-bit word: 0.146 pJ/bit read (8 x 256-word banks: bank 0.0671 + wiring 0.0791 [silicon M6, random data]; 0.495 with CACTI's wire accounting; basis table:analytical_calibrated); CACTI 7 macro: 0.163 pJ/bit.
* 256 KiB macro, 64-bit word: 0.211 pJ/bit read (128 x 256-word banks: bank 0.0764 + wiring 0.134 [silicon M6, random data]; 0.811 with CACTI's wire accounting; basis table:spice_full); CACTI 7 macro: 0.635 pJ/bit.
* 256 KiB macro, 256-bit word: 0.224 pJ/bit read (32 x 256-word banks: bank 0.0671 + wiring 0.156 [silicon M6, random data]; 0.93 with CACTI's wire accounting; basis table:analytical_calibrated); CACTI 7 macro: 0.339 pJ/bit.
* 1024 KiB macro, 64-bit word: 0.321 pJ/bit read (256 x 512-word banks: bank 0.121 + wiring 0.2 [silicon M6, random data]; 1.23 with CACTI's wire accounting; basis table:spice_full); CACTI 7 macro: 1.06 pJ/bit.
* 1024 KiB macro, 256-bit word: 0.379 pJ/bit read (128 x 256-word banks: bank 0.0671 + wiring 0.312 [silicon M6, random data]; 1.81 with CACTI's wire accounting; basis table:analytical_calibrated); CACTI 7 macro: 0.703 pJ/bit.
* 16 MiB, 256 b/bank/cycle, best of the characterized macro shapes (512 x 64, 4 per bank access): macro 0.121 + H-tree 0.759 (14 mm) = 0.88 pJ/bit read (86% wiring; 3.87 with CACTI's wire accounting); area 196 mm², leakage 1.14 W (CACTI 7's 16 MiB is 47.8-56.2 mm²; the larger OpenRAM area lengthens the H-tree).
* CACTI 7, 16 MiB end to end (16-256 banks): 2.57-2.87 pJ/bit read as CACTI charges its H-tree; 0.751-1.07 with that H-tree at random-data activity. The replaced constant was 0.065 pJ/bit.
<!-- END SUMMARY -->

## What the tools do and how we drive them

**OpenRAM 1.2.48** (VLSIDA, BSD-3-Clause; PyPI wheel, sha256-pinned) generates a complete
single-port or multi-port SRAM macro: bitcell array with replica/dummy rows, row decoder,
wordline drivers, column mux, precharge, sense amps, write drivers, control logic with
replica-bitline timing, address/data flops, and its GDS layout, SPICE netlist, LEF and
Liberty files. `physical/openram/run_macro.py` writes an OpenRAM config, runs
`sram_compiler.py`, parses the Liberty file, and stores a JSON record with the exact
config, command, versions, platform, date and wall time. Two characterization modes:

* **analytical** (whole sweep): OpenRAM's built-in model (`analytical_delay = True`,
  `model_name = "elmore"`) on the *laid-out* macro. Area is the layout bounding box
  (real). OpenRAM's signal router is a Python maze/channel router whose run time grows
  steeply with macro size (1 KiB: ~3.5 min; 2 KiB: ~11 min on a shared 4-core VM), so the
  sweep uses `perimeter_pins = False` (no escape routing of every pin to the macro edge;
  at 1 KiB that ring adds 7.6 % area, see `with_perimeter_pins` in the table) and, for
  macros whose routing could not finish in the time box, our opt-in patch
  `0002-optional-skip-signal-routing.patch` (place every module, skip signal routing;
  area = placement bounding box). The analytical energy and timing do not depend on
  routing (identical numbers), and the placement-only area agrees with the routed area
  where both exist (table `validation.placement_only_check`; 0.05 % at 1 KiB). Delay is an Elmore/logical-effort path estimate; OpenRAM sets
  `min_period = 2 x 1.85 x delay` (its own `period_margin` fudge, marked FIXME in its
  source). Power is `sum C*V*V_swing*f` over every instance with
  `f = spice["default_event_frequency"] = 100 MHz`; one number serves read, write and
  idle; leakage is a placeholder `1 nW` per bitcell/gate (`tech.py`). We convert the
  power to energy per access as `E = P / f` (read from the tech file, not typed in).
* **spice** (subset): OpenRAM's own ngspice characterization (`analytical_delay = False`):
  feasible-period search, binary search of the minimum period (5 % tolerance), leakage
  of the full array, and a load/slew simulation measuring average supply power over each
  read/write cycle. OpenRAM simulates a **trimmed** netlist for speed: it keeps the probed
  row and column of bitcells but deletes the precharge, sense amp, column mux and write
  driver of every other bit, so its energies count roughly one bit's column circuitry.
  We therefore re-simulate OpenRAM's **final** stimulus (its load/slew simulation at the
  characterized minimum period: same cycles, same `.meas`) on the **untrimmed** netlist
  (`--full-energy`): that at-speed energy is the one we use. `E = P_avg x T_min`;
  `E_dyn = (P_avg - P_leak) x T_min` removes one period of the macro's structural idle leakage
  (below), which is reported separately as `leakage_w`. The same netlist is also simulated with OpenRAM's
  first (5 ns, "relaxed") stimulus where time allowed, to show how much a slow clock
  inflates the energy (the wordline stays open and the bitlines swing further).
  Untrimmed simulations use ngspice's KLU solver (`option klu`), which was >2.6x faster
  than the default Sparse 1.3 on the 1 KiB untrimmed netlist; `validation/sram/solver_check.py`
  runs OpenRAM's final stimulus with both solvers and compares every measurement
  (`data/openram/solver_check_*.json`: max relative difference 3.7e-7 over 28 measurements).
  For the second SPICE round, OpenRAM's own simulations also use KLU (opt-in patch
  `0003-optional-ngspice-klu.patch`, `--klu`), ngspice may use OpenMP threads (`--sim-threads`;
  1.4x at 4 threads, speed only), and the driver keeps every stimulus OpenRAM's period search
  writes, so the at-speed untrimmed simulation starts as soon as OpenRAM logs `Min Period Found`
  instead of after its leakage and setup/hold simulations (same stimulus as its final run).
* **SPICE functional check.** OpenRAM's SPICE flow writes and reads a probe bit and stops if
  the value is wrong. With OpenRAM's default control timing (`delay_chain_stages = 9`) the
  64x256 and 128x256 macros (column mux 2:1 and none) fail it at a 5 ns clock: the written 0
  is not stored, because the write-enable window is cut off by the same replica-bitline
  delay chain that times the sense amp ("Sense amp enable timing error. Increase the delay
  chain"). The analytical model never checks function, so analytical-only numbers for such
  macros describe a design that does not work at OpenRAM's defaults. We rerun them with
  `delay_chain_stages = 15` (`--delay-chain-stages`, recorded per run) and list every failure
  in the table (`spice_functional_failures`).
* **Leakage is measured structurally, not by OpenRAM.** OpenRAM 1.2.48's "leakage"
  (`delay.py`'s power stimulus) is the average supply power between T and 2T of a transient
  started with UIC from every node at 0 V, with the precharge off (OpenRAM deselects a bank by
  turning its precharge off, so the bitlines float and the sense amplifiers draw a crowbar
  current). That is power-up settling, not leakage; the derivations stream found it
  (`vlsr/derivations/sram_openram.py`) and it reproduces on these netlists (32x256:
  OpenRAM 251 uW vs 87 uW structural at 25 C). `physical/openram/leakage.py` measures the macro
  idle instead: deselected, clock low, every wordline off, the bank's precharge held on
  (`p_en_bar` tied low), every bitcell holding data (`.nodeset` + 10 MOhm tilt resistors, as the
  derivations stream does: a DC operating point lands the symmetric cells at their metastable
  point), KLU transient to 12 ns, average supply power over [10, 12] ns at 25 C with [8, 10] ns as
  the settling check. That value is the table's `leakage_w` and is what `E_dyn` subtracts.
  Macros without it use a linear fit in structure counts (cells, columns, rows) with its
  leave-one-out error.
* **Size limit.** OpenRAM's module construction time grows ~4x per doubling of bitcells
  (measured on the helper VM: 8k cells ~70 s, 16k ~210 s, 32k ~0.7-1 ks, 64k ~2.6-3.4 ks),
  so in the time available the table stops at 64k bitcells per bank (8 KiB); 128k-cell banks
  were still being built after more than 3 h. Larger macros are composed of banks with
  explicit wiring, which is also how large SRAMs are built.

Test conditions are the tech file's own, read at run time: process TT, `nom_supply_voltage`
1.0 V, `nom_temperature` 25 C, dout load = one flop input (`dff_in_cap` 0.2091 fF), input
slew `rise_time` 5 ps.

**CACTI 7.0** (HP Labs; commit `1ffd8df`, HP permissive licence in each source header) is
run in plain-RAM mode (`-cache type "ram"`, direct mapped, no ECC) at 45 nm, ITRS-HP cells
and periphery, 300 K, block = word width, one RW port (+1 exclusive read port for
`1rw1r`); all other lines are CACTI's own `cache.cfg`. CACTI chooses its own subarray
partitioning (Ndwl/Ndbl/Nspd, recorded). `Total leakage power of a bank` is per bank.

## What is modelled and what is not

Modelled (from tool runs): array + full periphery energy per read and per write access,
full-array leakage, layout area including periphery (without the perimeter-pin ring, whose
size is recorded where measured), clk->dout delay, minimum clock period, for single-bank
macros of 32-256-bit words up to 64k bitcells (the exact list is the table's `macros`),
1rw and 1rw1r.

Not modelled, and how it biases the numbers:

* **No interconnect parasitics in SPICE.** OpenRAM's FreePDK45 flow simulates the schematic
  netlist (PEX needs Calibre). Bitline/wordline wire capacitance is absent from the ngspice
  energies and delays.
* **No drain/source junction areas in the cells.** The FreePDK45 BSIM4 cards have
  `dmcg = dmci = dmdg = 0`, and OpenRAM's library cells (the 6T bitcell, sense amp, write
  driver, flop: `sp_lib/*.sp`) carry no `AD/AS/PD/PS`; only the generated periphery transistors
  (`ptx`: decoders, drivers, precharge, muxes) do. So the junction-area capacitance the bitcells
  put on their bitlines is essentially zero (gate-edge sidewall and overlap remain). Together with the previous point, **the SPICE energies are lower bounds** for a
  fabricated macro; the CACTI comparison below shows the size of the gap.
* **Multi-bank macros are composed, not compiled.** OpenRAM 1.2.48's `sram.py` always builds
  one `sram_1bank` with `num_words/num_banks` words; `num_banks > 1` only adds a Verilog
  wrapper (`sram_multibank`). A single bank is limited to 4096 words when it would exceed 512
  rows (`sram_config.amend_words_per_row`), and in practice by build time (above). The backend composes deeper macros from banks
  (one active per access; leakage and area summed) and does **not** add inter-bank wiring
  or bank-select logic: that belongs to the caller's distribution term.
* **Distribution wiring** between macros and the level's port (H-tree / bus) is not in the
  macro numbers. `sram_level` requires it as explicit inputs.
* One corner (TT, 1.0 V, 25 C), FreePDK45 regular-Vt (`*_VTG`) devices only; no ECC, no
  redundancy, no power gating, no write masks.
* Energies are per access of one word; SRAM read energy is data-independent to first order
  (one bitline of each pair discharges), and OpenRAM averages the read-0/read-1 cycles.

## Contract

```python
from vlsr.backends import openram

openram.macro(tech, words, word_bits, banks, ports) -> dict
#   read_energy_pj, write_energy_pj, read_pj_per_bit, write_pj_per_bit, leakage_w, area_mm2,
#   clk_to_dout_ns, min_period_ns, max_freq_ghz, capacity_bytes, basis{field: "table:spice_full" |
#   "interpolated:analytical_calibrated" ...}, error{field: {model_rel, interpolation_rel}}, notes, source
#   LookupError outside the characterized table (no extrapolation); TableMissing if not generated.

openram.sram_level(tech, capacity_bytes, macro_kb, word_bits, port_bits_per_cycle, freq_ghz, *,
                   distribution_pj_per_bit, distribution_latency_ns, distribution_area_mm2,
                   charge,            # "read" | "write" | "max": which access energy energy_pj_per_bit is
                   ports="1rw", name="sram") -> dict   # MemoryLevel fields only
#   capacity_bytes, bandwidth_bytes_per_s = port_bits_per_cycle * f / 8, energy_pj_per_bit =
#   macro pJ/bit + distribution, latency_ns = clk->dout + distribution, area_mm2 = M * macro +
#   distribution, leakage_w = M * macro, access_granularity_bytes = word, location "on_die",
#   source, assumptions (filled when a value rests on the analytical model calibrated to SPICE).
openram.sram_level_breakdown(...same...) -> {"fields", "macro", "n_macros", "active_macros_per_cycle",
                                             "macro_pj_per_bit", "distribution", "energy_share_distribution",
                                             "power_at_full_bandwidth_w"}

openram.htree_distribution(area_mm2, word_bits, capacity_bytes, *, silicon_tech, clock_ghz, activity, vdd,
                           layer=None, port="center") -> dict
#   distribution_pj_per_bit / _latency_ns / _area_mm2 for sram_level, from
#   silicon.links.characterize_link(kind="wire_2d") over an H-tree of length sqrt(area) (see below)
```

`M = capacity / macro`; `port_bits_per_cycle / word_bits` macros are accessed per cycle
(must not exceed `M x ports`); `freq_ghz` above the macro's characterized maximum raises.
A macro deeper than the deepest characterized bank of that width is split into the
fewest power-of-two banks that fit. `stream_efficiency`, `random_access_efficiency`,
`scope` and `link` are not derived here: the preset states them.

### How the evaluator / spec loader should call it

A hardware YAML can carry a derive block on a memory level; the loader turns it into a
`MemoryLevel` (the lead wires this; suggested shape):

```yaml
memory:
  - name: sram
    derive:
      backend: openram
      tech: freepdk45
      capacity: 16MiB
      macro_kb: 64
      word_bits: 256
      port_bits_per_cycle: 65536      # 256 macros x 256 b active per cycle
      freq_ghz: 1.0
      charge: read
      distribution_pj_per_bit: {from_link: sram_htree}   # silicon layer, see below
      distribution_latency_ns: {from_link: sram_htree}
      distribution_area_mm2: 0.0      # explicit: wiring area counted in the logic die
    stream_efficiency: ...            # stated by the preset (not derived here)
links:
  sram_htree: {derive: {kind: wire_2d, layer: M6, length_mm: <from the level area, below>}}
```

and in Python: `MemoryLevel(**openram.sram_level(...), stream_efficiency=..., scope=...)`.
Pass the distribution either here **or** as the level's `link`, never both (the evaluator adds
a link's energy on top of `energy_pj_per_bit`).

### Getting `distribution_pj_per_bit` from a 2D wire link

`openram.htree_distribution(area_mm2, word_bits, capacity_bytes, *, silicon_tech, clock_ghz, activity, vdd,
layer=None, port="center")` does this with the silicon layer and returns the three `distribution_*`
arguments of `sram_level` (plus the length, layer and the `LinkModel` provenance):

1. Area: `A = sram_level_breakdown(..., distribution_* = 0)["fields"]["area_mm2"]`.
2. Route length from the level's port to a macro: an H-tree from the centre of a square of
   side `S = sqrt(A)` has root-to-leaf length `~S` (S/2 + S/4 + S/4 + S/8 + ...); from a port
   on the edge add `S/2`. Use the floorplan's real length when there is one.
3. `link = silicon.links.characterize_link("sram_htree", tech="45nm", kind="wire_2d", layer="M6",
   length_mm=L, clock_ghz=f, activity=a, vdd=V)`;
   `distribution_pj_per_bit = link.energy_pj_per_bit * (1 + addr_bits / word_bits)` (the second
   factor charges the address bits that travel with each word, `addr_bits = ceil(log2(capacity*8/word_bits))`),
   `distribution_latency_ns = link.latency_ns`. `a` is the data's toggle probability on the bus
   (0.5 for random data); `V` should be the SRAM corner's supply (1.0 V here).
4. `distribution_area_mm2`: 0 when the tree runs in upper metal over the macros (the helper
   returns 0 and says so); give the channel area when the floorplan reserves one.

**Silicon wire vs CACTI wire (reconciled).** The two differ by ~6x per bit per mm, and the
difference is accounting plus capacitance, not an error in either:

* Silicon layer, NanGate45 M6 (`silicon/presets/45nm_ptm.yaml` metal): `c_gnd = 0.0491 fF/um`,
  `c_coup = 2 x 0.0325 fF/um` at Miller 1 -> 0.114 fF/um. Energy per random bit
  `a/2 * C * V^2 = 0.25 * 0.114 pF/mm * (1.0 V)^2 = 0.0285 pJ/bit/mm` -- exactly the wire term
  `characterize_link_detailed` reports (`e_wire_pj` 0.0285 at 1 mm); drivers, repeaters and the
  receiver bring it to 0.040 pJ/bit/mm at 1 mm / 1 GHz, 0.037 at 5 mm, 0.053 at 14 mm (bigger
  repeaters to meet the clock).
* CACTI 7, 45 nm "Global wires with 30% delay penalty": 0.249 pJ per bit per mm
  = `C_eff * Vdd^2` with `Vdd = 1.0 V` (`tech_params/45nm.dat`, ITRS-HP), and its H-tree charges
  that once per bit per access (`wire.cc`: `switching = C * Vdd^2`; `htree2.cc`: `x wire_bw`), i.e.
  a full charge every access (`a = 2` in the `a/2 * C * V^2` convention). At random-data activity it
  is `0.249 / 4 = 0.062 pJ/bit/mm`; the remaining 1.6x is CACTI's larger `C_eff` (0.249 pF/mm with
  repeaters vs the silicon layer's 0.114 pF/mm wire + its repeaters).

So the default distribution term is the silicon layer's (random data, the corner's Vdd); the
validation tables also show every total with CACTI's own wire accounting, and the CACTI 16 MiB
end-to-end numbers both as CACTI charges its H-tree and re-charged at random-data activity.

## Validation

What each comparison can and cannot tell:

* **OpenRAM analytical vs ngspice** (same macro, same netlist): how far OpenRAM's built-in model is
  from a circuit simulation of its own netlist. This is the error of the full sweep wherever a
  macro was not simulated, after the calibration described below.
* **OpenRAM vs CACTI 7**: two independent models of a 45 nm SRAM. CACTI includes wire and
  junction capacitance and optimizes the subarray partitioning (several mats, short bitlines);
  OpenRAM builds one subarray per bank (bitlines span every row) and our ngspice runs lack
  parasitics. Expect OpenRAM-ngspice below CACTI for small macros (missing parasitics) and
  the gap to change sign for deep single-bank macros (unpartitioned bitlines).
* **Horowitz 2014**: a published 45 nm *cache* figure (includes tags and cache control), quoted
  as an order-of-magnitude anchor, not a target.

<!-- BEGIN GENERATED (validation/sram/report.py) -->
**OpenRAM analytical model vs ngspice** (energies are per access of one word; ngspice = untrimmed netlist, OpenRAM's stimulus at the characterized minimum period, one period of leakage removed; 'trimmed / full' = OpenRAM's own trimmed-netlist number over it; 'relaxed / at speed' = the same netlist at OpenRAM's 5 ns feasible-period stimulus over it):

| macro | read E, analytical | read E, ngspice | analytical err | OpenRAM trimmed / full | relaxed / at speed | write E, analytical | write E, ngspice | analytical err | leakage analytical / structural (OpenRAM's window) | clk->dout analytical / ngspice (ns) | min period analytical / ngspice (ns) | read 1/0, write 1/0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| freepdk45_w32_d256_b1_1rw | 13.1 pJ | 2.83 pJ | +365% | 0.57 | – | 13.1 pJ | 3.44 pJ | +282% | 8.61 / 87.4 (251) µW | 0.322 / 0.484 | 1.19 / 1.41 | 0.988, 0.922 |
| freepdk45_w32_d256_b1_1rw1r | 23.2 pJ | 3.71 pJ | +524% | 0.479 | – | 23.2 pJ | 3.96 pJ | +485% | 8.98 / 153 (245) µW | 0.322 / 0.503 | 1.19 / 1.45 | 0.981, 0.93 |
| freepdk45_w32_d512_b1_1rw1r | 43.4 pJ | 5.34 pJ | +712% | 0.371 | – | 43.4 pJ | 5.25 pJ | +726% | 17.7 / 236 (240) µW | 0.324 / 0.569 | 1.2 / 1.48 | 0.987, 0.941 |
| freepdk45_w32_d1024_b1_1rw | 46.7 pJ | 6.86 pJ | +581% | 0.497 | – | 46.7 pJ | 7.06 pJ | +562% | 0 / 0 (504) µW | 0.396 / 0.65 | 1.46 / 1.64 | –, – |
| freepdk45_w32_d512_b1_1rw | 24.7 pJ | 3.78 pJ | +554% | 0.472 | – | 24.7 pJ | 4.41 pJ | +460% | 17.1 / 139 (159) µW | 0.324 / 0.537 | 1.2 / 1.48 | 0.995, 0.918 |
| freepdk45_w64_d512_b1_1rw | 47.3 pJ | 7.73 pJ | +512% | 0.444 | – | 47.3 pJ | 9.16 pJ | +416% | 0 / 0 (272) µW | 0.412 / 0.672 | 1.52 / 1.95 | –, – |
| freepdk45_w128_d256_b1_1rw_dc25 | 48.5 pJ | 10.7 pJ | +351% | 0.765 | – | 48.5 pJ | 18.1 pJ | +168% | 0 / 0 (201) µW | 0.431 / 0.672 | 1.59 / 3.28 | –, – |
| freepdk45_w64_d256_b1_1rw_dc15 | 25.4 pJ | 4.89 pJ | +420% | – | – | 25.4 pJ | 7.7 pJ | +230% | 17.1 / 164 (750) µW | – / – | 1.26 / 2.03 | 1.03, 1.01 |

Calibration applied to macros without SPICE: the ngspice/analytical ratio as a constant (geometric mean) or a power law in bank bits, whichever predicts held-out points better; its error is the leave-one-out error (each SPICE macro predicted from the others), or the 2-point spread:

| quantity | model | n | geometric-mean ratio | exponent per doubling of bits | error used | LOO max, constant | LOO max, power law |
|---|---|---|---|---|---|---|---|
| read_energy_pj | constant | 8 | 0.169 | – | +44% (leave-one-out max) | +44% | +44% |
| write_energy_pj | power_law_bits | 8 | 0.206 | x1.04 | +83% (leave-one-out max) | +83% | +83% |
| leakage_w | constant | 5 | 11.2 | – | +50% (leave-one-out max) | +50% | – |
| clk_to_dout_ns | constant | 7 | 1.61 | – | +9% (leave-one-out max) | +9% | +10% |
| min_period_ns | constant | 8 | 1.34 | – | +39% (leave-one-out max) | +39% | +43% |

**Leakage** = structural idle measurement (deselected, wordlines off, precharge held on, cells holding data, 25 C; `physical/openram/leakage.py`). Macros without it use a linear fit in structure counts, the feature set chosen by leave-one-out error:

| ports | features | n | coefficients (W per cell / column / row, fixed) | LOO max | LOO rms |
|---|---|---|---|---|---|
| 1rw | cells* | 3 | 7.8e-09, 2.35e-05 | +18% | +17% |

For reference, 1rw macros that work at OpenRAM's default control timing only (64x256 and 128x256 need 15 and 25 delay-chain stages, which lengthen the write window and the period):

| quantity | model | n | geometric-mean ratio | error used |
|---|---|---|---|---|
| read_energy_pj | constant | 4 | 0.168 | +28% (leave-one-out max) |
| write_energy_pj | power_law_bits | 4 | 0.192 | +29% (leave-one-out max) |
| leakage_w | constant | 2 | 9.09 | +12% (spread of 2 points) |
| clk_to_dout_ns | constant | 4 | 1.61 | +9% (leave-one-out max) |
| min_period_ns | constant | 4 | 1.2 | +10% (leave-one-out max) |

Per port type (used when that type has >= 2 SPICE points; otherwise the fit above applies):

| ports | quantity | model | n | geometric-mean ratio | error used |
|---|---|---|---|---|---|
| 1rw | read_energy_pj | constant | 6 | 0.18 | +27% (leave-one-out max) |
| 1rw | write_energy_pj | constant | 6 | 0.232 | +67% (leave-one-out max) |
| 1rw | leakage_w | constant | 3 | 9.25 | +21% (leave-one-out max) |
| 1rw | clk_to_dout_ns | constant | 5 | 1.6 | +8% (leave-one-out max) |
| 1rw | min_period_ns | constant | 6 | 1.38 | +38% (leave-one-out max) |
| 1rw1r | read_energy_pj | constant | 2 | 0.14 | +14% (spread of 2 points) |
| 1rw1r | write_energy_pj | constant | 2 | 0.144 | +19% (spread of 2 points) |
| 1rw1r | leakage_w | constant | 2 | 15 | +13% (spread of 2 points) |
| 1rw1r | clk_to_dout_ns | constant | 2 | 1.66 | +6% (spread of 2 points) |
| 1rw1r | min_period_ns | constant | 2 | 1.23 | +1% (spread of 2 points) |

**Macros that fail OpenRAM's own SPICE functional check** (a written 0 is not stored, so OpenRAM stops with the error below; the analytical model never checks this):

| run | delay chain stages | OpenRAM error |
|---|---|---|
| freepdk45_w64_d256_b1_1rw | default (9) | file delay.py: line 918: Sense amp enable timing error. Increase the delay chain through the configuration file. |
| freepdk45_w128_d256_b1_1rw | default (9) | file delay.py: line 918: Sense amp enable timing error. Increase the delay chain through the configuration file. |
| freepdk45_w128_d256_b1_1rw_dc15 | 15 | file delay.py: line 918: Sense amp enable timing error. Increase the delay chain through the configuration file. |

**SPICE runs stopped at the deadline** (not failures; whatever OpenRAM's finished simulations measured is used, from its log):

| run | delay chain | passed the 5 ns functional check | measured before the stop |
|---|---|---|---|
| freepdk45_w64_d256_b1_1rw_dc15 | 15 | yes | min_period_ns 2.03, leakage_w 164 µW, read_energy_full_tmin_dyn_pj 4.89 |
| freepdk45_w32_d1024_b1_1rw | default (9) | yes | min_period_ns 1.64, leakage_w 504 µW |
| freepdk45_w32_d256_b1_1rw1r | default (9) | yes | – |
| freepdk45_w32_d512_b1_1rw | default (9) | yes | min_period_ns 1.48, leakage_w 159 µW |

**Placement-only area (patch 0002) vs routed layout** — signal routing of large macros did not finish in the time available; their area is the placement bounding box. Where both exist:

| macro | routed µm² | placement-only µm² | ratio | analytical energy identical |
|---|---|---|---|---|
| freepdk45_w32_d256_b1_1rw | 14870 | 14862 | 0.9995 | True |
| freepdk45_w32_d256_b1_1rw1r | 32530 | 32510 | 0.9994 | True |
| freepdk45_w64_d256_b1_1rw | 44477 | 44463 | 0.9997 | True |
| freepdk45_w64_d256_b1_1rw1r | 57885 | 57852 | 0.9994 | True |
| freepdk45_w128_d256_b1_1rw | 88519 | 88504 | 0.9998 | True |
| freepdk45_w128_d256_b1_1rw1r | 103236 | 103203 | 0.9997 | True |
| freepdk45_w256_d256_b1_1rw | 338436 | 338406 | 0.9999 | True |
| freepdk45_w32_d512_b1_1rw | 26684 | 26670 | 0.9995 | True |
| freepdk45_w32_d512_b1_1rw1r | 55220 | 55187 | 0.9994 | True |
| freepdk45_w64_d512_b1_1rw | 47860 | 47846 | 0.9997 | True |
| freepdk45_w64_d512_b1_1rw1r | 98968 | 98934 | 0.9997 | True |
| freepdk45_w128_d512_b1_1rw | 160590 | 160563 | 0.9998 | True |
| freepdk45_w32_d1024_b1_1rw | 48715 | 48700 | 0.9997 | True |
| freepdk45_w32_d1024_b1_1rw1r | 102119 | 102083 | 0.9996 | True |
| freepdk45_w64_d1024_b1_1rw | 89898 | 89872 | 0.9997 | True |
| freepdk45_w64_d1024_b1_1rw1r | 178101 | 178040 | 0.9997 | True |
| freepdk45_w32_d2048_b1_1rw | 89532 | 89506 | 0.9997 | True |

**Interpolation error** (leave-one-out over the macro grid: each interior point predicted as the log-midpoint of its two neighbours in depth or width):

| ports | quantity | n | max abs error | median |
|---|---|---|---|---|
| 1rw | area_mm2 | 8 | 39% | 21% |
| 1rw | read_energy_pj | 8 | 17% | 14% |
| 1rw | write_energy_pj | 8 | 40% | 23% |
| 1rw | leakage_w | 8 | 13% | 4% |
| 1rw | clk_to_dout_ns | 8 | 17% | 10% |
| 1rw | min_period_ns | 8 | 40% | 6% |
| 1rw1r | area_mm2 | 6 | 42% | 3% |
| 1rw1r | read_energy_pj | 6 | 22% | 5% |
| 1rw1r | write_energy_pj | 6 | 30% | 7% |
| 1rw1r | leakage_w | 6 | 19% | 4% |
| 1rw1r | clk_to_dout_ns | 6 | 13% | 7% |
| 1rw1r | min_period_ns | 6 | 12% | 9% |

**OpenRAM vs CACTI 7 vs Horowitz 2014** (45 nm; read energy per bit of one word access; OpenRAM basis in brackets):

| capacity | word | OpenRAM read pJ/b | CACTI read pJ/b | Horowitz pJ/b | OpenRAM write | CACTI write | OpenRAM leak (µW) | CACTI leak (µW) | OpenRAM area mm² | CACTI area mm² | OpenRAM clk->q ns | CACTI access ns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 KiB | 32 | 0.514 [calibrated] | 0.146 | – | 0.662 | 0.127 | 535 | 4323 | 0.0895 | 0.0257 | 0.636 | 0.287 |
| 8 KiB | 64 | 0.258 [calibrated] | 0.0826 | 0.156 | 0.333 | 0.102 | 535 | 4307 | 0.0899 | 0.0263 | 0.663 | 0.287 |
| 8 KiB | 128 | 0.131 [calibrated] | 0.0511 | – | 0.169 | 0.0889 | 535 | 4318 | 0.161 | 0.0277 | 0.692 | 0.287 |
| 8 KiB | 256 | 0.0671 [calibrated] | 0.0354 | – | 0.0864 | 0.0826 | 535 | 4346 | 0.338 | 0.0308 | 0.668 | 0.287 |

Horowitz reference: M. Horowitz, 'Computing's Energy Problem (and what we can do about it)', ISSCC 2014 plenary 1.1, slide 32 'Rough Energy Numbers (45nm)': 'Cache (64bit) 8KB 10pJ / 32KB 20pJ / 1MB 100pJ' (http://www.socforhpc.org/wp-content/uploads/2015/07/horowitzComputingEnergy.pdf, sha256 3e60929b0c56…). Caveat: a *cache* read (tags, comparators, way select, wiring of a real cache) at 45 nm 0.9 V, not a bare SRAM macro; units of 'KB' taken as KiB.

| capacity (64-bit word) | Horowitz | CACTI 7 | OpenRAM single bank | OpenRAM best composition (banks x words, incl. wiring) |
|---|---|---|---|---|
| 8 KiB | 10 pJ | 5.29 pJ | 16.5 pJ [analytical_calibrated] | 6.44 pJ (4 x 256, table:spice_full) |
| 32 KiB | 20 pJ | 14.9 pJ | – (not a characterized single bank) | 7.94 pJ (16 x 256, table:spice_full) |
| 1024 KiB | 100 pJ | 67.7 pJ | – (not a characterized single bank) | 20.5 pJ (256 x 512, table:spice_full) |

### What an honest 45 nm SRAM read costs

Wiring for banked macros and the 16 MiB level: H-tree root-to-leaf length sqrt(area) from a centre port, data + address bits on the tree. default = silicon layer `characterize_link(kind="wire_2d", tech="45nm", layer="M6", activity=0.5, vdd=1.0)` with repeaters sized for the macro clock; comparison = CACTI 7 45 nm 'Global wires with 30% delay penalty' repeated wire, 0.249 pJ/bit/mm (CACTI wire table), charged the way CACTI's H-tree charges it (C*V^2 per bit per access, i.e. 4x the random-data a/2*C*V^2). Each macro is shown for every bank size the table holds; * = lowest total with the default (silicon) wire.

| macro | word | banks x bank words | OpenRAM bank pJ/b [basis] | wire mm | wiring pJ/b (silicon) | total pJ/b | wiring pJ/b (CACTI wire) | total with CACTI wire | CACTI 7 macro pJ/b | OpenRAM area mm² | CACTI area mm² |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 KiB* | 64 | 4 x 256 | 0.0764 [table:spice] | 0.422 | 0.0242 | 0.101 | 0.122 | 0.198 | 0.0826 | 0.178 | 0.0263 |
| 8 KiB | 64 | 2 x 512 | 0.121 [table:spice] | 0.309 | 0.0184 | 0.139 | 0.0892 | 0.21 | 0.0826 | 0.0957 | 0.0263 |
| 8 KiB | 64 | 1 x 1024 | 0.258 [table:calibrated] | 0 | 0 | 0.258 | 0 | 0.258 | 0.0826 | 0.0899 | 0.0263 |
| 8 KiB* | 256 | 1 x 256 | 0.0671 [table:calibrated] | 0 | 0 | 0.0671 | 0 | 0.0671 | 0.0354 | 0.338 | 0.0308 |
| 32 KiB* | 64 | 16 x 256 | 0.0764 [table:spice] | 0.844 | 0.0477 | 0.124 | 0.25 | 0.326 | 0.233 | 0.712 | 0.0949 |
| 32 KiB | 64 | 8 x 512 | 0.121 [table:spice] | 0.619 | 0.0355 | 0.156 | 0.183 | 0.304 | 0.233 | 0.383 | 0.0949 |
| 32 KiB | 64 | 4 x 1024 | 0.258 [table:calibrated] | 0.6 | 0.0344 | 0.293 | 0.178 | 0.436 | 0.233 | 0.36 | 0.0949 |
| 32 KiB* | 256 | 4 x 256 | 0.0671 [table:calibrated] | 1.16 | 0.0565 | 0.124 | 0.302 | 0.369 | 0.0847 | 1.35 | 0.103 |
| 64 KiB* | 64 | 32 x 256 | 0.0764 [table:spice] | 1.19 | 0.067 | 0.143 | 0.358 | 0.434 | 0.453 | 1.42 | 0.184 |
| 64 KiB | 64 | 16 x 512 | 0.121 [table:spice] | 0.875 | 0.0501 | 0.171 | 0.263 | 0.384 | 0.453 | 0.766 | 0.184 |
| 64 KiB | 64 | 8 x 1024 | 0.258 [table:calibrated] | 0.848 | 0.0486 | 0.307 | 0.255 | 0.513 | 0.453 | 0.719 | 0.184 |
| 64 KiB* | 256 | 8 x 256 | 0.0671 [table:calibrated] | 1.65 | 0.0791 | 0.146 | 0.428 | 0.495 | 0.163 | 2.71 | 0.199 |
| 256 KiB* | 64 | 128 x 256 | 0.0764 [table:spice] | 2.39 | 0.134 | 0.211 | 0.735 | 0.811 | 0.635 | 5.69 | 0.796 |
| 256 KiB | 64 | 64 x 512 | 0.121 [table:spice] | 1.75 | 0.0994 | 0.22 | 0.539 | 0.66 | 0.635 | 3.06 | 0.796 |
| 256 KiB | 64 | 32 x 1024 | 0.258 [table:calibrated] | 1.7 | 0.0964 | 0.355 | 0.522 | 0.781 | 0.635 | 2.88 | 0.796 |
| 256 KiB* | 256 | 32 x 256 | 0.0671 [table:calibrated] | 3.29 | 0.156 | 0.224 | 0.863 | 0.93 | 0.339 | 10.8 | 0.877 |
| 1024 KiB | 64 | 512 x 256 | 0.0764 [table:spice] | 4.77 | 0.271 | 0.348 | 1.51 | 1.58 | 1.06 | 22.8 | 3.17 |
| 1024 KiB* | 64 | 256 x 512 | 0.121 [table:spice] | 3.5 | 0.2 | 0.321 | 1.11 | 1.23 | 1.06 | 12.3 | 3.17 |
| 1024 KiB | 64 | 128 x 1024 | 0.258 [table:calibrated] | 3.39 | 0.194 | 0.452 | 1.07 | 1.33 | 1.06 | 11.5 | 3.17 |
| 1024 KiB* | 256 | 128 x 256 | 0.0671 [table:calibrated] | 6.58 | 0.312 | 0.379 | 1.74 | 1.81 | 0.703 | 43.3 | 3.68 |

16 MiB banked SRAM, 256 bits per bank per cycle (a bank access reads 256/word macros side by side; every characterized macro shape is tried; * = lowest total with the silicon wire):

| macro (words x bits) | macros | per bank access | OpenRAM macro pJ/b [basis] | H-tree mm | distribution pJ/b (silicon) | total pJ/b | wiring share | distribution pJ/b (CACTI wire) | total with CACTI wire | area mm² | leakage W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 x 32 | 16384 | 8 | 0.0883 [table:spice] | 15.6 | 0.981 | 1.07 | 92% | 4.18 | 4.27 | 244 | 1.43 |
| 512 x 32 | 8192 | 8 | 0.118 [table:spice] | 14.8 | 1.04 | 1.15 | 90% | 3.96 | 4.08 | 219 | 1.14 |
| 1024 x 32 | 4096 | 8 | 0.214 [table:spice] | 14.1 | 0.839 | 1.05 | 80% | 3.79 | 4 | 200 | 1.14 |
| 2048 x 32 | 2048 | 8 | 0.514 [table:calibrated] | 13.5 | 0.717 | 1.23 | 58% | 3.63 | 4.14 | 183 | 1.1 |
| 256 x 64 | 8192 | 4 | 0.0764 [table:spice] | 19.1 | 1.21 | 1.29 | 94% | 5.12 | 5.19 | 364 | 1.34 |
| 512 x 64* | 4096 | 4 | 0.121 [table:spice] | 14 | 0.759 | 0.88 | 86% | 3.75 | 3.87 | 196 | 1.14 |
| 1024 x 64 | 2048 | 4 | 0.258 [table:calibrated] | 13.6 | 0.71 | 0.969 | 73% | 3.64 | 3.89 | 184 | 1.1 |
| 256 x 128 | 4096 | 2 | 0.084 [table:spice] | 19 | 0.972 | 1.06 | 92% | 5.1 | 5.19 | 363 | 1.14 |
| 512 x 128 | 2048 | 2 | 0.131 [table:calibrated] | 18.1 | 1.04 | 1.17 | 89% | 4.86 | 4.99 | 329 | 1.1 |
| 1024 x 128 | 1024 | 2 | 0.254 [table:calibrated] | 13.1 | 0.646 | 0.899 | 72% | 3.52 | 3.77 | 172 | 1.07 |
| 256 x 256 | 2048 | 1 | 0.0671 [table:calibrated] | 26.3 | 1.65 | 1.72 | 96% | 7.06 | 7.12 | 693 | 1.1 |

CACTI 7 end to end (16 MiB, 256-bit, UCA banks, its own H-tree charged C*V^2 per bit per access; the last column re-charges that H-tree at random-data activity, a/2 = 1/4; leakage is ITRS-HP cells):

| banks | read pJ/b | of which H-tree | read pJ/b, H-tree at random data | area mm² | leakage W | access ns | cycle ns |
|---|---|---|---|---|---|---|---|
| 16 | 2.87 | 2.4 | 1.07 | 55.4 | 7.37 | 5.06 | 2.22 |
| 32 | 2.84 | 2.45 | 1 | 56.2 | 8 | 5.2 | 1.23 |
| 64 | 2.66 | 2.27 | 0.954 | 47.8 | 8.59 | 4.78 | 1.23 |
| 128 | 2.57 | 2.37 | 0.791 | 49.7 | 10.5 | 4.86 | 0.863 |
| 256 | 2.64 | 2.51 | 0.751 | 51.9 | 13.2 | 4.61 | 0.57 |

For scale: the constant being replaced was 0.065 pJ/bit for every capacity.
<!-- END GENERATED -->

## Install

```bash
# Record of the original run, not a command to copy: the installers are not in this repository.
bash third_party/openram/install.sh            # ngspice 42 (apt) + OpenRAM 1.2.48 venv + patch, ~1-2 min
bash third_party/cacti/install.sh              # CACTI 7 at 1ffd8df, `make opt`, ~15 s
export VLSR_OPENRAM_PYTHON=$HOME/.vlsr/openram/venv/bin/python
export VLSR_CACTI=$HOME/.vlsr/cacti/src/cacti
```

Pinned: ngspice `42+ds-3build1` (Ubuntu 24.04), OpenRAM `1.2.48` (wheel sha256
`aa3b40f0…5fe00`), numpy 1.26.4 / scipy 1.13.1 / scikit-learn 1.5.2 and the rest in
`third_party/openram/requirements.lock` (numpy >= 2.5 breaks OpenRAM 1.2.48's layout code),
CACTI commit `1ffd8dfb10303d306ecd8d215320aea07651e878`, GCC 13.3.
Patches (applied by `install.sh`, idempotent):
`0001-stimuli-respect-use_conda.patch` (OpenRAM 1.2.48 wraps every ngspice call in
`source <conda>/bin/activate` even when `use_conda = False`) and
`0002-optional-skip-signal-routing.patch` (adds an option, off by default, to skip signal
routing; nothing changes unless a config sets `skip_signal_routing = True`) and
`0003-optional-ngspice-klu.patch` (adds the opt-in `spice_klu` option).
`0004-router-node-compaction.patch` applies to the OpenRAM 1.2.48 BSD-3-Clause
router. It preserves reverse neighbor cleanup and node order while compacting
the node list in place. The installer verifies the patch and both router source
digests. OpenRAM's copyright and license stay with the installed package.
`install.sh` was run on a fresh Ubuntu 24.04 VM (32 vCPU helper computer) and finished in 42 s.
The FreePDK45 sweep was generated in an environment that this installer built with
pip 24.3.1. The installer now uses pip 26.3.1, which installs the same `requirements.lock`
package set and verifies the same FreePDK45 model hashes.

**FreePDK45.** OpenRAM ships what characterization needs: the NCSU FreePDK45 v1.4 BSIM4
models (`models/tran_models/models_{nom,ff,ss}/{N,P}MOS_{VTG,VTH,VTL,THKOX}.inc`, headed
"Customized PTM 45 NMOS/PMOS", i.e. derived from the ASU Predictive Technology Model), the
technology file `tf/FreePDK45.tf`, and its own FreePDK45 bitcell, sense amp, write driver
and flop cells. Licence: Apache-2.0 (`models/APACHE-LICENSE-2.0.txt`; the Calibre deck EULA
in `tf/SVRF_EULA_06Feb09.txt` covers only the DRC/LVS decks we do not use). The install
script checks the 28 bundled model files against `third_party/openram/freepdk45_models.sha256`.
The full NCSU kit (Cadence libraries, Calibre decks) is needed only for commercial DRC/LVS/PEX,
which this flow does not run (hence the parasitics caveat above).

**sky130** (stretch): not done. OpenRAM supports it through volare-installed PDK files and
magic/netgen (which would also allow parasitic extraction); there was no time left after the
FreePDK45 sweep on a 4-core machine.

## Reproduce

### Routed RC temperature characterization

Use the OpenRAM environment above and the original Ubuntu 24.04 amd64 packages
listed in `third_party/openram/ngspice-noble.sha256`. These are Ubuntu Noble
archive packages, with licenses and source package names recorded in the
package metadata and copyright files. The isolated runtime preserves the
measured ngspice 42 executable, loader, and shared libraries.

```bash
# Record of the original run, not a command to copy: these scripts are not in this repository.
bash third_party/openram/install_ngspice_runtime.sh "$deb_directory" "$prefix"
export PATH="$prefix/bin:$PATH"
solver="$prefix/share/ngspice-noble/usr/bin/ngspice"
"$prefix/venv/bin/python" physical/openram/temperature.py \
    --stage preflight --work "$work_directory" --word-bits "$word_bits" --words "$words" \
    --delay-chain-stages "$delay_chain_stages" --extraction-manifest "$manifest" \
    --extraction-sha256 "$accepted_manifest_sha256" --ngspice-artifact "$solver"
```

The accepted manifest digest identifies one routed macro bundle with the
original config, GDS, LEF and schematic, the separate Magic-extracted SPICE,
and the dated technology, extraction and DRC/LVS evidence. Preflight verifies
the bundle, the SPICE interface and the pinned solver without completing any
transient. Run `search`, `access`, `idle`, and `assemble` for each commanded
`--temperature` using the same inputs and work directory. Give assembly an
`--output` path and keep its accompanying `sram_evidence` directory. Use
`--merge` to combine matching completed corners. An installed routed SRAM
declaration also pins the accepted temperature table via `file_sha256`.

### Routed high-temperature SRAM

The native configuration uses FreePDK45, 512 words of 64 bits, one bank, one
read/write port, four words per row, and a 15-stage replica delay chain with four
loads per stage. It enables perimeter pins and supply routing. Generate the
schematic and layout from the installed compiler with signal routing enabled.

```bash
# Record of the original run, not a command to copy: these scripts are not in this repository.
PY=$VLSR_OPENRAM_PYTHON
config=physical/openram/configs/freepdk45_w64_d512_b1_1rw_hot_config.py
PYTHONHASHSEED=0 "$PY" - "$config" macro <<'PYTHON'
from pathlib import Path
import sys
import openram

config, output = (Path(p).resolve() for p in sys.argv[1:])
output.mkdir()
openram.OPTS.top_process = "openram"
openram.init_openram(config_file=str(config))
macro = openram.sram()
top = output / openram.OPTS.output_name
macro.sp_write(str(top.with_suffix(".sp")), lvs=False, trim=False)
macro.gds_write(str(top.with_suffix(".gds")))
macro.lef_write(str(top.with_suffix(".lef")))
PYTHON
```

Retain the exact emitted files with their hashes and check that the LEF size and
the GDS boundary agree using the GDS file's declared database unit. The
configuration disables interleaved compiler DRC/LVS. Verify the complete
assembled layout with DRC and LVS when using abutted slices. Both flat and
assembled layouts require GDS-derived parasitic extraction with nonzero
interconnect resistance, grounded capacitance and inter-net coupling on the
active paths. Measure timing, access energy and idle power from that extracted
network. Verify the named cell and control connectivity and retain the GDS,
extracted SPICE and extraction tool and technology identities. A new build needs
its own verification and characterization when an artifact digest changes.

The native temperature record is specific to this layout, TT process, the
compiled supply, and the measured access and idle decks. Its 25 °C row supplies
the installed reference period, delay, access energy and idle power. Area comes
from the manifest geometry. Qualification covers the connected
measured interval containing that reference. A failed 125 °C attempt may be
recorded with evidence after the six lower corners qualify through 105 °C.
Samples beyond the connected interval are unqualified, and
the tool withholds qualified performance and energy totals at those samples.
Tagged caches, authored device rates, other organizations and wafer-level
thermal models require their own characterization scope.

### FreePDK45 sweep

```bash
# Record of the original run, not a command to copy: these scripts are not in this repository.
PY=$VLSR_OPENRAM_PYTHON
# layout + analytical model, every macro (placement-only area for macros whose routing is too slow)
$PY physical/openram/sweep.py --plan analytical -j 8 --no-perimeter-pins --skip-signal-routing --out runs/openram
$PY physical/openram/sweep.py --plan analytical -j 8 --no-perimeter-pins --out runs/openram   # routed, small macros
# ngspice subset (OpenRAM's flow + the at-speed untrimmed-netlist energy); macros that fail OpenRAM's
# functional check are rerun with a longer delay chain:
$PY physical/openram/sweep.py --plan spice -j 2 --out runs/openram_spice
$PY physical/openram/run_macro.py --tech freepdk45 --word-bits 64 --words 256 --banks 1 --ports 1rw --mode spice \
    --vdd 1.0 --temp-c 25 --load-ff 0.2091 --slew-ns 0.005 --delay-chain-stages 15 --full-energy --out runs/openram_spice
python3 validation/sram/solver_check.py --run runs/openram_spice/freepdk45_w32_d256_b1_1rw_spice \
    --out data/openram/solver_check_w32_d256.json
python3 validation/sram/cacti_run.py --cacti $VLSR_CACTI --temp-k 300 --out data/cacti/cacti7_45nm.json
$PY physical/openram/build_table.py --tech freepdk45 --analytical-runs runs/openram \
    --spice-runs runs/openram_spice --cacti data/cacti/cacti7_45nm.json --out data/openram/freepdk45.json \
    --archive data/openram/runs
python3 validation/sram/report.py --table data/openram/freepdk45.json --cacti data/cacti/cacti7_45nm.json \
    --summary data/openram/summary_45nm.json --write-docs docs/backends/OPENRAM.md
```

`data/openram/runs/<run>/` keeps, gzipped, each used run's exact OpenRAM config, its record (command,
versions, platform, date, wall time, parsed results), Liberty file, datasheet and ngspice listing.
The published data was produced on this stream's 4-core VM and a 32-vCPU helper VM (both Ubuntu 24.04,
same pinned install); each run's record says which (`platform`, `cpu_count`).
