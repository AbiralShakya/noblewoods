# Packaging technologies

What each packaging technology physically is, what that does to a die-to-die link, and how a design selects one.

Every number carries one of three badges: **published** (quoted from a named source), **ours** (FasterCap tables,
ngspice, HotSpot, or a hand derivation in this repository) or **assumption** (labelled, with a range).

| | where |
|---|---|
| Code | [`vlsr/package_technology.py`](../vlsr/package_technology.py) |
| Published values, with quotes and sources, and nominal geometry | [`data/packaging/technologies.json`](../data/packaging/technologies.json) |
| Our lane energy, power-delivery share and temperatures | [`data/packaging/link_physics.json`](../data/packaging/link_physics.json) |
| Scripts that build the data and the tables below | [`physical/packaging/`](../physical/packaging/) |

## The physics

A die-to-die wire is a capacitor the driver charges. A full-swing lane with random data draws
\(E_\text{bit} = \tfrac{a}{2} C V^2 = C V^2 / 4\) from the supply (\(a = 1/2\) transitions per bit). \(C\) is the two
contacts (bump or bond) plus the wire, \(C = 2C_\text{pad} + c' L\). The package sets every term: the contact pitch sets
\(C_\text{pad}\) (it scales with the contact's size) and the number of contacts per mm^2 (\(10^6/p^2\)); the wiring
sets \(c'\) (about 150-240 fF/mm for every technology here, because per-length capacitance of a 2D cross-section
depends only on its shape, and every technology draws its lines near square over a plane), its resistance
\(\rho/(wt)\), and how many wires leave each mm of edge (\(\text{layers} \times 1000/(w+s)\) against the bump field's
\(10^6 D/p^2\)). So lateral technologies differ mostly in **how many wires per mm** and **how far they must go**, and
vertical ones remove the wire altogether: a hybrid bond lane is two femtofarad pads.

## Technologies

| key | what it is |
|---|---|
| organic_c4 | Organic laminate substrate with flip-chip C4 bumps (UCIe standard package): wide, thick traces at coarse pitch; cheap, large, few wires per mm of edge, long reach. |
| si_interposer | Passive silicon interposer (CoWoS-S class): sub-micron damascene Cu in oxide on a silicon slab with TSVs; many wires per mm, resistive thin lines, area capped by reticle stitching. |
| rdl_interposer | Organic RDL interposer / fan-out (CoWoS-R, InFO): 2 um Cu lines in polyimide; thicker and less resistive than silicon wires, fewer per mm, no TSVs. |
| si_interposer_hbm | The silicon interposer with the wider lines an HBM channel is routed on (3 um lines and spaces): a sixth of the resistance per mm, a third of the tracks. |
| si_bridge | Local silicon bridge (EMIB, CoWoS-L): silicon wiring only under the die edges, embedded in organic; silicon density where it matters without a full interposer. |
| microbump_f2f | Microbump face-to-face 3D stack (Foveros; HBM): one solder-capped pillar per signal, no lateral wire; density per mm^2 of overlap; an underfilled layer in the heat path. |
| hybrid_bond | Cu-Cu hybrid bonding (SoIC, Foveros Direct): pads and dielectric bonded directly at a few um pitch; femtofarad contacts and a bond layer that conducts heat. |
| wafer_scale | Wafer-scale (Si-IF; Cerebras WSE; InFO_SoW): dies on, or of, one wafer, with short fine-pitch on-wafer wires; limits move to yield, power delivery and cooling. |

Fuller descriptions are in each technology's `what_it_is` field in `technologies.json`.

## Using a technology

A packaging design names it in `hardware.package.technology`; a chip spec in `package.technology` (with a packaging
design base). `vlsr.design` then evaluates the whole run with `silicon.tech.load_tech` returning the process's
devices on the technology's package geometry: the interposer or substrate wiring (R from copper, C from the FasterCap
cross-section, trace pitch, layers), the bump field (depth, pitch, contact C and R), the bond dielectric, and the
static power/ground share at the technology's pitch. Lateral technologies apply to the design's interposer
attachments, vertical ones to its bonded attachments of the same kind; a design without either refuses the technology.

```yaml
hardware:
  package: {technology: rdl_interposer}
```

`vlsr.package_technology.preset(key)` returns everything the engine and reports read: geometry with badges,
densities, the lane model, energy per bit (published, ours hand, ours ngspice), the HotSpot stack layers
(`physical/hotspot/stacks/pkg_<key>.yaml`), power delivery and the published table.

**Which presets can carry HBM.** A preset is refused when its geometry cannot meet the design. With two HBM4 stacks at
8 Gb/s over 4 mm (`examples/chips/nw45_final_fast.yaml` with `package.technology` set):

| preset | result |
|---|---|
| `rdl_interposer`, `si_interposer_hbm` | runs |
| `si_interposer` | refused: the 0.5 um line closes at 5.79 Gb/s over 4 mm |
| `organic_c4` | refused: the attachment needs 34.8 mm of die edge at this pitch, and a side has 20.3 mm |

## Tables

<!-- BEGIN generated by physical/packaging/report.py -->
### Published (each cell from data/packaging/technologies.json; quotes and sources there)

| technology | bump/bond pitch | I/O density | wiring | max size | energy/bit | latency | thermal | power delivery | cost |
|---|---|---|---|---|---|---|---|---|---|
| organic_c4 | 130-150 um | 28-224 GB/s/mm | 9/12 um (line/space) | 90 mm square body | 0.52 pJ/bit | 4.0 ns | not published | not published | qualitative only |
| si_interposer | 25-55 um | 165-1317 GB/s/mm | 5 metal layers | 2500 mm^2 | 0.29 pJ/bit | 3.5 ns | qualitative only | qualitative only | qualitative only |
| rdl_interposer | 25 um | not published | 5 RDL layers | 2100 mm^2 | not published | not published | qualitative only | not published | not published |
| si_bridge | 55 um | 256-1024 Gbps/mm (unit label lost in extracted text; value = Bandwidth/mm of die edge shoreline, 'as used by Intel FPGA' vs 'technology capability') | ~2 um (line/space) | 2500 mm^2 | 0.85 pJ/bit | 3.56 (AIB) vs 42.21 (JESD204C) ns | bridge thickness < 75 um | qualitative only | qualitative only |
| microbump_f2f | 36 um | 204.8-81.9 GB/s/mm ; GB/s/mm^2 | not published | 12-12 mm x mm | 0.9 pJ/bit | not published | not published | qualitative only | not published |
| hybrid_bond | 10 um (sub-10) | 4000-300000 GB/s/mm^2 | not published | not published | 0.03-0.015 pJ/bit | qualitative only | qualitative only | qualitative only | qualitative only |
| wafer_scale | 5-5-10 um (pillar diameter/height/pitch) | 200 wires/mm per layer | 2/2/4 um (width/thickness/pitch) | 70685 mm^2 | 0.075 pJ/bit | <=35 ps | 7000 W | 100-500-200 um (diameter/height/pitch) | qualitative only |
| si_interposer_hbm | 25-55 um | 165-1317 GB/s/mm | 5 metal layers | 2500 mm^2 | 0.29 pJ/bit | 3.5 ns | qualitative only | qualitative only | qualitative only |

### Ours: geometry, field-solved capacitance and ngspice lane energy

| technology | pitch (um) | sites/mm^2 | wires/mm edge | contact C (fF) | wire R (ohm/mm) | wire C (fF/mm) | length (mm) | lane C (fF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| organic_c4 | 130 | 59 | 59 (bump field) | 18.98 | 0.11 | 166.0 | 15 | 2527.7 |
| si_interposer | 45 | 494 | 593 (bump field) | 7.91 | 33.56 | 238.0 | 2 | 491.8 |
| rdl_interposer | 40 | 625 | 500 (wiring tracks) | 7.50 | 2.80 | 164.7 | 2 | 344.4 |
| si_bridge | 55 | 331 | 397 (bump field) | 8.72 | 8.39 | 151.2 | 2 | 319.8 |
| microbump_f2f | 36 | 772 | nan  | 4.56 | 0.00 | 0.0 | 0 | 9.1 |
| hybrid_bond | 9 | 12,346 | nan  | 1.42 | 0.00 | 0.0 | 0 | 2.8 |
| wafer_scale | 10 | 10,000 | 500 (wiring tracks) | 1.74 | 4.20 | 186.3 | 0.5 | 96.6 |
| si_interposer_hbm | 45 | 494 | 333 (wiring tracks) | 7.91 | 5.59 | 234.2 | 5 | 1186.6 |

| technology | node | ESD (V CDM) | chain | hand (fJ) | ngspice (fJ) | gap | clk-to-far (ps) |
|---|---|---:|---|---:|---:|---:|---:|
| organic_c4 | 45nm | 0 | [4, 16, 64, 256] | 1105.82 | 1139.73 | +3.1% | 93 |
| organic_c4 | 45nm | 30 | [4, 16, 64, 256] | 1120.88 | 1154.15 | +3.0% | 93 |
| organic_c4 | 7nm | 0 | [4, 16, 64, 256, 1024] | 425.61 | 382.20 | -10.2% | 107 |
| organic_c4 | 7nm | 30 | [4, 16, 64, 256, 1024] | 432.14 | 388.63 | -10.1% | 107 |
| si_interposer | 45nm | 0 | [4, 16, 64] | 233.07 | 252.81 | +8.5% | 89 |
| si_interposer | 45nm | 30 | [4, 16, 64] | 248.14 | 267.03 | +7.6% | 91 |
| si_interposer | 7nm | 0 | [4, 16, 64, 256] | 89.15 | 79.69 | -10.6% | 104 |
| si_interposer | 7nm | 30 | [4, 16, 64, 256] | 95.68 | 86.37 | -9.7% | 107 |
| rdl_interposer | 45nm | 0 | [4, 16] | 124.24 | 123.81 | -0.3% | 82 |
| rdl_interposer | 45nm | 30 | [4, 16] | 139.31 | 138.47 | -0.6% | 85 |
| rdl_interposer | 7nm | 0 | [4, 16, 64, 256] | 71.09 | 62.01 | -12.8% | 93 |
| rdl_interposer | 7nm | 30 | [4, 16, 64, 256] | 77.62 | 68.71 | -11.5% | 93 |
| si_bridge | 45nm | 0 | [4, 16] | 116.81 | 116.82 | +0.0% | 81 |
| si_bridge | 45nm | 30 | [4, 16] | 131.87 | 131.44 | -0.3% | 85 |
| si_bridge | 7nm | 0 | [4, 16, 64] | 46.32 | 43.25 | -6.6% | 100 |
| si_bridge | 7nm | 30 | [4, 16, 64, 256] | 74.61 | 65.42 | -12.3% | 94 |
| microbump_f2f | 45nm | 0 | - | 2.76 | 2.59 | -6.3% | 49 |
| microbump_f2f | 45nm | 30 | - | 17.82 | 17.27 | -3.1% | 98 |
| microbump_f2f | 7nm | 0 | - | 1.12 | 1.14 | +1.7% | 95 |
| microbump_f2f | 7nm | 30 | [4, 16] | 9.35 | 8.89 | -4.8% | 85 |
| hybrid_bond | 45nm | 0 | - | 0.86 | 0.77 | -10.2% | 43 |
| hybrid_bond | 45nm | 5 | - | 3.37 | 3.18 | -5.7% | 51 |
| hybrid_bond | 7nm | 0 | - | 0.35 | 0.36 | +2.4% | 67 |
| hybrid_bond | 7nm | 5 | - | 1.44 | 1.46 | +1.6% | 106 |
| wafer_scale | 45nm | 0 | [4] | 33.24 | 33.71 | +1.4% | 74 |
| wafer_scale | 45nm | 5 | [4] | 35.75 | 36.24 | +1.3% | 76 |
| wafer_scale | 7nm | 0 | [4, 16, 64] | 18.98 | 16.40 | -13.6% | 85 |
| wafer_scale | 7nm | 5 | [4, 16, 64] | 20.07 | 17.49 | -12.9% | 85 |
| si_interposer_hbm | 45nm | 0 | [4, 16, 64] | 443.25 | 460.24 | +3.8% | 99 |
| si_interposer_hbm | 45nm | 30 | [4, 16, 64] | 458.31 | 475.06 | +3.7% | 100 |
| si_interposer_hbm | 7nm | 0 | [4, 16, 64, 256] | 174.27 | 166.17 | -4.6% | 115 |
| si_interposer_hbm | 7nm | 30 | [4, 16, 64, 256] | 180.79 | 172.80 | -4.4% | 116 |

### Energy per bit, ours against published

| technology | published pJ/b (conditions) | ours 45 nm pJ/b | ours 7 nm pJ/b | published / ours 7 nm |
|---|---|---:|---:|---:|
| organic_c4 | 0.52 pJ/bit (3 nm FinFET, UCIe standard package on organic substrate, 4-16 Gb/s/pin) | 1.1542 | 0.3886 | 1.3x |
| si_interposer | 0.29 pJ/bit (3 nm FinFET, 16 Gb/s/pin, CoWoS interposer) | 0.2670 | 0.0864 | 3.4x |
| rdl_interposer | not published | 0.1385 | 0.0687 |  |
| si_bridge | 0.85 pJ/bit (AIB Gen1, 2 Gbps/pin, I/O voltage 0.9-0.7 V; process node not stated i) | 0.1314 | 0.0654 | 13.0x |
| microbump_f2f | 0.9 pJ/bit (HBM3 PHY implementation; data rate/node not stated in this sentence) | 0.0173 | 0.0089 | 101.2x |
| hybrid_bond | 0.03-0.015 pJ/bit (modeled/simulated D2D link; value = [9 um, 1 um]) | 0.0032 | 0.0015 | 20.6x |
| wafer_scale | 0.075 pJ/bit (Si-IF 10 um pitch, ~100 um links; simulation; node not stated in this ) | 0.0362 | 0.0175 | 4.3x |
| si_interposer_hbm | 0.29 pJ/bit (3 nm FinFET, 16 Gb/s/pin, CoWoS interposer) | 0.4751 | 0.1728 | 1.7x |

### Power delivery (ours: static P/G share on the 45 nm reference grid at 0.238 W/mm^2)

| technology | pitch (um) | P/G share of sites | P/G contacts per mm^2 |
|---|---:|---:|---:|
| organic_c4 | 130 | 0.55% | 0.3 |
| si_interposer | 45 | 22.22% | 109.7 |
| rdl_interposer | 40 | 12.50% | 78.1 |
| si_bridge | 55 | 22.22% | 73.5 |
| microbump_f2f | 36 | 12.50% | 96.5 |
| hybrid_bond | 9 | 0.69% | 85.4 |
| wafer_scale | 10 | 0.89% | 88.9 |
| si_interposer_hbm | 45 | 22.22% | 109.7 |

### Heat (ours: HotSpot, two 10 mm dies at 50 W each, air_hotspot_ref)

| technology | junction max (C) by die | omitted layers |
|---|---|---|
| organic_c4 | dies 67.81 | substrate |
| si_interposer | dies 67.79 | - |
| rdl_interposer | dies 67.81 | rdl_interposer |
| si_bridge | dies 67.81 | substrate_with_bridge |
| microbump_f2f | bottom 91.37, top 76.28 | - |
| hybrid_bond | bottom 78.52, top 76.28 | - |
| wafer_scale | dies 67.87 | - |
| si_interposer_hbm | dies 67.79 | - |
<!-- END generated by physical/packaging/report.py -->

## What the numbers say

- **Energy follows capacitance, and capacitance follows the wire.** Every lateral technology draws its wires at
  150-240 fF/mm, so energy per bit is set by how far the signal goes: 15 mm of substrate trace is 2.5 pF (0.39 pJ/b
  at 7 nm), 2 mm of interposer 0.3-0.5 pF (0.07-0.09 pJ/b), 0.5 mm of Si-IF 0.1 pF (0.018 pJ/b). Vertical contacts
  remove the wire: a microbump lane is 9 fF, a 9 um hybrid bond lane 3 fF (0.36 fJ/b at 7 nm without ESD).
- **At fine pitch the ESD cell, not the bond, is the load**: a 5 V CDM cell quadruples the hybrid-bond lane
  (0.36 -> 1.46 fJ/b at 7 nm); a 30 V cell makes the microbump lane 8x.
- **Published PHY figures sit 1.3x (organic) to 20-100x (3D) above our bare lanes.** The ratio grows as the channel
  shrinks, because what a published PHY adds (clocking, serializers, receivers, protocol) does not shrink with it.
  On a bond, the PHY sets the energy, not the package.
- **Density**: 59 bumps per mm of edge on organic (130 um), 593 on the silicon interposer (bump field binds), 500 on
  RDL and Si-IF (wiring tracks bind), and per mm^2 12,346 hybrid bonds against 772 microbumps.
- **Heat** changes only where the bond layer is in the path: an underfilled 13 um microbump layer costs the bottom
  die 12.85 K at 0.5 W/mm^2; a hybrid bond 0.07 K by hand. 2.5D technologies agree within 0.1 K.
- **Power delivery**: hybrid bonds and Si-IF need under 1 % of sites for static P/G, microbumps 12-22 %. The 130 um C4
  row needs a grid with thick top metal ([its definition](../data/pdn/nangate45_c4_thick_top_grid.yaml)) to stay inside
  the 27.5 mV static budget, at 25.6 mV; every other row uses the standard metal1/4/7 grid.

## Limits

- `si_interposer` uses the published minimum 0.5/0.5 um lines. Use `si_interposer_hbm` for HBM routes.
- Not published in the sources read: RDL-interposer die-to-die energy, latency and power delivery; any measured
  hybrid-bond product pJ/b or latency; CoWoS-S TSV pitch and interposer thickness; numeric costs for every class.
- Power delivery is static IR only: no inductive droop and no electromigration, so each P/G share is a lower bound.
- Assumptions with ranges: C4 height, substrate trace thickness/dielectric height/permittivity, die thicknesses,
  bump-field depths, ESD targets, channel length of the bridge. Laminate and polyimide thermal conductivities are not
  in materials.yaml, so those layers are left out of the HotSpot stacks (below the dies).
- Quotes taken from search-result text, or from PDFs whose extracted text differs, are marked `quote_verified: false`.
