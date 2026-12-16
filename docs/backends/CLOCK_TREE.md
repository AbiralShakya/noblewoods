# Clock tree inside a clock domain

Each [clock domain](CLOCK_DOMAINS.md) reports the clock distribution that spreads its clock over its own tiles: a buffered H-tree per tile, its levels, wire lengths, buffers, Elmore insertion delay and skew, and its C·V²·f power. The report also splits the characterized clock-crossing energy by domain. Both are labelled additions to the clock-domain output in the console and in JSON (`clock_domains.distribution` and `clock_domains.crossing_energy_by_domain`). By default the tree is reported and not charged, so existing results and the GPU baselines are unchanged. Set `options.clock_distribution: charged` to count it in energy, power and the thermal power map (see [Charging](#charging)). The clocked SRAM attention example sets it.

## Boundary

Three clock networks meet here. The routed compute blocks contain their own clock-tree synthesis, and its power is inside their characterized energy (the `clock` group of each routed array in [the Nangate45 characterization](../../data/openroad/nangate45_characterization.json)). The chip-level tree that brings each domain's clock from the die clock entry to the centre of each tile belongs to the placed floorplan. This page covers the part in between: from a tile's centre to the clock input of every characterized block or SRAM macro in that tile. The tree ends at those block clock pins. Everything after a pin is already in the block's characterized energy: the routed block's clock tree and flops, or whatever the SRAM macro's characterized access and leakage energy contain. The leaf pin is a primary input of the block, driven from outside it, so no cell in the block's power report draws its charge. The tree counts it once.

## Tiles and leaves

A member with an area record is laid out as identical square tiles. A compute unit gives `count` tiles that share `area_mm2` equally. Each leaf is one routed block. The leaf pitch is the die area of the largest detailed-routed Nangate45 array (`bf16ma` 8×8, 0.5864 mm²), whose own routed tree serves everything below the leaf. An SRAM level gives one tile per distribution region (the same regions as its address and data H-tree). Each leaf is one 4 KB OpenRAM macro clock input. Controllers have no separate area record. Off-die devices, links, routers and placed bus endpoints are outside the tiles. Each such member is listed under `outside` with its reason.

Each leaf ends on the input of the block's first clock buffer. That input is modeled as one X1 inverter input, C₀ = 1.759 fF. The leaf load is under 1 % of the switched capacitance in every example below.

## Nangate45 tiles: the chip assembly's buffered H-tree

On the Nangate45 technology (`45nm_freepdk45_vtl`) each tile's tree is built by `noblewoods.clock_htree`, the same code the [chip assembly](../design/CHIP_ASSEMBLY.md) uses for the die clock tree. Sinks fill the square tile on a near-square grid with the root at the tile centre. TritonCTS-style leaf groups (electrical effort ten buffer inputs, OpenROAD `SinkClustering.h`) each get a leaf CLKBUF_X3, and a region-halving H-tree joins the group centres on the setRC clock layer. A van Ginneken pass places the other buffers for least latest arrival within the Liberty max_capacitance and max_transition. Every tile buffer is `CLKBUF_X3`. The chip assembly instead builds the die tree with the reference flow's own rules ([data/openroad/openroad_clock_rules.json](../../data/openroad/openroad_clock_rules.json), from the OpenROAD source of the pinned image): TritonCTS H-tree arms take a `CLKBUF_X3` every four 56 um characterized segments and end at each one-sink region centre, and the trunk and pin wires take the resizer's max-wire-length repeaters, sized by target load and moved off placed macros. Both SPICE tiles below keep every buffer `CLKBUF_X3`; the bench refuses a tree with any other cell. Stages are timed with the Liberty rise and fall tables, carried slew and distributed Elmore wire. Energy is C·V² plus Liberty internal energy, and leakage and area come from Liberty. Nothing is fitted. A tile's sinks are not symmetric here, so the domain skew is the latest tile arrival less the earliest one. Technologies without a characterized clock buffer Liberty keep the analytical H-tree derived below.

## Constants

| Symbol | Value (45 nm, TT, 1.1 V) | Source |
| --- | --- | --- |
| V | 1.1 V | NanGate45 typical Liberty corner, `silicon/presets/45nm_freepdk45_vtl.yaml` |
| R₀ | 1726.2 Ω | Unit-inverter resistance from the measured FO4 delay, `R₀ = FO4 / (ln2 (γ + 4) C₀)`, in `silicon/presets/45nm_freepdk45_vtl.calibration.yaml` (ngspice-47 on the FreePDK45 VTL card) |
| C₀ | 1.759 fF | Unit-inverter (INV_X1) input capacitance, same calibration |
| γ | 0.886 | Output diffusion over input capacitance, same calibration |
| ρ | 3.501 | Logical-effort optimum stage effort, the root of ρ(ln ρ − 1) = γ (Sutherland, Sproull and Harris, *Logical Effort*, 1999, ch. 3; `silicon.links.optimal_stage_effort`) |
| r, c | 1.5 Ω/µm, 0.1569 fF/µm | Metal6, the semi-global routing role that the SRAM H-tree also uses. R is the NanGate45 LEF RPERSQ 0.21 / WIDTH 0.14. C comes from the FasterCap field solution in `data/fastercap/beol_nangate45.json` with two quiet neighbours. |
| s | 0.0014 | Measured short-circuit fraction of switched energy, same calibration |
| C_CK | 0.884 fF | DFF_X1 CK gate, used only in the routed comparison: its CK gate width (0.21 + 0.315 µm) over INV_X1's (0.415 + 0.63 µm) times C₀, from the NanGate45 CDL netlist in `silicon/cards/freepdk45/nangate45_cells.sp` |

## Derivation

**Geometry.** A tile of side S is split recursively, the longer side first. A binary level that splits a side of length a has two arms of a/4, from the parent centre to the centres of the two halves. B = ⌈log₂ N⌉ levels reach N leaves at 2^B positions. When N is less than 2^B, each level keeps only the arms that lead to present leaves. For a full square tree with L = B/2 H levels:

$$\ell_{root\to leaf} = \sum_{j=1}^{L} \left(\tfrac{S}{2^{j+1}} + \tfrac{S}{2^{j+1}}\right) = S\,(1 - 2^{-L}), \qquad \ell_{total} = \sum_{j=1}^{L} 3\cdot 2^{2j-1}\,\tfrac{S}{2^{j+1}} = \tfrac{3}{2}\,S\,(2^{L}-1).$$

**Stage delay.** A driver of size k (k unit inverters) drives n wires of length ℓ, each ending in a load C_L. Its Elmore time constant, with the 50 % crossing at ln 2 times it (Elmore, J. Appl. Phys. 19, 55, 1948), is:

$$\tau = \frac{R_0}{k}\left(\gamma k C_0 + n(c\ell + C_L)\right) + r\ell\left(\frac{c\ell}{2} + C_L\right), \qquad t_{50} = \ln 2\cdot\tau .$$

**Repeaters.** For a long arm cut into equal segments with repeaters of size k, the delay per unit length is smallest at

$$\ell_{opt} = \sqrt{\frac{2R_0C_0(1+\gamma)}{rc}} = 220.6\ \mu\text{m}, \qquad k_{opt} = \sqrt{\frac{R_0\,c}{r\,C_0}} = 10.13 .$$

These follow from minimizing τ/ℓ of the expression above. They match Bakoglu and Meindl, IEEE Trans. Electron Devices 32(5), 903–909, 1985, except for the distributed-wire coefficient (0.35 r c ℓ² here and 0.38 r c ℓ² there). An arm of length a gets ⌈a/ℓ_opt⌉ segments with k_opt repeaters between them.

**Branch buffers.** The tree is sized from the leaves upward. Each branch buffer drives both arms of its level. Its load is C_br = 2(c·ℓ_seg + C_next), where C_next is the first repeater's input (k_opt C₀) or, for a single-segment arm, the input of the next level's buffer or the leaf. Its size is k = max(1, C_br / (ρ C₀)), the logical-effort optimum. The insertion delay is the sum of the branch and repeater stage delays along one root-to-leaf path. All leaves of a tile see identical paths, so their nominal skew is zero. The reported domain skew is the spread of insertion delay among the domain's tiles before any balancing. The ngspice check below measures that spread directly. Clock-tree synthesis would pad the faster tiles to remove it.

**Energy.** Every node of the tree charges once and discharges once per cycle:

$$E_{cycle} = (1+s)\,V^2\left(c\,\ell_{total} + (1+\gamma)C_0\sum k + N\,C_L\right), \qquad P = E_{cycle}\, f_{domain}.$$

Leakage is the unit-inverter leakage from the same calibration times the total buffer size, at V. Buffer area uses the card's NanGate45 inverter area rule.

### Hand-worked tile

S = 400 µm, N = 4 leaves, C_L = C₀. The two levels have arms of a = 100 µm (shorter than ℓ_opt, so there are no repeaters), and c·a = 15.69 fF.

- Leaf level: k₂ = 2(15.69 + 1.759)/(3.501 × 1.759) = 5.667. τ₂ = (1726.2/5.667)(0.886 × 5.667 × 1.759 + 2 × 17.45) + 1.5 × 100 × (7.847 + 1.759) = 14.76 ps, so t₂ = 10.23 ps.
- Root level: k₁ = 2(15.69 + 5.667 × 1.759)/6.159 = 8.333. τ₁ = (1726.2/8.333)(12.99 + 51.32) + 150 × (7.847 + 9.969) = 15.99 ps, so t₁ = 11.09 ps.
- Insertion delay 21.32 ps. Switched capacitance: wire 600 µm × 0.1569 fF/µm = 94.16 fF, buffers 1.886 × 1.759 × (8.333 + 2 × 5.667) = 65.26 fF, leaves 7.04 fF, total 166.5 fF. E = 1.0014 × 1.21 × 166.5 fF = 0.2017 pJ per cycle, or 0.101 mW at 0.5 GHz.

`tests/test_clock_tree.py` recomputes these by the formulas above and requires the module to match.

### The clocked SRAM attention example

`noblewoods design examples/design/clock_domains.yaml` reports:

| Domain | Clock | Tile | Levels / leaves | Root to leaf | Wire | Buffers | Insertion | Energy | Power |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| array (compute:mxu) | 0.25 GHz | 1 × 4.221 mm | 6 / 31 blocks | 3.52 mm | 34.9 mm | 51 | 766.6 ps | 5.37 pJ | 1.34 mW |
| storage (memory:local) | 0.512 GHz | 1 × 4.950 mm | 8 / 512 macros | 4.74 mm | 178.2 mm | 373 | 1134.7 ps | 29.6 pJ | 15.2 mW |
| @compute:vpu | 0.39 GHz | 1 × 1.000 mm | 1 / 2 blocks | 0.25 mm | 0.50 mm | 1 | 78.3 ps | 0.083 pJ | 32.3 µW |

These are Nangate45 tiles, so the trees are the buffered CLKBUF_X3 H-tree of `noblewoods.clock_htree`; the hand-worked tile above is the analytical H-tree other technologies use.

Each routed `bf16ma` 8×8 block draws 40.3 pJ per cycle in its own clock tree (16.08 mW at 2.509 ns). If the array domain's 31 leaves were such blocks, the in-domain distribution would add about 0.4 % to the clock energy already in the block characterization. The controller of the storage domain has no area record and appears under `outside`.

## Charging

With `options.clock_distribution: charged`, each member tile's tree switches every cycle of its domain clock for the whole step. The member's charged power is (tiles × E_cycle × f_domain) plus the buffers' leakage, and the step charges that power times the step time. The energy appears as one component, `static:clock_tree`, which the console labels `clock tree`. Like the handoffs' installed idle clock, it is a time-proportional term:

- The energy and power totals and tokens per joule include it.
- The die power check counts the trees of members on the logic die. A member hosted on another die (such as carrier SRAM) counts in total power and not in the logic-die density.
- The stacked (HotSpot) power map adds each member's tree power to that member's own power key, so it heats the die and region the domain occupies.
- `exclude_terms: [static_power]` removes it, along with the handoff idle power.
- It is charged at the installed domain clock. A thermal or power throttle does not scale it, just as it does not scale the handoffs' idle clock.

Clock-crossing word energy and the handoffs' idle clock and leakage are already charged by the clock-domain model. The tree adds none of them, and every other energy component is unchanged. `tests/test_clock_tree.py` checks this component by component, along with the per-node power-map increments. The JSON adds `distribution.charged: true` and `distribution.charged_energy` (power, energy, hosts per domain and the boundary statement). `Report.options` records the mode.

For the example, charging moves tokens per joule from 924,848 to 860,921 (−6.9 %). Power per rank rises from 0.4202 W to 0.4514 W. The trees draw 31.2 mW: 2.79 mW in the array, 27.7 mW in storage, 2.4 µW in the vector bank and 0.71 mW of buffer leakage. That is 1.28 µJ per rank over the 41.2 µs step. Throughput and every other component are unchanged.

## Crossing energy by domain

The handoff characterization gives one energy per word for both synchronizers of a crossing. The split charges each crossing's word energy from the energy ledger (`clock crossing A ↔ B`, per rank), and its installed idle clock and leakage power, half to each endpoint domain. The domain sums therefore add up exactly to the charged crossing energy and the installed handoff idle power. The console and JSON list each crossing under both of its domains. For the example: array 1.20e-10 J (with storage), storage 6.07e-10 J (1.20e-10 J with array and 4.86e-10 J with @compute:vpu), and @compute:vpu 4.86e-10 J, all per rank for the evaluated step. The idle power over the step is listed beside each.

## Checks

**ngspice at held-out sizes.** `python -m noblewoods.derivations.clock_tree spice` builds the Nangate45 tile tree as a transistor netlist and writes [the record](../../data/derivations/clock_tree.json). Every buffer is the layout-extracted CLKBUF_X3 (`silicon/cards/freepdk45/nangate45_clkbuf_x3_lpe.sp`) on the FreePDK45 1.3 nominal card `gpdk45nm.m`, the pair the Nangate45 typical Liberty is reproduced with. Every arm is an RC π ladder with the setRC clock-layer r and c, and the leaves are X1 input loads. The two tiles (1.5 mm with 64 leaves and 0.6 mm with 16 leaves) are neither characterized blocks nor example designs. No constant of the model was taken from them.

- Stimulus: a 0.5 GHz pulse with 20 ps edges into a launch CLKBUF_X3 on its own rail, which drives the tree root.
- Strobe: 50 % crossings at the root input and at the first and last leaf, on the third rising and falling edges.
- Window: one period starting a quarter period before the third rising edge. The tree's rail charge is measured with the quiet leakage removed, and the root gate's charge on its rising edge is added. Leakage is the rail current with the clock low, against the Liberty `!A` state leakage.

| Tile | Insertion, model / SPICE | Energy per cycle, model / SPICE | Leakage, model / SPICE |
| --- | --- | --- | --- |
| 1.5 mm, 64 leaves | 354.7 / 352.1 ps (+0.75 %) | 1.597 / 1.633 pJ (−2.18 %) | 1.351 / 1.351 µW (0.0 %) |
| 0.6 mm, 16 leaves | 146.8 / 150.7 ps (−2.58 %) | 0.2895 / 0.2972 pJ (−2.58 %) | 0.3287 / 0.3287 µW (0.0 %) |
| Skew between the two tiles | 207.9 / 201.4 ps (+3.25 %) | | |

Each bench choice was varied on its own: source edge 10 and 40 ps, 16 instead of 4 π sections per segment, second and fourth cycle, 40 % and 60 % strobe, and a 0.25 GHz clock. No change moves either SPICE result by more than 0.26 %. The test holds the model within 15 % of SPICE on delay, energy, leakage and skew, and checks that the record is of the tree the code builds today.

**Routed clock power.** `python -m noblewoods.derivations.clock_tree routed` builds the same tree for each detailed-routed array in the Nangate45 characterization. Its inputs are a leaf at every flop (DFF_X1 CK load), the routed core area and the achieved period, with nothing fitted. The tree is compared with the routed clock-group power (internal plus switching, vectorless at target). It comes out 1.21–1.33 times the routed power with the tree on metal3 and 1.39–1.49 times on metal6, across all eight arrays (324 to 14,336 flops). OpenROAD's clock-tree synthesis clusters nearby flops under shared leaf buffers, which needs less wire than a tree with a branch to every flop. The ratio is nearly constant over a 44× range of flop count. For the in-domain trees, whose leaves are blocks and macros, this comparison bounds the method rather than calibrating it.

## Limits

- Tiles are squares of the recorded area. Placed floorplan rectangles, tile positions and the chip-level tree are not used here.
- Skew is the nominal Elmore spread. Process, voltage and temperature variation, wire-width variation and jitter are not modeled.
- The analytical H-tree is all inverters, so a leaf may receive the inverted clock. Clock gating is absent, and the clock switches every cycle.
- The metal6 layer and the X1 leaf input are design choices stated above. Metal7 would allow 586 µm between repeaters. The leaf inputs are under 1 % of the switched capacitance.
- The crossing split is a reporting convention. The characterization does not separate send-side and receive-side energy.
