# Power delivery: static IR drop and power/ground pads

`silicon.links` (power delivery section) derives the static IR drop of the on-die power grid and the number of power and ground pads a packaging option needs to hold a stated static budget. `python -m noblewoods.derivations.pdn` applies it to the banked 45 nm compute tile and writes `data/derivations/pdn.json`: the drop maps, the pad spacing and the signal pad sites each option keeps, the payload bandwidth density those sites allow, the resistive loss by the die that dissipates it, sensitivity lines and the ngspice checks.

The standalone pad-budget study sizes the pad grid under a static drop budget. Its signal-pad share is an upper bound that excludes electromigration, clock and repair lanes. A fabric design can independently declare its installed grid for thermal and electrical accounting. First-droop sizing is enabled by a package inductance assertion.

On designs with characterized always-clocked compute banks, a kernel-scoped board cap screens each kernel at the common tested compute clock. Clocked bank power scales with that clock throughout the step. Memory and package link clocks retain their declared operating points.

## Inputs and their sources

| Input | Value | Source |
| --- | --- | --- |
| Grid of one net | metal1 followpin rails 0.17 µm every 2.8 µm (x); metal4 stripes 0.48 µm every 28 µm (y); metal7 stripes 1.40 µm every 15 µm (x) | OpenROAD-flow-scripts `26Q4-689-g5878d7927` `flow/designs/nangate45/gcd/grid_strategy-M1-M4-M7.tcl`, the `PDN_TCL` of every block in `physical/openroad/flow/nangate45`; directions and the 1.4 µm row from the NanGate45 tech LEF. File hashes in `data/pdn/nangate45_orfs_grid.yaml`. |
| Resistance per square | metal1 0.38, metal4 0.21, metal7 0.075 Ω/sq | The tech preset's metal stack: `r_ohm_per_um × width_um` (the LEF `RPERSQ`); copper tcr from the preset for temperature. |
| Via stacks (mesh check only) | via1–3 5 Ω, via4–6 3 Ω per cut; cut arrays fill each overlap | NanGate45 tech LEF `RESISTANCE`, `WIDTH`, `SPACING`; enclosure not deducted (lower-bound stack R). |
| Pad footprint | microbump disk of diameter p/2; hybrid-bond square of side 0.569 p | The tech's own microbump (Zheng 2023) and hybrid-bond (Ayoub 2023) geometry. |
| Pad resistance | microbump 1.86 mΩ at 50 µm, hybrid bond 13.2 mΩ at 4 µm, ∝ 1/p² | The tech's `vertical` models. |
| Load | 0.238 W/mm² (INT8), 1.1 V | `examples/design/hbm_decode.yaml`: characterized MAC energy above clocked idle × 4096 MAC/cycle × 0.319 GHz, plus the active mesh's clocked idle and leakage, divided by its 11.36 mm² footprint. The BF16 mesh draws 0.178 W/mm² over 44.96 mm². |
| Budget | static supply collapse (VDD drop + VSS rise) ≤ 2.5 % of Vdd = 27.5 mV | Design input; 1 % and 5 % as sensitivity lines. |

## Derivation

**Sheet.** A layer of stripes of width w at pitch P conducts only along its stripes. Averaged over one pitch it is a sheet of resistance R□·P/w in that direction and open across it. Layers of one direction add in parallel, so one net is an anisotropic sheet:

$$r_x = \Big(\sum_{x\text{ layers}} \tfrac{w}{R_\square P}\Big)^{-1},\quad r_y = \Big(\sum_{y\text{ layers}} \tfrac{w}{R_\square P}\Big)^{-1}$$

For the NanGate45 block grid: r_x = (1.40/(0.075·15) + 0.17/(0.38·2.8))⁻¹ = 0.712 Ω/sq, r_y = 0.21·28/0.48 = 12.25 Ω/sq. Vertical spreading is 17× weaker than horizontal.

**Equation and scaling.** With a uniform load J (A per area) the potential obeys \(\partial_x^2 V / r_x + \partial_y^2 V / r_y = J\). Substituting \(y' = s\,y\), \(s = \sqrt{r_y/r_x}\) gives an isotropic sheet of \(r = \sqrt{r_x r_y}\) carrying \(J/s\) per scaled area. A pad of radius a becomes an ellipse with semi-axes a and a·s.

**Unit cell.** VDD pads repeat every k sites of the p-pitch pad array in x and y, VSS pads on an interleaved sub-lattice, so the power/ground share of sites is 2/k². An interior cell of side L = k·p with periodic boundaries is exact for the array interior. The cell current is \(I = J L^2\).

**Hand formula.** In the scaled frame the cell is \(L_1 \times L_2\) (the shorter side first). The pad current spreads radially into a strip of width \(L_1\); a row of sources at spacing \(L_1\) has the near field \(-(rI/2\pi)\ln(2\pi\rho/L_1)\), which gives the drop from the pad (conformal radius a) to the strip's uniform flow. Along the strip a uniform sink fed from the pad line drops \(\int_0^{L_2/2} r (I/L_1)(1/2 - y/L_2)\,dy = r J' L_2^2/8\) with \(J' = J/s\). So

$$\Delta V_{max} \approx \frac{rI}{2\pi}\ln\frac{L_1}{2\pi a} + \frac{r_x J L_2^2}{8}.$$

A disk pad has the conformal radius (a + a·s)/2 of its ellipse. A square of side c has Γ(1/4)²/(4π^{3/2})·c = 0.590 c, taken with the same (1 + s)/2 factor. The full-contact formula lies within 13 % below the unmasked lattice over the tested aspect ratios 1–4 and both pad shapes (`tests/test_derivations_pdn.py`). A stripe-masked pad uses the smaller contact footprint in the lattice solve.

**Lattice.** The model solves the scaled cell on a periodic square lattice (nine nodes across the pad's smaller scaled dimension; 9 → 18 nodes moves the drop 0.3 %). The pad lands on the top stripes: it contacts the sheet only along the metal7 stripe through its centre (and any other metal7 stripe it covers). The periodic Green's function comes from the FFT of 1/λ(k) with λ = g_x(2 − 2cos k_x) + g_y(2 − 2cos k_y); the pad nodes are held at one potential by a small dense solve. The solver matches a direct nodal solve to 1e-9, and the maximum relative difference on the identical ngspice lattice is 3.1e-12.

**Pad count.** Each net's drop is the lattice maximum plus I·R_pad. The supply collapses by twice that (VSS mirrors VDD). The derivation takes the largest k that keeps the collapse within the budget, so the next larger k fails it.

**Loss and where it dissipates.** The grid dissipates \(\sum_n i_n (V_{pad} - V_n)\) (Tellegen) on the die that carries it. Each pad dissipates I²R_pad; a hybrid bond's loss is split half to each bonded die (the bond convention of `link_power_split`), a microbump's half to the die and half to the package or interposer.

## Results (reference tile, 25 °C, 2.5 % budget)

| Option | Pad pitch | P/G pad spacing | P/G share of sites | Static collapse | Loss on the die |
| --- | ---: | ---: | ---: | ---: | ---: |
| Microbump | 50 µm | 150 µm (k = 3) | 22.2 % | 19.9 mV | 3.23 mW/mm² |
| Interposer (die microbumps) | 50 µm | 150 µm | 22.2 % and 107 signal bumps lost per mm of a 1.2 mm deep shoreline | 19.9 mV | 3.23 mW/mm² |
| Hybrid bonds `hybrid_sram` and `hybrid_sedram` | 10 µm | 150 µm (k = 15) | 0.89 % | 24.4 mV | 4.20 mW/mm² |
| Hybrid bond used by the packaging and carrier designs | 9 µm | 153 µm (k = 17) | 0.69 % | 25.4 mV | 4.38 mW/mm² |

Grid spreading sets the spacing. A 50 µm microbump drops 9 µV and a 10 µm hybrid bond drops 10 µV per net. The grid drops 10–13 mV per net. The weak metal4 direction dominates. A 200 µm microbump spacing exceeds the voltage budget at the INT8 mesh load.

The microbump cell reaches 9.95 mV per net at 25 °C, 10.93 mV at 50 °C, and 12.89 mV at 100 °C (`maps` in the JSON).

A 1 % voltage budget reserves 50 % of microbump sites and 2.0 % of `hybrid_sram` sites. A 5 % budget reserves 12.5 % and 0.45 %, respectively. Doubling either the load density or the metal4 and metal7 stripe pitches raises those shares to 50 % and 1.65 %. At four times the load density the microbump field exceeds the voltage budget even with its densest supply lattice. The BF16 mesh load requires shares of 22.2 % and 0.62 %.

## Link bandwidth density (opt-in, labelled)

The fabric catalog declares that a quarter of each hybrid-bond attachment's sites carry payload. The static grid leaves up to 99.1 % at their 10 µm pitch, equivalent to 9.91 Tb/s/mm² at 1 Gb/s per lane before clock, repair and first-droop reservations. Attachments that declare `data_fraction: pdn` use the share for their pitch from `data/derivations/pdn.json`. The fabric reports the source and rejects unsupported pitches.

Edge-geometry interposer media keep their cited beachfront density, which comes from measured designs with their own power pads; the derivation reports only the shoreline bumps a static P/G map would take.

## Checks against an explicit mesh (ngspice 42)

The homogenised sheet is checked against an explicit netlist of the same grid: every metal1 rail, metal4 and metal7 stripe of one net, the via stacks at every crossing, the pad shorting the metal7 stripes under it to an ideal 0 V source, and a DC sink J × 2.8 µm per µm of rail on every rail node. The cell is a torus. Cells and placements are held out: none is used by the option table, and nothing in the model is fitted. Operating point analysis has no stimulus window or strobe; the varied inputs are the rail discretisation and the pad placement.

| Case | Mesh max drop | Lattice max drop | Lattice − mesh |
| --- | ---: | ---: | ---: |
| 420 × 420 µm, microbump pad on a stripe crossing | 93.2 mV | 96.3 mV | +3.4 % |
| same, rails split every 1.4 µm instead of 2.8 µm | 93.2 mV | 96.3 mV | +3.4 % (rail discretisation: < 0.01 %) |
| same pad between stripes (touches two metal7 stripes) | 75.7 mV | 96.3 mV | +27 % |
| 840 × 420 µm, microbump on a crossing | 152.0 mV | 159.1 mV | +4.7 % |
| 420 × 420 µm, 5.1 µm hybrid-bond pad on a crossing | 98.8 mV | 115.2 mV | +17 % |

The lattice is conservative in every case: it never predicts less drop than the explicit grid. A pad that covers two metal7 stripes drops 19 % less than one centred on a stripe, which the model does not credit.

## Charge the grid in a fabric design

[Power delivery example](../examples/design/power_delivery.yaml) declares one supplied die per rank, a characterized grid, the pad shape family and pitch, the installed pad spacing in sites, and `max_dc_drop_fraction`. Run `noblewoods design examples/design/power_delivery.yaml` for the steady-state result or add `--inspect` for the installed area budget. The square pad cell must fit both die dimensions. The stripe template requires matching wiring characterization. The optional `grid_temperature_c` sets a fixed sheet resistance corner and defaults to the wiring technology's nominal temperature.

The periodic lattice returns the one-net dissipative resistance $R_{cell}=\sum_n i_n\Delta V_n/I_{cell}^2$. A die of area $A$ has an effective $N=A/(kp)^2$ identical cells in parallel per net, where $p$ is pad pitch and $k$ is the spacing in sites. The grid loop resistance is $2R_{cell}/N$. With stage-average local die demand $P_{load}$ and nominal supply $V$, the evaluator uses $I=P_{load}/V$ and adds $2R_{cell}I^2/N$ watts to the die. The peak grid drop uses the cell's maximum node drop per unit current with the same factor $2/N$. This is a small-drop approximation with uniform current density and a periodic interior. The evaluator holds the declared grid resistance fixed over a solve and leaves package and bond dissipation outside this grid charge. The pad-budget study retains its separate bond-loss accounting.

The generated HotSpot map distributes each die's grid watts by block area on its active face. Only placed blocks on the named supplied die contribute current, under the assumption that they share the declared rail. The solver uses local load after leakage adjustment and before grid heat is added. Each active rank contributes a standby loss and a load-dependent difference to the energy ledger. The installed idle allowance includes idle rank standby loss. The logic die's reported density includes its grid heat. The detailed map describes one representative package. The package groups give rank-level losses and package counts for installed totals.

When an attachment derives its pad share or shoreline density from the PDN study, HotSpot uses the study's on-die grid loss for the attachment's host die. For a carrier bond this is the supplied carrier. The model scales the tabulated grid loss per area by die area and by the square of the ratio of the die's pre-grid power density to the reference tile's power density. The whole-die approximation uses the highest derived grid resistance when several pad fields serve one die. An explicit grid declaration takes precedence on its die. The ledger names the die for each derived loss, and the HotSpot map distributes the watts across that die's blocks. The derived charge covers the grid conductors. Bond dissipation and DC qualification have separate models.

The DC check compares the largest modeled rail drop with the declared fraction of nominal supply. Declarations are limited to a 5% engineering screen. At constant power, a 5% drop already implies a local current multiplier of 1/0.95 before further drop feedback. The example declares 2.5%. Results above the budget provide diagnostic timing and heat and withhold qualified power and efficiency. In steady-only mode, the kernel cap uses the full kernel board demand as an upper bound on supplied-die demand. For named package networks, it replaces each kernel's mean rank-attributed network load with that kernel's busiest rank load before calculating the drop and quadratic loss bounds. Steady-only charged heat and energy use the stage-average load.

With a transient package trace, the evaluator sums overlapping operation loads on the supplied die and integrates $R I^2$ over each interval of constant scheduled load. It then averages that loss into the HotSpot time bins. The same energy enters the continuous map and stage ledger as mean watts. For example, at rail voltage $V$, 2 W for one second followed by one second of idle at zero standby dissipates $R(2\,\mathrm{W}/V)^2 \times 1\,\mathrm{s}$. Applying the law to the 1 W mean for two seconds would charge half as much. The DC check uses the peak scheduled die load even for a stage-average board cap. A kernel-scoped board cap uses an upper bound from the scheduled board dynamic peak, maximum standby, and peak grid loss.

The electrical envelope assumes uniform die current density at fixed supply voltage and grid temperature. Spatial current concentration, activity below the operation-level schedule, transport without a joint endpoint map, unequal rank loads and voltage-changing clock trials need additional qualification. A missing placement or leakage solution leaves the board constraint unchecked. The periodic stripe-mesh comparison qualifies the sheet approximation over its test cells. A routed floorplan power grid requires separate validation.

## Size first-droop decoupling capacitance

Declare `asserted.package.inductance_ph` with `value`, `source`, and `scope: package`. Use the effective supply-and-return loop inductance seen by the named die's rail. A bare number is in pH. Quantities with pH, nH or H are accepted. In `hardware.power_delivery.first_droop`, declare `current_step_a` ($\Delta I$), `droop_budget_v` ($\Delta V$), and a `source` for the load step and incremental voltage budget. Without the assertion, the grid reports `dynamic droop not evaluated: no package inductance given` and reserves no decap area.

A lossless package inductor $L$ feeding a die capacitor $C$ obeys $L\,di_L/dt=-v$ and $C\,dv/dt=i_L-\Delta I$ about the initial steady state. At a load step, $v(0)=0$ and $dv/dt(0)=-\Delta I/C$. Solving gives the voltage deviation $v(t)=-\Delta I\sqrt{L/C}\sin(t/\sqrt{LC})$. The LC resonance is at $f_0=1/(2\pi\sqrt{LC})$ and the first peak occurs at $t_{pk}=(\pi/2)\sqrt{LC}$. Sizing to the budget gives $C=L(\Delta I/\Delta V)^2$. The reported first peak is the excursion with that amount of decap installed.

The ideal MOS decap density is $\rho_C=\epsilon_0\epsilon_{rox}/t_{oxe}$. The [FreePDK45 nominal NMOS VTL device card](../silicon/cards/freepdk45/NMOS_VTL_nom.inc) gives `epsrox = 3.9` and `toxe = 1.14e-9` m, which yield about 30 fF/µm² (30 nF/mm²). The evaluator divides $C$ by this density and reserves the result on the named die alongside compute, SRAM and controllers.

The example's hypothetical 100 pH, 0.5 A and 50 mV give 10 nF, about 0.33 mm² of gate area, a 159 MHz resonance and a 1.57 ns first peak. Doubling inductance doubles capacitance and area. Doubling step current quadruples them. The LC excursion is incremental to the steady resistive drop. The ideal gate area is a lower bound on a laid-out decap footprint, which also depends on bias and layout overhead. The model omits package damping, existing logic capacitance, finite current rise time and transient heat.
