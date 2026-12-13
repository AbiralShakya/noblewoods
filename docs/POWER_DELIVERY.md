# Power delivery: static IR drop and power/ground pads

`silicon.links` (power delivery section) derives the static IR drop of the on-die power grid and the number of power and ground pads a packaging option needs to hold a stated static budget. `python -m noblewoods.derivations.pdn` applies it to the banked 45 nm compute tile and writes `data/derivations/pdn.json`: the drop maps, the pad spacing and the signal pad sites each option keeps, the payload bandwidth density those sites allow, the resistive loss by the die that dissipates it, sensitivity lines and the ngspice checks.

Scope: static (DC) drop only. First-droop L di/dt, decap resonance, electromigration limits per pad, package-side resistance beyond the bond and clock or repair lanes are not included. The power/ground share is therefore a lower bound and the signal share an upper bound. The evaluator's default results do not change; the pad share enters link bandwidth density only for an attachment that opts in (below).

## Inputs and their sources

| Input | Value | Source |
| --- | --- | --- |
| Grid of one net | metal1 followpin rails 0.17 µm every 2.8 µm (x); metal4 stripes 0.48 µm every 28 µm (y); metal7 stripes 1.40 µm every 15 µm (x) | OpenROAD-flow-scripts `26Q4-689-g5878d7927` `flow/designs/nangate45/gcd/grid_strategy-M1-M4-M7.tcl`, the `PDN_TCL` of every block in `physical/openroad/flow/nangate45`; directions and the 1.4 µm row from the NanGate45 tech LEF. File hashes in `data/pdn/nangate45_orfs_grid.yaml`. |
| Resistance per square | metal1 0.38, metal4 0.21, metal7 0.075 Ω/sq | The tech preset's metal stack: `r_ohm_per_um × width_um` (the LEF `RPERSQ`); copper tcr from the preset for temperature. |
| Via stacks (mesh check only) | via1–3 5 Ω, via4–6 3 Ω per cut; cut arrays fill each overlap | NanGate45 tech LEF `RESISTANCE`, `WIDTH`, `SPACING`; enclosure not deducted (lower-bound stack R). |
| Pad footprint | microbump disk of diameter p/2; hybrid-bond square of side 0.569 p | The tech's own microbump (Zheng 2023) and hybrid-bond (Ayoub 2023) geometry. |
| Pad resistance | microbump 1.86 mΩ at 50 µm, hybrid bond 13.2 mΩ at 4 µm, ∝ 1/p² | The tech's `vertical` models. |
| Load | 0.196 W/mm² (bf16) over one 64×64 array, 1.1 V | `examples/design/hbm_decode.yaml`: characterized MAC energy × 2048 MAC/cycle × 0.39 GHz + the array's leakage, over its area. |
| Budget | static supply collapse (VDD drop + VSS rise) ≤ 2.5 % of Vdd = 27.5 mV | Design input; 1 % and 5 % as sensitivity lines. |

## Derivation

**Sheet.** A layer of stripes of width w at pitch P conducts only along its stripes. Averaged over one pitch it is a sheet of resistance R□·P/w in that direction and open across it. Layers of one direction add in parallel, so one net is an anisotropic sheet:

$$r_x = \Big(\sum_{x\text{ layers}} \tfrac{w}{R_\square P}\Big)^{-1},\quad r_y = \Big(\sum_{y\text{ layers}} \tfrac{w}{R_\square P}\Big)^{-1}$$

For the NanGate45 block grid: r_x = (1.40/(0.075·15) + 0.17/(0.38·2.8))⁻¹ = 0.712 Ω/sq, r_y = 0.21·28/0.48 = 12.25 Ω/sq. Vertical spreading is 17× weaker than horizontal.

**Equation and scaling.** With a uniform load J (A per area) the potential obeys \(\partial_x^2 V / r_x + \partial_y^2 V / r_y = J\). Substituting \(y' = s\,y\), \(s = \sqrt{r_y/r_x}\) gives an isotropic sheet of \(r = \sqrt{r_x r_y}\) carrying \(J/s\) per scaled area. A pad of radius a becomes an ellipse with semi-axes a and a·s.

**Unit cell.** VDD pads repeat every k sites of the p-pitch pad array in x and y, VSS pads on an interleaved sub-lattice, so the power/ground share of sites is 2/k². An interior cell of side L = k·p with periodic boundaries is exact for the array interior. The cell current is \(I = J L^2\).

**Hand formula.** In the scaled frame the cell is \(L_1 \times L_2\) (the shorter side first). The pad current spreads radially into a strip of width \(L_1\); a row of sources at spacing \(L_1\) has the near field \(-(rI/2\pi)\ln(2\pi\rho/L_1)\), which gives the drop from the pad (conformal radius a) to the strip's uniform flow. Along the strip a uniform sink fed from the pad line drops \(\int_0^{L_2/2} r (I/L_1)(1/2 - y/L_2)\,dy = r J' L_2^2/8\) with \(J' = J/s\). So

$$\Delta V_{max} \approx \frac{rI}{2\pi}\ln\frac{L_1}{2\pi a} + \frac{r_x J L_2^2}{8}.$$

A disk pad has the conformal radius (a + a·s)/2 of its ellipse; a square of side c has Γ(1/4)²/(4π^{3/2})·c = 0.590 c, taken with the same (1 + s)/2 factor. The formula lies within 13 % below the exact lattice over aspect ratios 1–4 and both pad shapes (`tests/test_derivations_pdn.py`); it is a hand check, not the model.

**Lattice.** The model solves the scaled cell on a periodic square lattice (nine nodes across the pad's smaller scaled dimension; 9 → 18 nodes moves the drop 0.3 %). The pad lands on the top stripes: it contacts the sheet only along the metal7 stripe through its centre (and any other metal7 stripe it covers). The periodic Green's function comes from the FFT of 1/λ(k) with λ = g_x(2 − 2cos k_x) + g_y(2 − 2cos k_y); the pad nodes are held at one potential by a small dense solve. The solver matches a direct nodal solve to 1e-9 and ngspice on the identical lattice to 2e-12.

**Pad count.** Each net's drop is the lattice maximum plus I·R_pad. The supply collapses by twice that (VSS mirrors VDD). The derivation takes the largest k that keeps the collapse within the budget, so the next larger k fails it.

**Loss and where it dissipates.** The grid dissipates \(\sum_n i_n (V_{pad} - V_n)\) (Tellegen) on the die that carries it. Each pad dissipates I²R_pad; a hybrid bond's loss is split half to each bonded die (the bond convention of `link_power_split`), a microbump's half to the die and half to the package or interposer.

## Results (reference tile, 25 °C, 2.5 % budget)

| Option | Pad pitch | P/G pad spacing | P/G share of sites | Static collapse | Loss on the die |
| --- | ---: | ---: | ---: | ---: | ---: |
| Microbump | 50 µm | 150 µm (k = 3) | 22.2 % | 16.4 mV | 2.19 mW/mm² (1.1 % of tile power) |
| Interposer (die microbumps) | 50 µm | 150 µm | 22.2 %; 107 signal bumps lost per mm of a 1.2 mm deep shoreline | 16.4 mV | 2.19 mW/mm² |
| Hybrid bond `hybrid_sram` | 9 µm | 171 µm (k = 19) | 0.55 % | 26.7 mV | 3.81 mW/mm² (1.9 %) |
| Hybrid bond `hybrid_sedram` | 3 µm | 165 µm (k = 55) | 0.066 % | 26.9 mV | 3.89 mW/mm² (2.0 %) |

The grid, not the pads, sets the spacing: a 50 µm microbump drops 7 µV, a 3 µm hybrid bond 0.11 mV, against 8–13 mV of grid spreading per net. The weak metal4 direction dominates. Microbumps come in steps of whole sites (k = 4 would exceed the budget), so their share jumps from 12.5 % to 22.2 %; fine bonds place power pads where the grid needs them and lose almost no sites.

Drop map of one net in the microbump cell (pad at the corners, 25 °C): 0 at the pad, 1.4–2.6 mV along the pad's row, 8.2 mV at the cell centre. At 50 °C (the tile presets' declared junction) the maximum is 9.0 mV and at 100 °C 10.6 mV per net (`maps` in the JSON).

Sensitivity (P/G share of sites, microbump / `hybrid_sram`): budget 1 % → 50 % / 1.4 %, 5 % → 8 % / 0.30 %; power density ×2 → 50 % / 1.0 %, ×4 → 50 % / 2.0 %; the ORFS platform default grid (metal4 and metal7 at twice the pitch) → 50 % / 1.0 %; int8 peak load → 12.5 % / 0.35 %; 100 °C → 22.2 % / 0.69 %.

## Link bandwidth density (opt-in, labelled)

The fabric catalog declares that a quarter of each hybrid-bond attachment's sites carry payload. The derivation's static pad share allows at most 99.4 % (`hybrid_sram`: 24.6 Tb/s/mm² against the declared 6.2) and 99.9 % (`hybrid_sedram`: 28.9 against 7.2). These are upper bounds: clock, repair and first-droop pads are not deducted. An attachment opts in with `data_fraction: pdn` in the catalog; the fabric then reads the derived share from `data/derivations/pdn.json` at the attachment's pitch, records it as `data_fraction_source`, and refuses an attachment whose pitch has no derivation. No attachment opts in by default.

Edge-geometry interposer media keep their cited beachfront density, which comes from measured designs with their own power pads; the derivation reports only the shoreline bumps a static P/G map would take.

## Checks against an explicit mesh (ngspice 42)

The homogenised sheet is checked against an explicit netlist of the same grid: every metal1 rail, metal4 and metal7 stripe of one net, the via stacks at every crossing, the pad shorting the metal7 stripes under it to an ideal 0 V source, and a DC sink J × 2.8 µm per µm of rail on every rail node. The cell is a torus. Cells and placements are held out: none is used by the option table, and nothing in the model is fitted. Operating point analysis has no stimulus window or strobe; the varied inputs are the rail discretisation and the pad placement.

| Case | Mesh max drop | Lattice max drop | Lattice − mesh |
| --- | ---: | ---: | ---: |
| 420 × 420 µm, microbump pad on a stripe crossing | 76.7 mV | 79.3 mV | +3.4 % |
| same, rails split every 1.4 µm instead of 2.8 µm | 76.7 mV | 79.3 mV | +3.4 % (rail discretisation: < 0.01 %) |
| same pad between stripes (touches two metal7 stripes) | 62.3 mV | 79.3 mV | +27 % |
| 840 × 420 µm, microbump on a crossing | 125.1 mV | 131.0 mV | +4.7 % |
| 420 × 420 µm, 5.1 µm hybrid-bond pad on a crossing | 81.4 mV | 94.9 mV | +17 % |

The lattice is conservative in every case: it never predicts less drop than the explicit grid. A pad that covers two metal7 stripes drops 19 % less than one centred on a stripe, which the model does not credit.

## First droop (hand derivation; not implemented)

The die's supply node with on-die capacitance C (explicit MOS decap plus non-switching circuit capacitance) is fed through the loop inductance L and resistance R of pads, package and board. For a load step ΔI, the die voltage follows the impedance \(Z(s) = (R + sL)/(1 + sRC + s^2LC)\). With \(\omega_0 = 1/\sqrt{LC}\) and \(\zeta = (R/2)\sqrt{C/L} < 1\): in the lossless limit the droop peaks at \(\Delta I\sqrt{L/C}\) a quarter period after the step; R adds \(\Delta I R\) at long times and damps the first peak by about \(e^{-\zeta\pi/2}\). The resonance is at \(f_0 = \omega_0/2\pi\). A linear current ramp of duration \(t_r\) scales the lossless peak by \(|\sin(\omega_0 t_r/2)|/(\omega_0 t_r/2) \le 2/(\omega_0 t_r)\): a 64 × 64 weight-stationary array fills along its diagonal over 127 cycles (326 ns at 0.39 GHz), while a stall release can switch every PE in one cycle. Gate oxide capacitance per area follows from the card, \(\varepsilon_{ox}/t_{oxe}\) = 3.9 ε₀ / 1.14 nm = 30 fF/µm² (FreePDK45 NMOS_VTL). Evaluating it needs the package loop inductance and a decap area, which the repository does not yet state; it would add pads (an L di/dt term per pad pair) to the static count above.
