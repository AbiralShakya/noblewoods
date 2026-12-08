# `noblewoods` — VLSI Circuits & Physical Design POV

**Audience:** VLSI Circuit & Packaging Researchers (ECE 462 / ISSCC / JSSC / DAC level of rigor)  
**Scope:** Single-node **45 nm CMOS** comparison of **2D planar on-chip networks (`M4/M6/M8`)**, **2.5D passive silicon interposers**, and **3D face-to-face (F2F) Cu-Cu hybrid-bonded interconnects** for a `256×256` systolic MAC array + banked SRAM running LLM decode/prefill—evaluating **energy (`pJ/bit`)**, **delay (`ps`)**, **bandwidth density (`TB/s/mm²`)**, and **layout-limited pitch ($p^*$)**.  
**Scope Guardrail:** Strictly anchored in 45 nm circuits and layout geometry; excludes 7 nm nodes, 3D thermal/IR-drop networks, DRAM refresh/yield Monte Carlo, and cluster networking.

---

## 1. 45 nm BSIM4 Calibration & Transistor Baseline

All circuit sweeps are simulated in **`ngspice 47`** using a 45 nm BSIM4 (Level 54) compact model (`BSIM4_45NM_MODELS` in `silicon/spice_gen.py`), with matching Cadence Spectre `.scs` decks exported to `cadence_decks/` for course-PDK calibration.

* **FO4 Calibration (`gen_fo4_calibration_cir`, $V_{\text{DD}} = 1.0\text{ V}$):** 5-stage inverter chain (`1x -> 4x -> 16x -> 64x`, $L=45\text{ nm}$, $W_n=180\text{ nm}$, $W_p=360\text{ nm}$) measures **$t_{pHL} = 13.25\text{ ps}$, $t_{pLH} = 12.78\text{ ps} \implies \mathbf{FO4 = 13.01\text{ ps}}$**, and $E_{4\times,\text{cycle}} = 0.01783\text{ pJ}$, calibrating analytical unit constants to **$C_{\text{in,1x}} = 0.89\text{ fF}$, $R_{\text{inv,1x}} = 4.23\text{ k}\Omega$, $\gamma = 1.0$**.
* **Short-Channel $\alpha$-Power Scaling:** With $V_{\text{th}} \approx 0.32\text{ V}$ and velocity-saturation exponent $\alpha = 1.35$:
  $$R_{\text{eff}}(V_{\text{DD}}) = R_{\text{nom}} \frac{V_{\text{DD}}}{V_{\text{DD,nom}}} \left(\frac{V_{\text{DD,nom}} - V_{\text{th}}}{V_{\text{DD}} - V_{\text{th}}}\right)^\alpha$$
  Measured `ngspice` $V_{\text{DD}}$ scaling (`0.60 V -> 1.00 V`):
  * `2D M6 2.0 mm`: `180.3 ps / 0.0697 pJ` (`0.60 V`) $\to$ `127.5 ps / 0.2773 pJ` (`1.00 V`)
  * `3D 4 µm Hybrid Bond`: `47.4 ps / 0.00131 pJ` (`0.60 V`) $\to$ `26.7 ps / 0.00429 pJ` (`1.00 V`)

---

## 2. 2D On-Chip Interconnects: Bakoglu Repeaters & SPICE Error Analysis

For metal layer $r_w, c_w$ (`M4`: `2.20 Ω/µm, 0.190 fF/µm`; `M6`: `0.65 Ω/µm, 0.198 fF/µm`; `M8`: `0.09 Ω/µm, 0.210 fF/µm`), Bakoglu optimal repeater spacing and sizing are:
$$\ell_{\text{opt}} = \sqrt{\frac{2 R_{\text{eff}} C_{\text{in}} (1 + \gamma)}{r_w c_w}}, \qquad k_{\text{opt}} = \sqrt{\frac{R_{\text{eff}} c_w}{r_w C_{\text{in}}}}$$

### Distributed `4-π`-Section `ngspice` vs. Closed-Form Elmore (`results/day1_summary.json`, `fig1`)
| 2D `M6` Length ($\mu\text{m}$) | SPICE Delay (ps) | Analytical Delay (ps) | Delay Err | SPICE $E_{\text{rand}}$ (pJ/b) | Analytical $E_{\text{rand}}$ (pJ/b) | Energy Err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 500 | 30.28 | 31.48 | 4.0% | 0.0812 | 0.0632 | 22.1% |
| 1000 | 62.95 | 60.76 | 3.5% | 0.1481 | 0.1268 | 14.4% |
| 2000 | 127.46 | 121.53 | 4.7% | 0.2773 | 0.2347 | 15.3% |
| 4000 | 257.11 | 243.05 | 5.5% | 0.5356 | 0.4504 | 15.9% |
| 6000 | 386.75 | 364.58 | 5.7% | 0.8095 | 0.6662 | 17.7% |

* **Physical source of the ~15% energy offset:** BSIM4 `cgdo`/`cgso` overlap Miller capacitance ($2\Delta V_{\text{DD}}$), crowbar short-circuit current during RC-slewed repeater transitions, and subthreshold leakage across `N_rep` stages (`~180 nA/1x` in our 45 nm HP deck).
* **Adjacent-Wire Miller Coupling (`2D M6 2 mm` in `ngspice`):** `same` switching = `86.9 ps / 0.807 pJ/cycle`, `quiet` = `127.5 ps / 1.109 pJ/cycle`, `opposite` = `166.5 ps / 1.413 pJ/cycle` (**`1.92×` delay swing, `1.75×` energy swing**).

---

## 3. 2.5D Passive Interposer vs. 3D Hybrid Bonding

* **2.5D Passive Silicon Interposer (`gen_25d_interposer_cir`):** Models a `3`-stage logical-effort TX driver $\to$ `35 µm` microbump (`55 fF`, `0.25 Ω`) $\to$ `6-π` unrepeated Cu RDL (`35 Ω/mm`, `180 fF/mm`) $\to$ microbump $\to$ `4×` RX. Live `ngspice` matches Elmore within **`0.2%–3.5%` delay error** and **`5.7%–12.8%` energy error** (`1–8 mm`). Thick RDL cuts wire energy below `M6` repeaters at `4–8 mm` (`0.296` vs. `0.536 pJ/b`), **but `35 µm` microbump shoreline restricts tile bandwidth to `0.37 TB/s`**.
* **3D F2F Hybrid Bond (`gen_3d_bond_grid_cir`):** Literature-bounded Cu-Cu pad + vertical via (`0.1–1.0 fF` at `1–5 µm` up to `1–7.2 fF` at `10 µm` per TSMC SoIC/IMEC/ISSCC, plus `M6` stub and `[0.5×, 2.0×]` sensitivity band) in a **$3\times 3$ coupled grid** (4 axial + 4 diagonal neighbors):
  * `p = 4 µm` (`1.0 V`): `26.73 ps` delay, **`0.00429 pJ/random bit`** (`0.0171 pJ` per `0->1->0` switch; `same = 0.0142`, `opposite = 0.0201 pJ`).
  * `p = 40 µm` microbump: `49.63 ps`, **`0.0301 pJ/random bit`** (`7.0×` higher energy).

---

## 4. Transistor-Level StrongARM Sense-Amp Crossover & $V_{\text{os}}$ Margin (`fig6`)

To test reduced-swing signaling (`E_wire = C_w V_DD V_swing`), we built a **`0–250 mV` NMOS pull-up transmitter + clocked PMOS-input StrongARM latch** (`gen_low_swing_sa_link_cir`, `V_SG = 0.75 V >> |V_thp|`) in `ngspice`:

* **2D `M6` `5.0 mm`:** Full-swing repeated CMOS burns `2.662 pJ/cycle` (`322.2 ps`). `250 mV` + StrongARM SA drops cycle energy **`11.5×` to `0.232 pJ/cycle`** (`1801.6 ps` unrepeated RC settle).
* **3D `4.0 µm` Hybrid Bond:** The clocked StrongARM latch + `4×` clock buffer imposes an irreducible **`~32 fJ/cycle` fixed energy floor** every clock edge (`0.0338 pJ/cycle` total, `147.5 ps`), making it **`2.0×` worse in cycle energy (`~8×` worse at $\alpha_{01}=0.25$)** and **`5.5×` slower** than a bare full-swing inverter (`0.0171 pJ/cycle`, `26.7 ps`).
* **Input Offset Metastability ($V_{\text{os}}$ Sweep):** Sweeping worst-case opposing offset $V_{\text{os}} \in [0, 125]\text{ mV}$ at $V_{\text{swing}} = 250\text{ mV}$ slows regeneration from `146.9 ps -> 160.3 ps` while crowbar latch energy climbs `33.7 -> 37.3 fJ` right before latch failure.

---

## 5. Layout Pitch Wall ($p^*$), Wide-and-Slow $V_{\text{DD}}$, and 2D Floorplan Patterns

* **Layout Pitch Floor (`fig2`):** Effective bond pitch is $p_{\text{eff}} = \max(p, \sqrt{A_{\text{I/O}}})$. Sense-amp area (`25 µm²` $\implies p^* = 5.0\,\mu\text{m}$) caps density at `~1.9 TB/s/mm²`; bare inverter (`2.25 µm²` $\implies p^* = 1.5\,\mu\text{m}$) reaches `~21 TB/s/mm²`; `4:1 SerDes` (`64 µm² / 4` $\implies p^*_{\text{eff}} = 4.0\,\mu\text{m}$) bypasses coarse bond pitch at `+28 fJ/bit` mux/clock cost.
* **Wide-and-Slow $V_{\text{DD}}$ Scaling:** 3D lane surplus lets $V_{\text{DD,link}}$ drop to `0.50–0.65 V` (`1.07–1.65 fJ/bit` link energy), while 2D `M8` (`1.97 TB/s`) is forced near `1.0 V` (`1.234 pJ/bit`).
* **2D Layout Mitigation vs. 3D Overhang (`fig7`, `fig9`):** Clustering 2D into a `4×4` `Checkerboard` cuts local wire length `9.71 -> 2.72 mm` (`2.1×` `Tok/J` gain even after an explicit `0.18×` global `M8` partial-sum reduction tax), beating `2.5D`, yet still trails `3D 4 µm @ 0.65V` by `4.5×–4.7×`. Meanwhile, 3D hits an **overhang cliff** when $A_{\text{SRAM}} > 1.15\,A_{\text{logic}}$ (`783 -> 310 Tok/J` from `16 MB -> 64 MB`) and is bounded overall by the `65 fJ/bit` SRAM array floor.

---

## 6. 5-Level 3D Validation Methodology & Cadence Execution Plan

Because a 2D 45 nm PDK lacks a Cu-Cu hybrid-bond layer, we validate 3D cleanly without fabricating numbers:
1. **Split TX/RX vs. Bond:** Extract TX driver, FF, StrongARM SA, and `M4–M8` stub parasitics via **Cadence Virtuoso PEX**; place literature-bounded $(R_{\text{HB}}, C_{\text{HB}})$ strictly at the vertical junction.
2. **2D BEOL Pad-Grid PEX Proxy:** Lay out a `3×3` `M8` pad array (`p = 4 µm, 10 µm`) over `M7` ground in Virtuoso and run PEX to measure real 45 nm lateral fringing + pad-to-substrate capacitance.
3. **Sensitivity Band (`0.25×–4.0×`):** Verify dominance invariants (`StrongARM flip`, `p* saturation`, `5.3–5.6×` system `Tok/J`) hold across a `16×` spread in bond parasitics.
4. **Macro-Anchor to Published Silicon:** Cross-check total link energy (`~29–31 fJ/b` w/ `M4` redist) against TSMC SoIC / 3DIO PHYs (`20–50 fJ/b`) and realized SRAM-port density against AMD 3D V-Cache.
5. **Minimal Cadence Execution Checklist:**
   * Run `cadence_decks/*.scs` in **Spectre** (course 45 nm PDK) $\implies$ `ngspice` vs. Spectre `%` calibration table.
   * Lay out **3 cells only** (`io_inv_3d`, `io_inv_ff_3d`, `io_lowswing_sa`) + `3×3 M8` pad proxy in Virtuoso (DRC/LVS/PEX) $\implies$ replace estimated $p^*$ (`1.5, 3.5, 5.0 µm`) in `silicon/tech_45nm.py` and regenerate `fig1`–`fig10`.
