# Part I: Wires, Hybrid Bonds, Transceivers, and 2D Spatial Crosstalk

> *"Before you scale a model across 10,000 chips, ask what it costs to move one bit 5 millimeters across one chip."*

This subdocument derives the silicon foundation of `noblewoods` (`silicon/tech_45nm.py`, `silicon/analytical.py`, `silicon/spice_gen.py`, `workloads/weight_stats.py`) from ECE 462 first principles and verifies every equation against live `ngspice 47` 45 nm BSIM4 simulations.

---

## 1. The 45 nm Transistor & Metal Baseline

To keep every circuit grounded in real waveforms rather than spreadsheet guesses, we calibrated a 45 nm BSIM4 (Level 54) compact model (`BSIM4_45NM_MODELS` in `silicon/spice_gen.py`) using a 5-stage FO4 inverter chain (`gen_fo4_calibration_cir`):
* **Measured FO4 at $V_{\text{DD}} = 1.0\text{ V}$:** $t_{pHL} = 13.25\text{ ps}$, $t_{pLH} = 12.78\text{ ps} \implies \mathbf{FO4 = 13.01\text{ ps}}$.
* **Measured $4\times$ Inverter Cycle Energy:** $E_{4\times,\text{cycle}} = 0.01783\text{ pJ}$ driving a $16\times$ load ($\gamma \approx 1.0 \implies C_{\text{in,1x}} = 0.89\text{ fF}$, $R_{\text{inv,1x}} = 4.23\text{ k}\Omega$).
* **Voltage Scaling ($\alpha$-power law):** At short-channel 45 nm ($\alpha \approx 1.35$, $V_{\text{th}} \approx 0.32\text{ V}$),
  $$R_{\text{eff}}(V_{\text{DD}}) = R_{\text{nom}} \frac{V_{\text{DD}}}{V_{\text{DD,nom}}} \left(\frac{V_{\text{DD,nom}} - V_{\text{th}}}{V_{\text{DD}} - V_{\text{th}}}\right)^{\alpha}$$
  while dynamic switching scales as $V_{\text{DD}}^2$. Dropping $V_{\text{DD}}$ from $1.0\text{ V} \to 0.60\text{ V}$ cuts switching energy by $2.78\times$ (plus slight short-circuit reduction), at a $1.4\times\text{–}1.8\times$ delay penalty (`26.7 ps -> 47.4 ps` in SPICE on a $4\,\mu\text{m}$ bond).

| Metal Layer (45 nm) | Pitch ($\mu\text{m}$) | Width ($\mu\text{m}$) | $r_w$ ($\Omega/\mu\text{m}$) | $c_{\text{gnd}}$ ($\text{fF}/\mu\text{m}$) | $c_{\text{coup,each}}$ ($\text{fF}/\mu\text{m}$) | $c_{\text{tot,quiet}}$ ($\text{fF}/\mu\text{m}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M4** (Local/Sub-bank) | 0.14 | 0.07 | 2.20 | 0.080 | 0.055 | 0.190 |
| **M6** (Intermediate Global) | 0.28 | 0.14 | 0.65 | 0.082 | 0.058 | 0.198 |
| **M8** (Top Global) | 0.80 | 0.40 | 0.09 | 0.090 | 0.060 | 0.210 |

---

## 2. 2D On-Chip Wires: Optimal Repeaters & Why Miller + Short-Circuit Matter

An unrepeated wire of length $L$ has RC delay growing quadratically as $\frac{1}{2} r_w c_w L^2$. Inserting $N_{\text{rep}}$ identical inverters of size $k$ every $\ell = L / N_{\text{rep}}$ gives per-segment Elmore 50% delay:
$$t_{\text{seg}} = 0.69 \left[ \frac{R_{\text{eff}}}{k}\big((1+\gamma)k C_{\text{in}} + c_w \ell\big) + r_w \ell \left(\frac{1}{2} c_w \ell + k C_{\text{in}}\right) \right]$$

Minimizing total delay $N_{\text{rep}} t_{\text{seg}}$ yields Bakoglu's textbook ECE 462 repeater optimum:
$$\ell_{\text{opt}} = \sqrt{\frac{2 R_{\text{eff}} C_{\text{in}} (1+\gamma)}{r_w c_w}}, \qquad k_{\text{opt}} = \sqrt{\frac{R_{\text{eff}} c_w}{r_w C_{\text{in}}}}$$

On `M6` at $1.0\text{ V}$, $\ell_{\text{opt}} \approx 340\,\mu\text{m}$ and $k_{\text{opt}} \approx 38\times$. Notice the **hidden VLSI lesson**: the repeaters themselves add $N_{\text{rep}} k_{\text{opt}} (1+\gamma) C_{\text{in}}$, which is **nearly $45\%$ of total bus capacitance**!

### Analytical vs. Live `ngspice` Verification (`results/day1_summary.json` & `fig1`)

| 2D `M6` Length $L$ ($\mu\text{m}$) | SPICE Delay (ps) | Elmore Analytical (ps) | Delay Err | SPICE Random-Bit $E$ (pJ/b) | Analytical $E$ (pJ/b) | Energy Err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 500 | 30.28 | 31.48 | 4.0% | 0.0812 | 0.0632 | 22.1% |
| 1000 | 62.95 | 60.76 | 3.5% | 0.1481 | 0.1268 | 14.4% |
| 2000 | 127.46 | 121.53 | 4.7% | 0.2773 | 0.2347 | 15.3% |
| 4000 | 257.11 | 243.05 | 5.5% | 0.5356 | 0.4504 | 15.9% |
| 6000 | 386.75 | 364.58 | 5.7% | 0.8095 | 0.6662 | 17.7% |

**Why does SPICE consume ~15% more energy than textbook $C V_{\text{DD}}^2$?** Two real transistor effects that `analytical` undercounts without empirical calibration:
1. **BSIM4 Overlap Miller $C_{\text{gd}}$:** Gate-to-drain overlap capacitance sees $2\Delta V_{\text{DD}}$ during inverter switching.
2. **Short-Circuit Crowbar + Subthreshold Leakage:** On RC-slewed repeater inputs, both NMOS and PMOS conduct briefly around $V_{\text{DD}}/2$, adding ~12–18% energy beyond ideal $C V^2$.

And when the two adjacent `M6` neighbors switch **opposite** to the victim at $L = 2\text{ mm}$ in `ngspice`:
* `same` switching: `86.9 ps`, `0.807 pJ/cycle`
* `quiet` neighbors: `127.5 ps`, `1.109 pJ/cycle`
* `opposite` switching: `166.5 ps`, `1.413 pJ/cycle` (**`1.92×` delay swing and `1.75×` energy swing!**)

---

## 3. 3D Hybrid Bonds & The Signaling Regime Inversion

In 3D F2F hybrid bonding (`p = 1.5–15 µm`), vertical distance is fixed ($\sim 5\text{–}10\,\mu\text{m}$), and literature-bounded Cu-Cu parasitics (`hybrid_bond_parasitics`) give $R_{\text{HB}} \approx 1\,\Omega$ and $C_{\text{tot}} \approx 3\text{–}5\text{ fF}$ (vs. $\sim 55\text{ fF}$ for a $40\,\mu\text{m}$ microbump). A 1–2 stage logical-effort driver suffices, giving:
* **$p = 4\,\mu\text{m}$ (`ngspice` $3\times 3$ grid):** `26.73 ps` delay, **`0.00429 pJ/random bit`** (`0.0171 pJ` per `0->1->0` switch).
* **$p = 40\,\mu\text{m}$ microbump:** `49.63 ps` delay, **`0.0301 pJ/random bit`** (`7.0×` higher energy due to pad/bump/ESD capacitance).

### Proving the Signaling Inversion in Transistor SPICE (`fig6`)
In ECE 462 Lecture 12, reduced-swing buses cut wire energy from $C_w V_{\text{DD}}^2$ to $C_w V_{\text{DD}} V_{\text{swing}}$. To test where this actually wins or loses, we built a transistor-level **0–250 mV NMOS pull-up driver + clocked PMOS-input StrongARM sense-amplifier latch** (`gen_low_swing_sa_link_cir`) in `ngspice`:
* **On a `5.0 mm` 2D `M6` wire:** Full-swing repeated CMOS burns **`2.662 pJ/cycle`**. The `250 mV` StrongARM link drops measured SPICE cycle energy **`11.5×` to `0.232 pJ/cycle`** (albeit slower unrepeated latency: `1801.6 ps` vs. `322.2 ps`).
* **On a `4.0 µm` 3D hybrid bond:** The StrongARM latch + `4×` clock buffer has an irreducible **`~32 fJ/cycle` fixed strobe/precharge floor** that burns every clock cycle regardless of data activity. Measured SPICE cycle energy is **`0.0338 pJ/cycle`**, which is **`2.0×` worse in cycle energy** (`~8×` worse for random $\alpha_{01}=0.25$ data!) and **`5.5×` slower (`147.5 ps` vs. `26.7 ps`)** than a plain full-swing inverter!

### StrongARM Offset Margin ($V_{\text{os}}$) Wall
Sweeping worst-case opposing input offset $V_{\text{os}} \in [0, 125]\text{ mV}$ at $V_{\text{swing}} = 250\text{ mV}$ (`fig6` right) shows exponential regeneration slowdown as differential overdrive ($0.5 V_{\text{swing}} - V_{\text{os}}$) vanishes: delay climbs from `146.9 ps` ($0\text{ mV}$) to `160.3 ps` ($125\text{ mV}$) while crowbar latch energy climbs `10.5%` (`33.7 -> 37.3 fJ`) right before metastability failure.

---

## 4. Layout Pitch Wall ($p^*$) and the "Wide-and-Slow" $V_{\text{DD}}$ Pareto Law

Shrinking physical bond pitch $p$ down to $1\,\mu\text{m}$ does **not** yield $(10/1)^2 = 100\times$ more independent links if the circuit under each bond doesn't fit in $p \times p$:
$$p_{\text{eff}} = \max\!\big(p, \; p^*\big), \qquad p^* = \sqrt{A_{\text{I/O}}}$$
* **Clocked Sense-Amp ($A_{\text{I/O}} \approx 25\,\mu\text{m}^2$):** Hits $p^* = \mathbf{5.0\,\mu\text{m}}$, capping logic bandwidth density around `1.9 TB/s/mm²` (`fig2` left).
* **Full-Swing Inverter ($A_{\text{I/O}} \approx 2.25\,\mu\text{m}^2$):** Scales cleanly all the way down to $p^* = \mathbf{1.5\,\mu\text{m}}$, hitting **`~21 TB/s/mm²`** (over **`1,000×`** the `0.019 TB/s/mm²` baseline of 2D `M8`!).
* **4:1 Time-Muxed SerDes ($A_{\text{I/O}} \approx 64\,\mu\text{m}^2$ shared over 4 bits):** Effective area per logical lane drops to $16\,\mu\text{m}^2$ ($p^*_{\text{eff}} = 4.0\,\mu\text{m}$) at `4×` wire rate—allowing coarse $10\,\mu\text{m}$ bonds to match fine $4\,\mu\text{m}$ parallel bonds in bandwidth, at a `+28 fJ/bit` mux/clock penalty.

**The "Wide-and-Slow" Scaling Law (`fig2` right):** Because 3D gives $100\times\text{–}1000\times$ more lanes per $\text{mm}^2$, you can **trade unused bandwidth density for $V_{\text{DD,link}}$ reduction**. At $V_{\text{DD,link}} = 0.55\text{ V}$ (`p = 4 µm`), link energy drops to **`~1.3 fJ/bit`** while still delivering **`> 3 TB/s/mm²`** (`> 150×` 2D!).

---

## 5. 1D Metal Bus vs. 2D Spatial Crosstalk Matrix on Quantized Weights

In a 1D metal bus, victim wire $j$ sees 2 neighbors ($j \pm 1$). In a 2D hybrid-bond grid, each pad sees **4 axial + 4 diagonal neighbors**. Measuring real quantized Gaussian weights (`workloads/weight_stats.py`, `fig5` right) shows:
* **`NVFP4` (4-bit E2M1):** $\alpha_{01} = 0.238$, `Miller_1D = 1.247` (opposing bit-lane correlation raises 1D coupling!), `Miller_2D = 0.997`. Adding 1 bus-invert bit drops `2D 3×3` relative dynamic energy from `0.95×` to **`0.68×`**.
* **`BF16`:** Heavy upper-exponent correlation already cuts raw switching to $\alpha_{01} = 0.169$ (`~0.68×` baseline).

---

## 6. Worked Q&As (*How to Scale Your Model* Style)

> **Q1.1:** *You shrink hybrid-bond pitch from $10\,\mu\text{m}$ to $1\,\mu\text{m}$, expecting $100\times$ higher bandwidth density, but you use a clocked StrongARM sense-amp cell of area $25\,\mu\text{m}^2$. How much bandwidth density did you actually gain?*  
> **Answer:** At $p = 10\,\mu\text{m}$, tile area per lane is $100\,\mu\text{m}^2$. Below $p^* = \sqrt{25} = 5.0\,\mu\text{m}$, you cannot place more than 1 transceiver per $25\,\mu\text{m}^2$, so shrinking pitch from $5\,\mu\text{m} \to 1\,\mu\text{m}$ yields **zero additional independent lanes** (`100 / 25 = 4×` total gain, not `100×`). You either switch to a $1.5\,\mu\text{m}$ bare inverter transceiver or share one $64\,\mu\text{m}^2$ `4:1` SerDes transceiver across 4 logical streams.

> **Q1.2:** *Using the SPICE-calibrated 2026 Horowitz extension table (`day2_research.json`), how many 45 nm 8-bit MACs (`0.20 pJ`) equal the energy of moving one 64-bit word across `5.0 mm` of 2D `M6` vs. a `4 µm` 3D hybrid bond at `0.65 V`?*  
> **Answer:**
> * **2D `M6` `5.0 mm` (full-swing, random data):** $0.613\text{ pJ/bit} \times 64 = \mathbf{39.25\text{ pJ}} \equiv \mathbf{196.3\text{ 8-bit MACs}}$.
> * **3D `4 µm` hybrid bond (`0.65 V`):** $0.00165\text{ pJ/bit} \times 64 = \mathbf{0.106\text{ pJ}} \equiv \mathbf{0.53\text{ 8-bit MACs}}$ (`371×` lower link energy!).
> * *(Critical caveat covered in Part II: the `65 fJ/bit` internal SRAM array read still costs `4.16 pJ / 64b`, so total word-move energy doesn't drop 371×—it hits the SRAM floor!)*
