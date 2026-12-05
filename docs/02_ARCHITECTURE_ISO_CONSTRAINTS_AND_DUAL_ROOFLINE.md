# Part II: Tile Architecture, Iso-Constraints, and the Dual Roofline

> *"How to Scale Your Model gives you one critical batch size. Real silicon gives you two—and they don't agree."*

This subdocument derives the architecture bridge (`arch/tile.py`, `workloads/roofline_bridge.py`, `baselines/open_source_grounding.py`) connecting Part I's 45 nm interconnect physics to system-level throughput, energy efficiency, and rigorous iso-comparisons.

---

## 1. Co-Matching the 45 nm Tile (Catching the Overhang Trap)

A subtle modeling mistake—which we explicitly caught during Day 1 development—is pairing an arbitrary tiny MAC array (e.g., `64×64`, `6.36 mm²`) with `16 MB` of 45 nm SRAM (`87.24 mm²` at `0.65 µm²/effective bit`). Even in 3D face-to-face bonding, a `14×` area mismatch forces horizontal `M6/M8` overhang routing inside the SRAM die (`0.381 pJ/bit` redistribution!), erasing much of 3D's advantage.

We therefore anchor our baseline tile (`arch/tile.py`) to an **area-matched `256×256` systolic MAC array** (`65,536` MACs/cycle):
* **Logic Die:** `logic_area_mm2 = 101.74 mm²` (`10.09 mm` side), $f_{\text{core}} = 1.80\text{ GHz}$ (`26 FO4` critical path at `1.0 V`), delivering **$C_{\text{peak}} = 235.9\text{ TOPS}$ (`FP8`)** and **$471.9\text{ TOPS}$ (`FP4`)**.
* **SRAM Capacity (`16 MB` baseline):** `sram_area_mm2 = 87.24 mm²` (`9.34 mm` side), organized into `256` sub-banks (`64 KB` each) with internal `M4` sub-bank H-tree routing (`e_redist = 0.027 pJ/bit`) and `65 fJ/bit` array access (`e_sram_array`, anchored to Horowitz's 45 nm `5 pJ / 64b` word).
* **2D Planar (`M8` global bus, `16 MB`):** Average SRAM-to-MAC routing length $L_{\text{2D}} = 0.5(10.09 + 9.34) = \mathbf{9.71\text{ mm}}$; perimeter routing across 2 edges yields `n_lanes = 8,768` at `f_core = 1.80 GHz` $\implies$ **$W_{\text{2D}} = 1.97\text{ TB/s}$**, link energy **`1.234 pJ/bit`**, total move energy **`1.326 pJ/bit`**.
* **3D F2F Hybrid Bond (`p = 4 µm @ 0.65 V`, `16 MB`):** Overlap area (`25%` active bond fill) yields $N_{\text{3D}} = 1,363,072$ lanes (`1.80 GHz` capped) $\implies$ **$W_{\text{3D}} = 306.7\text{ TB/s}$**, link energy **`0.00165 pJ/bit`**, total move energy **`0.0940 pJ/bit`**.

**Why doesn't 3D give a `750×` system energy reduction when link energy drops `748×`?**  
Because total data-movement energy per bit has three additive terms:
$$E_{\text{move}} = \underbrace{E_{\text{SRAM,array}}}_{0.065\text{ pJ/b}} + \underbrace{E_{\text{redist}}}_{0.027\text{ pJ/b}} + \underbrace{E_{\text{link}}}_{1.234\text{ (2D) vs. }0.0017\text{ (3D)}}$$
In 2D, global `M8` wires account for **93%** of movement energy (`1.234 / 1.326`). Once 3D eliminates the global wire, **$E_{\text{SRAM,array}} + E_{\text{redist}} = 0.092\text{ pJ/b}$ becomes 98% of the remaining cost**—bounding total move-energy improvement to **`14.1×` (`1.326 -> 0.094 pJ/b`)**, and total system Tokens/J improvement (once MAC compute is included) to **`5.28×–5.61×`**.

---

## 2. Rigorous Iso-Constraint Comparison (`fig7`)

Comparing 2D vs. 3D requires specifying *what is held constant*. `noblewoods` evaluates all three physically honest regimes (`results/day2_research.json`, `experiment_b`):

### A. Iso-Capacity ($M \in [2, 64]\text{ MB}$, same logic die `101.7 mm²`)
| Tile SRAM $M$ | 2D Wire $L$ (mm) | 2D Move $E$ (pJ/b) | 3D Move $E$ (pJ/b) | 3D Redist $E$ (pJ/b) | Inkling $B=8$ 2D (Tok/J) | Inkling $B=8$ 3D (Tok/J) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 MB** | 6.69 | 0.901 | 0.0897 | 0.0230 | 110.6 | **808.2** |
| **8 MB** | 8.35 | 1.120 | 0.0919 | 0.0253 | 89.6 | **794.9** |
| **16 MB** | 9.71 | 1.326 | 0.0940 | 0.0273 | 76.0 | **783.2** |
| **32 MB** | 11.65 | 1.575 | **0.1581** | **0.0914** | 64.2 | **535.1** |
| **64 MB** | 14.38 | 1.960 | **0.3054** | **0.2388** | 51.8 | **309.7** |

**The 3D Overhang Cliff (`fig7`):** From $2\text{ MB} \to 16\text{ MB}$, $A_{\text{SRAM}} \le A_{\text{logic}}$, so 3D move energy stays virtually flat (`0.090–0.094 pJ/b`, `~783–808 Tok/J`). Above `16 MB` (`32 MB = 174.5 mm²`, `64 MB = 349 mm²`), the SRAM die **overhangs** the `101.7 mm²` logic die, forcing `M8` horizontal redistribution back into 3D (`0.027 -> 0.239 pJ/b`) and cutting efficiency by **`2.5×`**! **Architectural rule:** size each 3D SRAM tier so $A_{\text{SRAM}} \le 1.15\,A_{\text{logic}}$ and scale capacity laterally across tiles or vertically across multiple dies rather than building an overhanging 3D SRAM slab.

### B. Iso-Footprint (Fixed Package Silicon Budget = `115 mm²`)
Holding total package area constant at `115 mm²` (`iso_footprint`):
* **3D Hybrid Stack:** Uses `101.7 mm²` for the full `256×256` MAC array and stacks all **`16.0 MB`** of SRAM directly above (`101.7 mm²` footprint).
* **2D Planar Chip:** Must subtract `101.7 mm²` of logic from `115 mm²`, leaving room for only **`2.43 MB`** of on-die SRAM (`6.6×` less capacity!). On `Inkling-2-Mini` (`B=8, S=4096`), 3D achieves **`783.2` vs. `103.2` Tokens/J (`7.59×` gain)** at iso-footprint.

### C. Iso-Bandwidth (Trading 3D Lane Density for $V_{\text{DD,link}}^2$)
To hit even **`1.97 TB/s`**, 2D `M8` requires `Vdd_link = 1.0 V` (`1.234 pJ/bit` link energy). At `Vdd_link = 0.50 V` with coarse `10 µm` hybrid bonds, 3D delivers **`49.06 TB/s`** (`24.9×` higher bandwidth!) at just **`0.00107 pJ/bit`** link energy (**`1,153×` lower link energy**!).

---

## 3. The Dual Roofline: Why "Compute-Bound" Is a Lie for Energy

In *How to Scale Your Model*, arithmetic intensity thresholds reduce to a single ridge point $B_{\text{crit}}^{\text{time}} = C_{\text{peak}} / W$. Substituting SPICE-derived hardware parameters exposes **two distinct ridge points** for a linear layer $Y = XW$:

$$I_{\text{crit}}^{\text{time}}(M, p, V_{\text{DD}}) = \frac{C_{\text{peak}}(V_{\text{DD,core}})}{W_{\text{link}}(M, p, V_{\text{DD,link}})}, \qquad I_{\text{crit}}^{\text{energy}}(M, p, V_{\text{DD}}) = \frac{8 \cdot \big(E_{\text{SRAM}} + E_{\text{redist}} + E_{\text{link}}(M, p, V_{\text{DD,link}})\big)}{E_{\text{MAC}} / 2}$$

Notice why these two ridge points decouple completely:
1. **Adding parallel 2D metal layers** (`n_2d_bus_layers = 1 -> 4`) multiplies $W_{\text{link}}$, cutting $B_{\text{crit}}^{\text{time}}$ by $4\times$. **It leaves $E_{\text{link}}$ unchanged** (because $L_{\text{2D}} \propto \sqrt{M}$ did not shrink!), so $B_{\text{crit}}^{\text{energy}}$ stays pinned above $B_{\text{crit}}^{\text{time}}$ (`test_dual_ridge_points_exist`).
2. **Comparison vs. Fixed-Bandwidth Rooflines (`GenZ` style):** On `Inkling-2-Mini` (`B=64, S=4096`), a fixed-bandwidth black-box roofline (`fixed_bandwidth_roofline_predict`) predicts **`27,964 tok/s`** and accounts for **`0.0 mJ`** of wire energy (`day2_research.json`). Our per-operator circuit-coupled simulator captures both the precision-aware `FP4` compute peak (**`48,204 tok/s`**) *and* reveals that **`47.1%` (`23.36 mJ/step`)** of total system energy is still burned moving bits—even at batch 64 on a `306.7 TB/s` 3D chip!

---

## 4. 2.5D Interposer, 2D Layout Mitigation & Iso-100 mm² Co-Design (`fig9`, `fig10`)

To test whether clever 2D floorplanning or 2.5D chiplet packaging eliminates the 3D gap, `scripts/run_day3_codesign.py` evaluates **2.5D passive silicon interposers** (`ngspice` calibrated: `0.2%–3.5%` delay err, `5.7%–12.8%` energy err across `1–8 mm`) alongside three 2D floorplans (`single_slab`, `perimeter_ring`, `clustered_checkerboard` with explicit partial-sum reduction tax):

* **Layout & Packaging Hierarchy (`Iso-16 MB`, `B=8`, `fig9`):**
  * `2D Slab` (`9.71 mm` wire, `1.97 TB/s`): `99.4` (Inkling) / `146.4` (Qwen4) `Tok/J`
  * `2D Ring` (`6.80 mm`, `3.47 TB/s`): `134.4` / `198.5 Tok/J`
  * `2.5D Interposer` (`10.21 mm`, `0.37 TB/s`): `188.1` / `281.1 Tok/J` — thick `35 Ω/mm` RDL saves wire energy over 2D `Slab`, **but microbump shoreline (`35 µm` pitch) crushes bandwidth (`0.37 TB/s`)**.
  * `2D Checkerboard (4×4 islands)` (`2.72 mm` local, `5.95 TB/s`): `209.8` / `311.9 Tok/J` — beats `2.5D` in both efficiency and throughput (`5,696` vs. `370 tok/s`).
  * `3D 4 µm @ 0.65V` (`306.7 TB/s`): **`936.8` / `1,468.8 Tok/J`** — still `4.5×–4.7×` higher efficiency and `8.5×–9.3×` faster than the best clustered 2D layout!
* **Iso-100 mm² Co-Design Maps (`fig10`):** Sweeping logic fraction $\phi \in [0.15, 0.85]$ at fixed `100 mm²` silicon area proves that **different models select different chip shapes**: `Dense-3B` and `Qwen4-35B-A3B` form U-shaped 2D/2.5D curves (minimizing Manhattan wire distance away from `50/50`), whereas **Inkling 2 Mini** climbs monotonically with SRAM share until saturating at the parameterized per-tile looped working-set threshold (`working_set_mb = 12.0`, `65%` SRAM on 3D at `940.3 Tok/J`).

---

## 5. Worked Q&As (*How to Scale Your Model* Style)

> **Q2.1:** *Your `16 MB` 3D tile (`p=4 µm, Vdd_link=0.65 V`) hits $B_{\text{crit}}^{\text{time}} = 1$ for `Dense-3B`, `Inkling-2-Mini`, and `Qwen4-35B-A3B`. Does that mean data movement is no longer the energy bottleneck during decode?*  
> **Answer:** **No.** For `Inkling-2-Mini` and `Qwen4-35B-A3B`, `3d_B_crit_energy = 64` (`day1_summary.json`). At $B=1, S=4096$, data movement consumes **`~79%–84%` of total energy** even on 3D (`fig3` left). You are **compute-bound in time yet SRAM/wire-bound in energy** across the entire practical decode batch regime ($B = 1\text{–}32$).

> **Q2.2:** *If a chiplet team wants `32 MB` of stacked SRAM on a `101.7 mm²` 45 nm MAC die, why does `32 MB` drop Inkling's 3D efficiency by `31.7%` (`783 -> 535 Tok/J`) relative to `16 MB`?*  
> **Answer:** At `16 MB`, `A_SRAM = 87.2 mm² <= 101.7 mm²`, so every SRAM sub-bank sits directly over logic and vertical bonds keep redistribution at `0.027 pJ/bit`. At `32 MB`, `A_SRAM = 174.5 mm²`, creating a **`72.8 mm²` overhanging ring** that forces long horizontal `M8` wires (`0.091 pJ/bit` redistribution, `3.3×` higher)—raising total move energy from `0.094` to `0.158 pJ/bit`.
