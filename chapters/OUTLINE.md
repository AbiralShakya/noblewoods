# Interconnect-Bounded AI Systems: 3-Chapter Blueprint

> *Circuit-Calibrated 2D, 2.5D, and 3D Hybrid-Bonding Frontiers for Inference & Training — 45 nm BSIM4 SPICE to Dual Time/Energy Rooflines*

Structured after `jax-ml/scaling-book`, with every parameter grounded in `ngspice 47` 45 nm BSIM4 measurements, matching Cadence Spectre `.scs` decks (`cadence_decks/`), explicit prior-art comparisons (`Horowitz`, `Omelet`, `HISIM`, `LaMoSys3.5D`, `GenZ`, `Loop-PP`), and exact LLM operator profiles.

---

## Chapter 1: Silicon — Wires, Bonds, Transceivers, and the $C_T$ Coupling Matrix
- **Core question:** What physical mechanisms govern bit-movement energy and delay from planar 2D repeaters through 2.5D interposers to 3D Cu–Cu hybrid bonds, and why do textbook circuit intuitions invert across regimes?
- **Derivations & SPICE proofs (`fig1`, `fig2`, `fig5`, `fig6`, `fig11`, `fig12`):**
  1. **2D / 2.5D / 3D Closed-Form vs. `ngspice 47` Calibration (`FO4 = 13.01 ps`):** Optimal Bakoglu repeaters ($\ell_{\text{opt}}, k_{\text{opt}}$ on `M4/M6/M8`), 2.5D passive Si-interposer RDL + `35 µm` microbumps, and `3×3` 3D hybrid bonds (`<= 5.7%` 2D delay err, `<= 8.8%` 3D energy err, `0.2%–12.8%` 2.5D err).
  2. **Receiver Topology Zoo & $L_{\text{RX}}^*$ Crossover (`fig6`, `fig11`):**
     * **2D `M6` (`0->1->0` @ `1.0V`):** Bare full-swing CMOS wins below `~159 µm`; **Zhang98 pseudo-diff** wins `~159–910 µm` (skipping StrongARM clock precharge); **Hiraki95 charge-sharing** wins long 2D (`0.1518 pJ` at `5 mm`, `17.5×` below full-swing `2.6622 pJ`, ahead of StrongARM `0.2318 pJ`).
     * **3D `4 µm` Hybrid Bond Inversion:** Full-swing CMOS (`0.0171 pJ` / `26.7 ps`) beats Zhang98 (`0.0205 pJ`), StrongARM SA (`0.0338 pJ` / `147.5 ps`), and Hiraki95 (`0.0382 pJ` / `65.5 ps`).
  3. **Why Static CMOS + Clocked SA Beat 45 nm Domino on Interconnects (`fig11`):** Acknowledge Dual-$V_t$ Domino’s role in `4–5 GHz` 45 nm CPUs, then prove via `ngspice` why Domino fails on dense coupled links: **100% droop (`1.0V` false eval)** on `2D M8 3mm`, **`37.3% -> 42.4%` droop** across `1.0V -> 0.65V` on `3D 4µm`, and **`4.3×–4.6×` higher random-bit energy** from unconditional $\alpha = 0.5$ precharge.
  4. **Layout Pitch Floor $p^* = \sqrt{A_{\text{I/O}}}$ & $V_{\text{DD,link}}$ Scaling (`fig2`):** Below $p^*$, smaller bond pitches add `0×` bandwidth (`7.11×` overprediction if ignoring $A_{\text{I/O}}$). Trading excess 3D lane density for $V_{\text{DD,link}} = 0.65\text{ V}$ drops 64-bit link energy to `0.106 pJ` (`0.53` 8b MACs vs. `196` MACs at 2D `5 mm`).
  5. **Lecture 13 Matrix $E_{\text{Tran}} = (V^{\text{new}})^T C_T (V^{\text{new}} - V^{\text{old}})$ (`fig5`, `fig12`):** Exact `1D` vs. `2D 3×3/8×8` $C_T$ on block-scaled `NVFP4`, `MXFP8`, `INT8`, and `BF16`. Shows why **`V-S-G-S-V-S` breaks same-direction `INT8` shielding savings** (`49.6` vs. `41.0 fF/bit` on 1D `M6`) and doubles area, while **Stan–Burleson Bus-Invert** wins across all formats (`NVFP4`: `55.6 -> 45.9 fF/bit` on 1D `M6`; `1.30 -> 1.10 fF/bit` on 2D `4 µm` HB).

---

## Chapter 2: Architecture — Iso-Constraints, External Spill Tiers, and the Dual Roofline
- **Core question:** When `W` and `E_bit` come from live BSIM4 silicon rather than fixed tables (`GenZ`, `scaling-book`, `Omelet`), what packaging constraints and memory tiers dictate `Tokens/s` vs. `Tokens/J`?
- **Derivations & sweeps (`fig3`, `fig7`, `fig9`, `fig10`, `fig13`):**
  1. **Dual Roofline ($B_{\text{crit}}^{\text{time}}$ vs. $B_{\text{crit}}^{\text{energy}}$) (`fig3`):** Proves a 3D chip hits $B_{\text{crit}}^{\text{time}} = 1$ while still spending `50%–84%` of chip energy moving bits until $B_{\text{crit}}^{\text{energy}} = 64$.
  2. **Non-Strawman 2D Layouts vs. 2.5D vs. 3D (`fig7`, `fig9`, `fig10`):** Under `iso_capacity`, `iso_footprint`, and `iso-100 mm²`, `2D Checkerboard` (`209.8/311.9 Tok/J`, paying its `0.18×` `M8` reduction tax) beats `2.5D` (`188.1/281.1`), while `3D 4µm@0.65V` (`936.8/1468.8 Tok/J`) hits the **3D SRAM Overhang Cliff** (`783 -> 535 -> 310 Tok/J`) once $A_{\text{SRAM}} > 1.15\,A_{\text{logic}}$.
  3. **3D-SRAM $\to$ External Memory Spill (`fig13`):** Compares **3D-Stacked DRAM (`1.1 pJ/bit`, `12 TB/s`)** vs. **2.5D HBM (`4.2 pJ/bit`, `2.4 TB/s`)** vs. **Off-Pkg LPDDR/DRAM (`12.5 pJ/bit`, `0.4 TB/s`)**. When `16 MB` on-die SRAM spills (`B=8`), moving from `2.5D HBM` to `3D-Stacked DRAM` boosts `Inkling 2 Mini` (`18.0 -> 62.9 Tok/J`, `5.0×` throughput) and `Qwen4-35B-A3B` (`49.8 -> 172.1 Tok/J`, `5.0×` throughput).
  4. **Prior-Art Gap Analysis:** Quantitative blindspots vs. `Horowitz 2014`, `Omelet (ISCA 2026)`, `HISIM`, `LaMoSys3.5D`, `LLMCompass`, `CACTI-3DD`, `GenZ`, `Choi et al.`, and `Loop-PP`.

---

## Chapter 3: Frontier Inference, Collectives, and CS 312 Training Co-Design
- **Core question:** How do modern model motifs (**Dense GQA**, **Inkling 2 Mini** looped MoE, **Qwen4-35B-A3B** `3:1` DeltaNet+MoE+Engram) and training optimizers (**AdamW** vs. **Muon**) drive multi-tile clusters and stacked memory?
- **Key findings (`fig4`, `fig8`, `fig13`, `fig14`):**
  1. **Model Divergence (`fig4`, `fig8`):**
     * **Inkling 2 Mini (`3×` Looped MoE, `NVFP4/MXFP8`):** Exposes a steep SRAM working-set retention knee (`working_set_mb` swept parameter) balanced against the 3D SRAM overhang cliff.
     * **Qwen4-35B-A3B (`3:1` Gated DeltaNet + QSA + `8/256` MoE + `20.5B` Engram):** Fixed `32×128×128` DeltaNet state stays in on-die SRAM when `SRAM >= 4 MB`, keeping decode energy flat to `128K` context while shifting demand to **3D-DRAM/HBM spill (`Engram` + cold experts)** and **low-`pJ/bit` collectives**.
  2. **64-Tile Collectives (`TP=4, EP=8, PP=2, B=64`) (`fig13`):**
     * **`Loop-PP` vs. `Naive 1F1B Unrolled` (`Inkling 2 Mini`):** `Loop-PP` cyclic back-edges avoid `3×` weight duplication and drain bubbles, improving 64-tile throughput by **`+20.7%` on-die (`2.56M vs 2.12M tok/s`)** and **`+26.4%` with 3D-DRAM spill (`993k vs 785k tok/s`)**.
     * **Fabric scaling (`Qwen4-35B-A3B` `All-to-All` + `TP` + `PP`):** Collective energy drops `20.5×` from `2D NoC (3.32 mJ)` / `2.5D Interposer (3.15 mJ)` to `3D Hybrid Bond (0.16 mJ)`.
  3. **CS 312 Distributed Training: `AdamW` vs. `Muon` (`fig14`):**
     * Replacing AdamW’s `~16 B/param` coordinate moments with Muon’s `~6 B/param` momentum + 5 Newton–Schulz matrix iterations cuts **external memory stall time by `~45%` (`4.89 -> 2.70 ms` on `2.5D+HBM`, `0.98 -> 0.54 ms` on `3D-DRAM`)** and **collapses `B_crit^energy` from `32 -> 1` on `Qwen4-35B-A3B`**—quantifying the exact **Energy–Delay trade-off** where extra Newton–Schulz MACs relieve memory stalls at the cost of local systolic joules.
