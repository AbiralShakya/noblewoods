# Interconnect-Bounded LLM Inference: Foundational Research Specification

**Project (`noblewoods`)** — *Circuit-Calibrated 2D, 2.5D, and 3D Hybrid-Bonding Frontiers for Sparse and Recurrent LLM Architectures*  
**Course Anchor:** Princeton ECE 462 (VLSI Design) — Energy, Delay/Performance, and Bandwidth  
**Hardware Node:** 45 nm CMOS (`ngspice` BSIM4 Level-54 open model + Cadence Spectre/Virtuoso PEX calibration hooks)  
**Target Workloads:** `Dense-3B-GQA`, Thinking Machines Lab **Inkling 2 Mini** (Looped MoE, `NVFP4`/`MXFP8`), and Alibaba **Qwen4-35B-A3B** (`3:1` Gated DeltaNet + Qwen Sparse Attention + 256-Expert MoE + Engram N-gram)

---

## 1. Thesis, Motivation, and Literature Gap

### Motivation
Mark Horowitz (*ISSCC 2014*, *"Computing's Energy Problem"*) established that on-chip and off-chip data movement dominates arithmetic energy, and subsequent *Energy Roofline* formulations (Choi et al.) formalized energy bounds alongside the classic time Roofline (Williams et al., 2009). However, modern LLM systems and packaging have moved past the 2014 baseline along two orthogonal axes:
1. **Packaging & Interconnects:** Industry is actively choosing among clustered 2D on-chip SRAM buses, 2.5D passive silicon interposers (`CoWoS`/`UCIe`), and 3D face-to-face (F2F) Cu-Cu hybrid bonding (`TSMC SoIC`, `IMEC` — `0.1–1.0 fF` at `1–5 µm` pitch up to `1.0–7.2 fF` at `~10 µm` DBI, targeting `20–50 fJ/bit` 3DIO PHYs vs. `0.5–1.0+ pJ/bit` for `30–100+ fF` microbumps).
2. **Model Architectures:** Inference-oriented models increasingly rely on **looped weight reuse** (`Inkling 2 Mini`), **fixed-size recurrent state** (`Qwen4-35B-A3B` Gated DeltaNet), **fine-grained MoE** (`8/128` and `8/256` routing), and **4-bit floating-point (`NVFP4`)** representations.

**The Scientific Gap:** Existing LLM roofline simulators (*How to Scale Your Model*, `GenZ`, `LLM-Viewer`) treat bandwidth $W$ as a fixed scalar constant and omit interconnect physics. Conversely, VLSI interconnect estimators (`IntSim`, `CACTI-3DD`, `Omelet`) characterize static wire/link metrics without modeling how looped reuse, recurrent states, MoE batch occupancy, and quantized bit-plane coupling drive traffic.

### Central Thesis
By deriving $W_{\text{link}}(M, p, V_{\text{DD}})$ and $E_{\text{bit}}(M, p, V_{\text{DD}}, \alpha)$ directly from 45 nm BSIM4 SPICE and layout geometry, we can quantify the exact physical ceilings—transceiver overhead, layout pitch $p^* = \sqrt{A_{\text{I/O}}}$, SRAM array floor (`65 fJ/bit`), and 3D SRAM overhang ($A_{\text{SRAM}} > A_{\text{logic}}$)—that govern throughput (`Tokens/s`) and energy efficiency (`Tokens/J`) across **2D**, **2.5D**, and **3D** architectures for sparse and recurrent LLMs.

### Four Falsifiable Hypotheses (and Explicit Failure Conditions)

| Hypothesis | Claim | Mechanism / Physics | How It Can Fail (Critical Self-Test) |
| :--- | :--- | :--- | :--- |
| **H1 (Signaling Flip)** | Low-swing + clocked sense-amp wins on long 2D global wires, but **loses** to a plain full-swing inverter on 3D hybrid bonds. | Long 2D wires have $C_w \sim 0.2\text{ pF/mm}$, so $C_w V_{\text{DD}} V_{\text{swing}}$ beats $C_w V_{\text{DD}}^2$. A 3D bond is only $\sim 2\text{–}6\text{ fF}$, so StrongARM strobe/latch overhead ($\sim 32\text{ fJ}$ every cycle) dominates. | If $V_{\text{swing}}$ is raised or receiver energy drops below $\sim 3\text{ fJ/cycle}$ via unclocked static receivers, low-swing could survive at larger microbump pitches ($40\,\mu\text{m}$). |
| **H2 (Wide-and-Slow $V_{\text{DD}}$ Law & $p^*$ Wall)** | 3D hybrid bonding gains energy efficiency not merely from lower $C_{\text{bond}}$, but because area-scaling ($N \propto A / p_{\text{eff}}^2$) unlocks quadratic $V_{\text{DD,link}}^2$ scaling at iso-bandwidth—until capped by layout area $p^* = \sqrt{A_{\text{I/O}}}$. | 2D perimeter scaling ($\propto \sqrt{M}$) forces high-frequency, high-$V_{\text{DD}}$ repeaters. 3D trades massive parallel bond count for low $V_{\text{DD,link}} \approx 0.55\text{–}0.65\text{ V}$. | Below $p^*$, smaller bonds add zero lanes; and if SRAM sub-bank ports saturate first or SRAM die overhangs logic ($A_{\text{SRAM}} > A_{\text{logic}}$), horizontal redistribution wipes out gains. |
| **H3 (Dual-Roofline Divergence)** | $B_{\text{crit}}^{\text{energy}} > B_{\text{crit}}^{\text{time}}$: a chip can be **compute-bound in latency** while remaining **wire/SRAM-bound in energy**. | Adding parallel 2D metal layers raises $W$ (lowering $B_{\text{crit}}^{\text{time}}$) without shortening wire length $L \propto \sqrt{M}$ (leaving $E_{\text{bit}}$ and $B_{\text{crit}}^{\text{energy}}$ unchanged). | Under very small $M$ with 3D bonding *and* high compute energy ($E_{\text{MAC}} \gg E_{\text{move}}$), the two ridge points collapse close together ($B_{\text{crit}}^{\text{energy}} \approx 8$ for Dense-3B). |
| **H4 (Architecture-Silicon Coupling)** | **Inkling 2 Mini** (looped `3×` MoE) exhibits a sharp local-SRAM reuse cliff, while **Qwen4-35B-A3B** (`3:1` DeltaNet + QSA + 256-expert MoE) keeps decode energy flat to `128K` context at the cost of extreme low-batch MoE sparsity. | Looping reuses identical weights *only* if cached on-tile; DeltaNet replaces growing KV-cache reads with a fixed `1 MB/layer/seq` state; `8/256` MoE slows batch weight amortization. | At ultra-short context ($S \le 512$) and high $B$, DeltaNet's `30 MB/seq` state can actually cost *more* traffic than a small GQA KV cache; and 3D link savings are bounded at $\sim 5\text{–}6\times$ system Tokens/J by the `65 fJ/bit` SRAM array floor. |

---

## 2. Grounding in Course Material & Open-Source Simulators

### ECE 462 Syllabus Mapping
Every circuit mechanism in this work maps directly to core ECE 462 VLSI fundamentals, avoiding ungrounded outside-course submodels (no 3D-ICE thermals, no yield Monte Carlo, no 7nm guesses, no DRAM refresh):
* **Logical Effort & Gate Sizing (Lectures 4–6):** Multi-stage buffer sizing for 3D hybrid bonds (`1–2` stages) vs. microbumps (`3` stages) and repeater sizing $k_{\text{opt}}$.
* **Interconnect RC, Elmore Delay & Repeaters (Lectures 10–12):** Closed-form $\ell_{\text{opt}}$ and $k_{\text{opt}}$ on `M4/M6/M8` metal stacks verified against distributed $4\text{-}\pi$-section `ngspice` BSIM4 simulations.
* **Energy-Delay ($E\text{-}D$), $V_{\text{DD}}$ Scaling & Leakage (Lectures 8–9):** $\alpha$-power velocity-saturated delay scaling vs. quadratic $C V_{\text{DD}}^2$ dynamic energy and subthreshold leakage.
* **Low-Swing Signaling, Sense Amps & Pads (Lecture 12):** Transistor-level PMOS-input StrongARM clocked sense amplifier with worst-case offset voltage $V_{\text{os}}$ margin sweeps.
* **Bus Coupling Energy Matrix & Coding (Lectures 7, 13):** 1D neighbor Miller matrix vs. $3\times 3$ 2D hybrid-bond spatial coupling matrix (4 axial + 4 diagonal neighbors) driven by quantized `NVFP4`, `MXFP8`, `INT8`, and `BF16` weights + bus-invert encoding.
* **Physical Layout & PEX (Virtuoso Flow):** Two-tier validation—open `ngspice` BSIM4 (`cadence_decks/*.scs` exported cleanly) paired with Princeton 45nm Spectre + Virtuoso layout area extraction for $p^*$.

### Open-Source Ecosystem Grounding (`baselines/open_source_grounding.py`)
| Lineage | Existing Tools | What `noblewoods` Reuses / Anchors To | What `noblewoods` Adds |
| :--- | :--- | :--- | :--- |
| **VLSI Energy Tables** | **Horowitz (ISSCC 2014)** 45nm table (`0.20 pJ` 8b mult, `5.0 pJ` 32KB SRAM 64b) | Anchors 45nm compute & SRAM array baseline (`e_mac_fp8 = 0.16 pJ`, `e_sram = 0.065 pJ/b`). | Extends the 2014 table with SPICE-measured `2D M6` repeated wires (`0.5–5 mm`) and `3D` microbumps/hybrid bonds (`1.5–40 µm`, `0.65–1.0 V`). |
| **Interconnect & 3D Memory** | **IntSim**, **CACTI-3DD**, **Omelet** | Repeater optimization concepts, 3D SRAM sub-bank organization, and literature hybrid-bond $R/C$ bands. | Live transistor-level StrongARM & $3\times 3$ bond SPICE decks + layout-area pitch wall $p^*$ + $V_{\text{DD,link}}$ Pareto solver. |
| **LLM Roofline Tools** | **How to Scale Your Model**, **GenZ**, **LLM-Viewer** | Per-operator roofline ($T = \max(\text{FLOPs}/C, \text{Bytes}/W)$) and batch critical size $B_{\text{crit}}$. | Replaces fixed black-box `W` with circuit-derived $W(M, p, V_{\text{DD}})$, adds **energy roofline** $B_{\text{crit}}^{\text{energy}}$, and maps late-2026 architectures (`Inkling 2 Mini`, `Qwen4-35B-A3B`). |

---

## 3. Why Frontier AI & Hardware Teams Should Care

1. **Wafer-Scale & On-Chip-SRAM Startups (Cerebras, Groq):** Proves quantitatively how 2D perimeter scaling forces high $V_{\text{DD}}$ repeaters as SRAM $M$ grows, and shows the exact $A_{\text{SRAM}} \le A_{\text{logic}}$ overhang limit where even 3D hybrid bonding starts bleeding energy into horizontal redistribution.
2. **Custom Inference Silicon (MatX, Etched):** Demonstrates why chasing $B_{\text{crit}}^{\text{time}} = 1$ leaves the chip **energy-bound by wires and SRAM up to $B=64$**, and shows how trading 3D lane surplus for $V_{\text{DD,link}} = 0.55\text{–}0.65\text{ V}$ yields a **`5.28×–5.61×` Tokens/J** jump.
3. **Frontier Model Architecture Teams (OpenAI, Anthropic, Thinking Machines):** Exposes how architectural choices—**looped layers (`3×`)**, **Gated DeltaNet vs. GQA**, **`8/256` MoE sparsity**, **`NVFP4` quantization**, and **N-gram gather tables**—shift physical silicon bottlenecks between wire capacitance, SRAM array reads, and MAC compute.

---

## 4. Executive Summary of Verified Day 1–2 Results

All numbers below come directly from automated runs of `scripts/run_day1.py` (`results/day1_summary.json`) and `scripts/run_day2_research.py` (`results/day2_research.json`), verified by `7/7` passing tests in `tests/test_silicon_and_models.py`:

* **45 nm `ngspice` Calibration:** `FO4 = 13.01 ps` (`tp_hl = 13.25 ps`, `tp_lh = 12.78 ps`). Closed-form Elmore + Bakoglu equations match live distributed SPICE within **`5.7%` max delay error** (`0.5–6 mm` 2D `M6`) and **`8.8%` max energy error** (`1.5–40 µm` 3D bond).
* **SPICE StrongARM Crossover (`fig6`):** On a `5 mm` 2D `M6` bus, `250 mV` low-swing + StrongARM SA cuts measured cycle energy **`11.5×`** (`0.231 pJ` vs. `2.662 pJ`). On a `4 µm` 3D hybrid bond, full-swing inverter beats StrongARM **`2.0×` in cycle energy (`0.0171` vs. `0.0338 pJ`)** and **`5.5×` in delay (`26.7` vs. `147.5 ps`)**—and `~8×` in random-bit energy once unclocked switching activity (`alpha_01 = 0.25`) is included.
* **Horowitz 2026 Extension:** A single 64-bit transfer across `5 mm` of 2D `M6` costs **`39.25 pJ`** ($\approx 196$ 8-bit MACs). Across a `4 µm` 3D hybrid bond at `0.65 V`, it drops to **`0.106 pJ`** ($\approx 0.53$ 8-bit MACs)—leaving **SRAM array (`65 fJ/bit`) + intra-bank redistribution (`27 fJ/bit`)** as >95% of residual movement energy.
* **Inkling 2 Mini & Qwen4-35B-A3B (`16 MB` tile, $B=1, S=4096$):**
  * Moving from 2D `M8` (`1.97 TB/s`) to 3D `4 µm @ 0.55–0.65 V` (`306.7 TB/s`) boosts **Inkling 2 Mini** by **`5.28×` Tokens/J (`590` vs. `112`)** and **`49.5×` decode throughput**, and boosts **Qwen4-35B-A3B** by **`5.61×` Tokens/J (`800` vs. `143`)** and **`67.4×` decode throughput**.
  * Both models hit $B_{\text{crit}}^{\text{time}} = 1$ on 3D yet remain **energy-bound by data movement until $B_{\text{crit}}^{\text{energy}} = 64$**.

---

## 5. Subdocument Map

1. **[Part I: Wires, Bonds, Transceivers & 2D Crosstalk (`01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md`)](01_SILICON_WIRES_BONDS_AND_TRANSCEIVERS.md)** — Deep ECE 462 circuit derivations, `ngspice` BSIM4 waveforms, StrongARM offset walls, $p^*$ pitch floor, and 2D weight-bit coupling matrices.
2. **[Part II: Architecture, Iso-Constraints & The Dual Roofline (`02_ARCHITECTURE_ISO_CONSTRAINTS_AND_DUAL_ROOFLINE.md`)](02_ARCHITECTURE_ISO_CONSTRAINTS_AND_DUAL_ROOFLINE.md)** — Tile sizing, `iso_capacity` vs. `iso_footprint` vs. `iso_bandwidth`, the 3D SRAM overhang wall, and why $B_{\text{crit}}^{\text{time}} \neq B_{\text{crit}}^{\text{energy}}$.
3. **[Part III: Wiring Inkling 2 Mini & Qwen4-35B-A3B (`03_WIRING_INKLING2MINI_AND_QWEN4_35B.md`)](03_WIRING_INKLING2MINI_AND_QWEN4_35B.md)** — Operator-by-operator silicon bottlenecks of looped `NVFP4` MoE vs. `3:1` Gated DeltaNet + QSA + 256-expert MoE + N-gram lookups, plus critical limitations.
