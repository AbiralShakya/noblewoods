# `noblewoods` — ML Systems & Architecture POV

**Audience:** ML Systems / Co-Design Researchers (FlashAttention / Mamba / SonicMoE / Roofline level of rigor)  
**Scope:** Bridging 45 nm BSIM4 circuit physics (`2D`, `2.5D` passive interposer, `3D` F2F hybrid bonding) to operator-level execution of **Dense-3B-GQA**, **Inkling 2 Mini** (Looped MoE, `NVFP4`/`MXFP8`), and **Qwen4-35B-A3B** (`3:1` Gated DeltaNet + QSA + `256`-expert MoE + Engram N-gram).

---

## 1. The Exact Systems Gap We Are Targeting

Analytical LLM performance tools (*How to Scale Your Model*, `GenZ`, `LLM-Viewer`) model hardware as a two-parameter envelope $(C_{\text{peak}}, W_{\text{mem}})$:
$$T_{\text{step}} = \sum_{op} \max\!\left(\frac{\text{FLOPs}_{op}}{\eta_c C_{\text{peak}}}, \; \frac{\text{Bytes}_{op}}{\eta_w W_{\text{mem}}}\right)$$
This abstraction works well for **cluster-level tensor/pipeline parallelism** where HBM3e and NVLink are fixed commercial parts. It breaks down completely when co-designing **on-package SRAM-compute architectures** (2D SRAM tiles, 2.5D interposer chiplets, 3D SRAM-on-logic) or **edge System-1 inference silicon** (`B=1` control loops), for three quantitative reasons:

1. **$W_{\text{link}}$ and $E_{\text{bit}}$ are coupled functions of layout geometry, capacity $M$, pitch $p$, and $V_{\text{DD,link}}$:** Increasing on-chip SRAM $M$ in 2D increases Manhattan routing distance $L_{\text{2D}} \propto \sqrt{M}$ (`6.69 mm` at `2 MB` $\to$ `14.38 mm` at `64 MB` on a `101.7 mm²` `256×256` MAC die), growing link energy from `0.90` to `1.96 pJ/bit` while perimeter bandwidth stays pinned at `1.64–1.97 TB/s`.
2. **Time-bound vs. Energy-bound divergence ($B_{\text{crit}}^{\text{time}} \neq B_{\text{crit}}^{\text{energy}}$):** Adding parallel metal layers or 3D bonds pushes $B_{\text{crit}}^{\text{time}} \to 1$, yet **data-movement energy still dominates total joules** until arithmetic intensity clears the energy ridge $I_{\text{crit}}^{\text{energy}} = 8(E_{\text{SRAM}} + E_{\text{redist}} + E_{\text{link}}) / (E_{\text{MAC}}/2)$. On our `3D 4 µm @ 0.65V` tile (`306.7 TB/s`), both **Inkling 2 Mini** and **Qwen4-35B-A3B** hit $B_{\text{crit}}^{\text{time}} = 1$ yet remain energy-bound by data movement up to **$B_{\text{crit}}^{\text{energy}} = 64$**.
3. **Black-box rooflines miss operator-level silicon interactions:** On `Inkling-2-Mini` (`B=64, S=4096`), a fixed-bandwidth `GenZ`-style global roofline predicts `27,964 tok/s` and accounts for `0.0 mJ` of wire energy; per-operator evaluation (`noblewoods`) captures `FP4`-doubled compute peaks (`48,204 tok/s`) and exposes **`23.36 mJ/step` (`47.1%` of total energy)** spent in data movement (`results/day2_research.json`).

### Abstracting Away VLIW / ISA / Compiler Scheduling Cleanly
We intentionally abstract away VLIW instruction encoding, warp/threadblock scheduling, and register-file bank conflicts via the **speed-of-light utilization envelope** ($\eta_c, \eta_w = 1.0$ baseline, parameterizable). This abstraction is exact for packaging comparisons because for a fixed `256×256` systolic MAC core, instruction-fetch and control-plane overheads are **invariant across `2D`, `2.5D`, and `3D` interconnects**—they add an identical baseline term that cancels out of the interconnect delta.

---

## 2. Silicon Substrate Summary (What the ML System Sees)

All hardware constants come from `ngspice 47` BSIM4 (Level 54, `FO4 = 13.01 ps`) and `arch/tile.py` (`256×256` MAC array = `101.74 mm²`, `f_core = 1.80 GHz`, `C_peak = 235.9 TOPS FP8 / 471.9 TOPS FP4`, anchored to Horowitz ISSCC 2014 `e_mac_fp8 = 0.16 pJ`, `e_sram = 0.065 pJ/bit`):

| Packaging / Layout (`16 MB` Tile) | Wire $L$ (mm) | Link $W$ (TB/s) | Link $E$ (pJ/b) | Total Move $E$ (pJ/b) | Physical Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **2D `M8` Single Slab** (`1.0 V`) | `9.71` | `1.97` | `1.234` | `1.326` | Perimeter tracks + `M8` global repeaters |
| **2D `M8` Perimeter Ring** (`1.0 V`) | `6.80` | `3.47` | `0.878` | `0.970` | 4-edge tracks; still `6.8 mm` global wires |
| **2D `M8` `4×4` Checkerboard** (`1.0 V`) | `2.72` | `5.95` | `0.388` | `0.610` | Cuts local wire; pays `+0.18×` global partial-sum reduction |
| **2.5D Passive Si-Interposer** (`1.0 V`) | `10.21` | `0.37` | `0.605` | `0.697` | Thick `35 Ω/mm` RDL saves energy, but **`35 µm` bump shoreline chokes BW** |
| **3D F2F Hybrid Bond (`4 µm @ 0.65 V`)** | `0.15` (subbank) | `306.7` | `0.00165` | **`0.094`** | **98% of move energy is SRAM array (`65 fJ/b`) + `M4` subbank (`27 fJ/b`)** |

**Key physical ceiling (`fig7`):** Once `M > 16 MB` on a `101.7 mm²` logic die (`32 MB = 174.5 mm²`, `64 MB = 349 mm²`), the 3D SRAM die **overhangs** the logic die, forcing horizontal `M8` redistribution (`0.027 -> 0.239 pJ/b`) and dropping `Inkling-2-Mini` (`B=8`) efficiency from `783 -> 310 Tokens/J`.

---

## 3. Operator-Level Decomposition: *Inkling 2 Mini* vs. *Qwen4-35B-A3B*

*(Scale Note: A single 45 nm `16 MB` SRAM die cannot hold 20–35 GB on-chip; per-token evaluations measure normalized per-tile execution across the SRAM↔MAC boundary, preserving exact arithmetic intensities, precisions, state scaling, and `Tokens/J` ratios.)*

### A. *Inkling 2 Mini* (Looped MoE, `NVFP4` / `MXFP8`)
* **Execution Graph (`workloads/models.py`):** `d = 2,304`, `24` physical layers (`0–5` once, `6–17` **looped `3×`**, `18–23` once $\to$ `48` logical passes), `20` sliding-window (`1,024`) + `4` global GQA (`24 Q / 8 KV`, `head_dim = 96`), `128` routed experts (`top-8`, `d_ff = 1200`), `NVFP4` (`L0–19`, `0.5625 B/param` incl. FP8 microscale) + `MXFP8` (`L20–23`).
* **The Looped-Core SRAM Reuse Cliff (`fig8`):** Because `layers 6–17` execute `3×`, evicting active weights between passes forces re-fetching across the interconnect (`7.64 GB` moved at `B=4, S=4K` $\to$ `50.8 Tok/J` on 2D, `581.8 Tok/J` on 3D). Retaining the looped subset in local SRAM (`cache_hit = 100%`) drops wire traffic `41%` (`4.50 GB`) and lifts efficiency to **`87.9 Tok/J` (2D)** and **`864.4 Tok/J` (3D)**. *(Note: in `arch/tile.py`, `working_set_mb = 12.0` is an explicitly parameterized per-tile shard threshold, not an intrinsic constant of the full `~6.6 GB` looped core.)*

### B. *Qwen4-35B-A3B* (`3:1` Gated DeltaNet + QSA + `256`-Expert MoE + N-gram)
* **Execution Graph:** `d = 2,048`, `40` layers = `10 × [3 Gated DeltaNet + 1 QSA]`, `256` routed experts + `1` shared (`top-8`, `d_ff = 512`), plus `~20.5B` Engram N-gram lookup (`~64 KB/tok` zero-MAC gather).
* **Gated DeltaNet State Crossover (`fig5`):** `30` DeltaNet layers (`32 V / 16 QK`, `head_dim = 128`) maintain a fixed recurrent state of `32 × 128 × 128 × 2 B = 1.0 MB/layer/seq` (`60 MB` read+write across 30 layers per token, independent of $S$). At short context ($S \le 512$), that state exceeds a small GQA KV cache; from $S = 4\text{K} \to 128\text{K}$, DeltaNet + `2K`-sparse QSA keeps Qwen4's 3D decode energy **completely flat (`~1.24 mJ/tok`)** while `Dense-3B` rises `~4.8×` and `Inkling` rises `~2.3×`.
* **256-Expert Batch Amortization (`fig3`):** At $B=1$, Qwen4 loads `8/256` experts; at $B=64$, coupon-collector occupancy ($E(1 - (1 - 8/256)^{B_{\text{eff}}})$) expands unique experts loaded to `~203`, while DeltaNet state scales linearly with $B$—so overall arithmetic intensity grows only `4.16×` (`3.49 -> 14.51 FLOPs/byte`), keeping $B_{\text{crit}}^{\text{energy}} = 64$.

### C. Bit-Plane Coupling & Precision Scaling (`workloads/weight_stats.py`, `fig5`, `fig8`)
Measuring temporal/spatial transitions on quantized weight distributions:
* Raw `NVFP4` exhibits `alpha_01 = 0.238`, `Miller_1D = 1.247`, `Miller_2D = 0.997`. Applying Stan-Burleson bus-invert across the `3×3` bond grid drops relative coupling energy from `0.95×` to **`0.68×`**.
* On `Qwen4-35B-A3B` (`B=1, S=16K`), moving `BF16 -> MXFP8 -> NVFP4 -> NVFP4+BI` scales 3D efficiency **`349.6 -> 472.3 -> 797.0 -> 950.1 Tokens/J`** (`2.72×` from precision + bit-coding; **`34.7×` total** vs. `2D M8 BF16` at `27.4 Tokens/J`).

---

## 4. Iso-100 mm² Co-Design & Edge System-1 Implications (`fig10`)

* **Iso-100 mm² Chip Partitioning:** Sweeping logic area fraction $\phi \in [0.15, 0.85]$ at fixed `100 mm²` die footprint shows `Dense-3B` and `Qwen4-35B-A3B` form U-shaped 2D/2.5D curves (minimizing wire distance away from `50/50`), whereas `Inkling-2-Mini` rises monotonically with SRAM share until its local cache saturates (`940.3 Tok/J` on 3D at `65%` SRAM).
* **Edge Robotics (`B = 1` System-1 Control Loops):** At `B=1`, `2D M8` burns `>95%` of joules on interconnect/SRAM. Switching to `3D 4 µm @ 0.55V` delivers **`5.28×` `Tokens/J` (`49.5×` `tok/s`)** on Inkling and **`5.61×` `Tokens/J` (`67.4×` `tok/s`)** on Qwen4—and under a `115 mm²` `iso_footprint` edge SoC budget, 3D delivers **`7.59×` higher `Tokens/J`** than 2D (`2.43 MB` vs. `16 MB` SRAM).

---

## 5. Honest Engineering Gaps (Path to SonicMoE-Tier Artifact)

To elevate this from a calibrated analytical/SPICE simulator to a full systems benchmark:
1. **Real Checkpoint Traces:** Replace synthetic Gaussian-quantized weight streams in `weight_stats.py` with live `safetensors` weight tensors from open checkpoints (e.g., `Qwen` / `OLMoE`) to verify true bit-plane correlation.
2. **Double-Buffered Overlap & Kernel Scheduling:** Current per-operator `max(T_math, T_wire)` assumes zero cross-operator overlap; modeling explicit asynchronous DMA/TMA double-buffering across layers tightens throughput predictions.
3. **Multi-Chiplet Collectives (`AllReduce` / `MoE All-to-All`):** Extending `roofline_bridge.py` with chiplet-to-chiplet `TP` and `EP` collectives across `2.5D` vs. `3D` bridges for both inference and `Fwd+Bwd` training.
4. **Cadence PEX Calibration:** Replacing `tech_45nm.py` estimated $A_{\text{I/O}}$ with Virtuoso-extracted $p^*$ and Spectre PDK corners.
