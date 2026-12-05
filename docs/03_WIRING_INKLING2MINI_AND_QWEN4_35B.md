# Part III: Wiring Modern Inference Models — *Inkling 2 Mini* vs. *Qwen4-35B-A3B*

> *"Model innovations that look like pure math tricks on paper—looped layers, Gated DeltaNet, 256-expert MoE, NVFP4, and N-gram tables—are physically interconnect traffic patterns."*

This subdocument maps two late-2026 open inference architectures (`workloads/models.py`) onto our SPICE-calibrated 2D and 3D 45 nm tiles (`results/day1_summary.json`, `results/day2_research.json`, `fig3`–`fig5`, `fig8`), exposing which ML architecture choices align with 3D hybrid bonding and where hidden silicon cliffs emerge.

---

## 1. Exact Architectural & Silicon Decomposition

*(Scale note: Because a single 45 nm `16 MB` SRAM die cannot physically hold 20–35 GB on-chip, all per-token numbers evaluate normalized per-tile execution across the SRAM↔MAC interconnect boundary, preserving exact arithmetic intensities, bitwidths, state sizes, and `Tokens/J` / ridge-point ratios.)*

| Architectural Property | **Dense-3B-GQA** (Baseline) | **Inkling 2 Mini** (Thinking Machines) | **Qwen4-35B-A3B** (Alibaba Qwen) | Silicon Wire Consequence |
| :--- | :---: | :---: | :---: | :--- |
| **Physical / Logical Depth** | `28 / 28` | `24 / 48` (`6 + 3×12 + 6`) | `40 / 40` (`10 × [3 GDN + 1 QSA]`) | Looping reuses weights *only* if cached locally (`fig8`). |
| **Hidden Size $d$** | `2,560` | `2,304` | `2,048` | Smaller $d$ shrinks projection matrix width. |
| **Attention Mechanism** | `20Q / 4KV` GQA (`128`) | `20` SWA (`1024`) + `4` Global GQA (`24Q/8KV, 96`) | `30` Gated DeltaNet (`32V/16QK, 128`) + `10` QSA (`2048` sparse) | DeltaNet fixes state at `30 MB/seq`, flat to `128K` (`fig5`). |
| **FFN / MoE Sparsity** | Dense (`6912`) | `128` experts, `top-8` (`d_ff=1200`) | `256` routed + `1` shared, `top-8` (`d_ff=512`) | `8/256` lowers $B=1$ AI and delays batch saturation (`B=64+`). |
| **Native Precisions** | `INT8` | `NVFP4` (`L0–19`) + `MXFP8` (`L20–23`) | `NVFP4` / `MXFP8` / `BF16` + `20.5B` Engram | `NVFP4` cuts bytes `~3.5×` vs. `BF16` and alters Miller coupling. |

---

## 2. *Inkling 2 Mini*: The Looped-Core SRAM Reuse Cliff

In **Inkling 2 Mini**, layers `6–17` execute **three times sequentially** per token (`48` logical passes from `24` physical layers), activating `~3.4B` unique parameters (`~5.4B` effective weight activations across the loop).

1. **The Wire Penalty on Eviction (`fig8` left):**
   * **If local SRAM evicts looped weights (`cache_hit = 0%`):** Total bytes moved across the bus at $B=4, S=4096$ jumps to **`7.64 GB`**, trapping efficiency at **`50.8 Tokens/J` (2D)** and **`581.8 Tokens/J` (3D)**.
   * **If local SRAM retains the looped core (`cache_hit = 100%`):** Off-tile wire fetches drop to **`4.50 GB`** (`41%` less wire traffic!), boosting efficiency by **`1.73×` in 2D (`87.9 Tokens/J`)** and **`1.49×` in 3D (`864.4 Tokens/J`)**.
   * **Physical takeaway:** Layer looping without sufficient fast local SRAM *multiplies* wire energy; 3D hybrid bonding over stacked SRAM directly turns Inkling's looped core from a memory bottleneck into free compute depth. *(Modeling note: in `arch/tile.py`, `working_set_mb = 12.0` is an explicitly parameterized per-tile shard threshold representing a multi-tile slice of the looped block, not an intrinsic constant of Inkling 2 Mini's `~6.6 GB` full looped core.)*
2. **Global vs. Sliding-Window Attention (`fig5` left):**
   * `20` of `24` layers cap KV reads at `1,024` tokens, while `4` global GQA layers still grow linearly with $S$. Out at $S = 128\text{K}$ (`B=1`), Inkling's decode energy rises `~2.3×` from `S=1K -> 128K` on 3D (`~1.8 -> 4.3 mJ/token`)—far milder than `Dense-3B`'s `~4.8×` jump, yet steeper than Qwen4.

---

## 3. *Qwen4-35B-A3B*: DeltaNet State, 256-Expert Sparsity, and N-gram Gather

1. **Why 3:1 Gated DeltaNet + QSA Dominates Long Context (`fig5` left):**
   * Each of the `30` Gated DeltaNet layers maintains a fixed `32 × 128 × 128` BF16 recurrent state (`1.0 MB` read + `1.0 MB` write per sequence, independent of $S$), and each of the `10` QSA layers reads a capped `2,048`-token sparse KV window.
   * Result: Across $S = 1\text{K} \to 128\text{K}$ (`B=1`), Qwen4's decode energy stays **completely flat** (`~15.2 mJ` on 2D `M8`; **`~1.24 mJ` on 3D `4 µm @ 0.65V`**)!
   * **Critical nuance:** Notice the **crossover against GQA at short context!** Reading+writing `1 MB` of recurrent state per DeltaNet layer (`30 MB × 2 = 60 MB/token` across 30 layers) is *larger* than a `GQA 2-KV-head` cache at `S = 512` (`~0.5 MB/layer`). DeltaNet is a *long-context* wire optimization ($S \gtrsim 4\text{K–}8\text{K}$), not a short-context one.
2. **256-Expert MoE Occupancy vs. Batch Size (`fig3`):**
   * Why did Qwen4's overall arithmetic intensity only grow `4.16×` from $B=1 \to 64$ (`3.49 -> 14.51 FLOPs/byte`), instead of `~64×` like a dense model? Because at $B=1$ you load `8/256` routed experts (`+1` shared); at $B=64$, coupon-collector routing (`_expected_unique_experts`) loads **`~190–203` unique experts**—so weight bytes *also* scale ~`22×` while DeltaNet's `60 MB/token` state scales linearly with $B$!
   * Even on 3D (`306.7 TB/s`), Qwen4 stays **energy-bound by data movement until $B_{\text{crit}}^{\text{energy}} = 64$**, though optimal `Vdd_link = 0.55 V` delivers **`800.2 Tokens/J`** at `B=1` (**`5.61×` over 2D's `142.5 Tokens/J`**, and **`67.4×` faster decode!**).
3. **Precision & Bus-Invert Coding (`fig8` right, `B=1, S=16K`):**
   * Moving `Qwen4-35B-A3B` from `BF16` $\to$ `MXFP8` $\to$ `NVFP4` $\to$ `NVFP4 + Bus-Invert` scales 3D decode efficiency monotonically: **`349.6` $\to$ `472.3` $\to$ `797.0` $\to$ `950.1 Tokens/J`** (`2.72×` total gain purely from bitwidth + 2D grid coupling reduction!).
4. **Engram `20.5B` N-gram Lookup:** Modeled explicitly as a `0-MAC` gather (`~64 KB/token` active slice); on-chip SRAM-tier bandwidth handles it cleanly (`<1%` of `mJ/token` vs. `~1.5 GB` active MoE weights), *unless* forced off-package to DRAM (`Horowitz 2014` `10–20 pJ/bit`), where pure lookups immediately spike energy!

---

## 4. Critical Limitations & Next Steps (Days 3–5)

To keep this research honest, four boundaries remain open for Days 3–5:
1. **PDK & Layout Grounding:** Current $p^*$ values (`1.5, 3.5, 5.0 µm`) are 45 nm area estimates; Day 3 Virtuoso DRC/LVS/PEX layouts and Spectre `.scs` runs (`cadence_decks/`) will replace them with exact extracted silicon numbers.
2. **Real Checkpoint Bit Traces:** `weight_stats.py` currently samples Gaussian-quantized weight distributions; Day 2/3 can ingest real open HuggingFace `safetensors` weights to verify true spatial/bit-plane correlation.
3. **Thermal & Power Delivery Limits:** Following Prof. Verma's scope guidance, 3D thermal resistance (`°C/W`) is held out of scope—note that stacking a `236 TOPS` `256×256` array at `1.8 GHz` under SRAM requires validating power density (~`0.3–0.6 W/mm²` at `0.55–0.65 V` vs. `>1.5 W/mm²` at `1.0 V`!).
4. **Single-Tile Normalization:** Multi-chip all-reduce networks (NVLink/UCIe) are excluded; results characterize the SRAM↔compute tier of each tile.

---

## 5. Worked Q&As (*How to Scale Your Model* Style)

> **Q3.1:** *At $B=1$ and context $S = 16\text{K}$, `Inkling 2 Mini` has only `~3.4B` active parameters (`NVFP4`), almost matching `Qwen4-35B-A3B` (`~3.8B` active). Why does `Qwen4-35B-A3B` beat `Inkling 2 Mini` in Tokens/J on BOTH 2D (`142.5` vs `111.9` @ $S=4\text{K}$) and 3D (`800.2` vs `590.4`)?*  
> **Answer:** Two reasons (`fig4` right): (1) Inkling loops layers `6–17` `3×` (`48` logical passes vs. `40`), forcing extra `attn_proj` + `MoE FFN` passes (`~5.4B` weight visits vs. `~3.8B`) whenever local SRAM reuse is partial (`55%`); (2) at $S=16\text{K}$, Inkling's `4` global GQA layers (`24Q/8KV`) push `KV/State` to ~20% of token energy, whereas Qwen4's `3:1` DeltaNet + `2K`-budget QSA keeps state cost bounded.

> **Q3.2:** *When does `3D hybrid bonding` + `NVFP4` + `Bus-Invert` deliver its largest compound multiplier on `Qwen4-35B-A3B` (`B=1, S=16K`)?*  
> **Answer:** Comparing a baseline `2D M8` chip running `BF16` weights (**`27.4 Tokens/J`**) against a `3D 4 µm @ 0.65 V` stack running `NVFP4 + Bus-Invert` (**`950.1 Tokens/J`**) yields a **`34.7×` compound efficiency gain** (`day2_research.json`): ~`12.8×` from 3D packaging + $V_{\text{DD,link}}$ scaling, and ~`2.7×` from `NVFP4` + 2D grid coupling reduction.
