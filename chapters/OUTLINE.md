# How to Wire Your Model

A 3-chapter monograph in the spirit of *How to Scale Your Model*, derived from 45nm SPICE waveforms, layout area constraints, and exact LLM operator profiles.

---

## Chapter 1: Wires, Bonds, and the Physics of Moving a Bit
- **Core question:** Why does moving 1 bit 5 mm across a 45nm chip cost far more energy than an 8-bit MAC, and what physically changes when you bond an SRAM die face-to-face over logic?
- **Key derivations & SPICE proofs:**
  1. 2D perimeter bottleneck ($\propto \sqrt{M}$) vs. 3D area scaling ($\propto M / \max(p, p^*)^2$).
  2. Optimal repeater spacing ($\ell_{\text{opt}}, k_{\text{opt}}$) and Elmore delay vs. `ngspice` 45nm BSIM4 waveforms (`fig1_spice_vs_analytical.png`).
  3. **Signaling Regime Inversion:** Why low-swing + clocked sense-amp wins above ~1.2 mm in 2D, yet loses to a bare full-swing inverter on a ~4 fF 3D hybrid bond.
  4. **Layout Pitch Floor ($p^* = \sqrt{A_{\text{I/O}}}$) & Wide-and-Slow $V_{\text{DD}}$ Scaling:** Trading massive 3D lane density for quadratic $V_{\text{DD}}^2$ energy reduction (`fig2_pitch_wall_and_vdd_pareto.png`).
  5. **1D vs. 2D Spatial Crosstalk Matrix:** Extending ECE 462's 1D bus matrix to a $3\times 3$ hybrid-bond grid on `NVFP4`, `MXFP8`, `INT8`, and `BF16` weights (`fig5_context_and_bit_coupling.png`).
- **Worked Q&As:**
  - *Q1.1:* Shrinking bond pitch from $10\,\mu\text{m}$ to $1\,\mu\text{m}$ with a $16\,\mu\text{m}^2$ sense-amp cell—how much bandwidth density do you gain?
  - *Q1.2:* At what 2D wire length $L^*$ does 1 bit transfer equal an 8-bit MAC?

## Chapter 2: The Dual Roofline — Why "Compute-Bound" Is a Lie for Energy
- **Core question:** *How to Scale Your Model* gives one critical batch size $B_{\text{crit}}^{\text{time}} = C_{\text{peak}} / W$. What happens when $W$ and $E_{\text{bit}}$ come from real silicon wires?
- **Key derivations:**
  1. Silicon-derived $B_{\text{crit}}^{\text{time}}(M, p, V_{\text{DD}})$ and $B_{\text{crit}}^{\text{energy}}(M, p, V_{\text{DD}})$.
  2. Why adding parallel 2D metal layers lowers $B_{\text{crit}}^{\text{time}}$ without moving $B_{\text{crit}}^{\text{energy}}$—creating the **"compute-bound in time, wire-bound in energy"** regime (`fig3_dual_roofline_phase.png`).
  3. Solving for optimal link supply $V_{\text{DD,link}}^*(B)$ across decode vs. prefill.
- **Worked Q&As:**
  - *Q2.1:* You run a 4-layer 2D chip past $B_{\text{crit}}^{\text{time}}$—why are >75% of chip joules still spent moving bits?
  - *Q2.2:* Under iso-capacity vs. iso-footprint ($115\text{ mm}^2$), how much SRAM and throughput does 2D actually give up?

## Chapter 3: Wiring Real Models — Inkling 2 Mini vs. Qwen4-35B-A3B
- **Core question:** How do late-2026 inference architectures—Looped MoE (**Inkling 2 Mini**) and 3:1 Gated DeltaNet + Sparse Attention + 256-Expert MoE + Engram N-gram (**Qwen4-35B-A3B**)—stress 2D vs. 3D silicon?
- **Key findings (`fig4_inkling_vs_qwen4_2d_vs_3d.png`, `fig5_context_and_bit_coupling.png`):**
  1. **Inkling 2 Mini:** Looping layers `6–17` `3×` creates a sharp local-SRAM reuse cliff, while `NVFP4` halves weight bytes vs. `MXFP8` and shifts 1D vs. 2D coupling.
  2. **Qwen4-35B-A3B:** `3:1` Gated DeltaNet keeps decode energy flat out to 128K context (unlike GQA), while `8/256` MoE sparsity crushes low-batch arithmetic intensity until $B \ge 64$ and Engram N-gram behaves as pure zero-MAC wire traffic.
- **Worked Q&As:**
  - *Q3.1:* At $B=1, S=128\text{K}$, when does Qwen4's fixed `30 MB` DeltaNet state lose vs. win against GQA KV cache?
  - *Q3.2:* What is the exact Tokens/J jump of Inkling 2 Mini when its looped block fits in 3D-stacked SRAM?
