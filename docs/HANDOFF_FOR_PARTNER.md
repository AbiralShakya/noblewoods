# noblewoods: Handoff for engineering and scoping

**Who this is for:** my project partner and the coding agents he runs. It captures everything from a long working session: what the project is, how the code works end to end, what we found wrong, what was fixed, what our professor (Prof. Naveen Verma) is likely to push on, and a prioritized task list with acceptance criteria.

**Read this first, then work from the task list in section 12.** Everything here was checked against the code on branch `claude/admiring-hopper-o82f4s`. Numbers marked "pre-fix" were measured before the Qwen4 builder fixes; section 10 has the post-fix headline.

---

## 0. Ground rules for whoever picks this up

- **Branch:** work on `claude/admiring-hopper-o82f4s` (or a branch off it). Don't push to `main` without agreeing first.
- **Commits:** author them as yourself. Don't add AI co-author trailers. Abiral asked for commits under his own name.
- **Plain English.** Abiral's strongest feedback: **no unexplained jargon.** Every named circuit, paper or symbol must say what it is and why it matters, in one sentence, the first time it appears. Answers must lead with the conclusion.
- **Honesty about status.** Never present an analytical estimate as a SPICE or Cadence result. Always say which layer a number comes from (section 5).
- **Tests:** `python3 -m unittest discover -s tests` must stay green. ngspice tests need `ngspice` on PATH (`apt-get install -y ngspice`, version 42+).
- **Don't fabricate numbers.** If a value is a guess or a published constant, label it as one.

---

## 1. The project in one paragraph

**Question:** how much does chip packaging (2D planar, 2.5D interposer, 3D hybrid bonding) change the energy and speed of running a large language model, once real circuits, real data and real memory limits are included?

**Thesis:** for LLM decode, moving data costs more than doing math. Packaging sets what moving one bit costs, so it changes tokens per joule.

**Current headline (pre-fix, Qwen4-35B-A3B, NVFP4, batch 8, context 4096, spilling to 3D-stacked DRAM):**
- A 3D bond costs about **316× less energy per bit** than a long 2D wire (3.9 fJ vs 1,234 fJ).
- Whole-model energy improves only about **2×**, because once on-chip wires are cheap, **off-chip DRAM traffic dominates** (88% of 3D energy).
- The 3D design also breaks the air-cooling limit: 1.15 W/mm² against a 0.85 limit.

**Why the method scales:** we never simulate the whole chip. We simulate one repeating bit-lane (driver → wire or bond → receiver) in SPICE, fit closed-form equations to it, and multiply by the exact number of bits each operator of the model moves.

---

## 2. Repository map

```
noblewoods/   CLI (`noblewoods pareto`) and top-level API
silicon/      tech_45nm.py   45 nm constants: metal RC per µm, bond parasitics, transistor constants, I/O cell area estimates
              analytical.py  closed-form delay/energy for 2D wire, 3D bond, 2.5D interposer, receivers, flip-flops
              spice_gen.py   generates ngspice netlists (and Spectre .scs decks)
              spice_runner.py runs ngspice, parses delay and energy
arch/tile.py  the hardware "tile": MAC array + SRAM + link + external DRAM tier; floorplan → wire length, lanes, bandwidth
workloads/    models.py          model → operator list (hand-built Qwen4, Inkling, Dense-3B; HF config, CUDA-graph JSON, torch.fx front ends)
              weight_stats.py    bits on wires: quantization, bus packing, C_T matrix energy, real-checkpoint loading
              roofline_bridge.py roll-up: per-operator time and energy → tokens/s, tokens/J, W/mm²; Pareto sweep
scripts/      run_day1..5.py, reproduce_all.py   experiments and figures (need matplotlib)
              trace_end_to_end.py        one workload through every stage, real numbers per stage
              walkthrough_hf_to_spice.py HF files → SPICE, with hand derivations ASSERTED against the code (24 checks)
              fetch_hf_slice.py          downloads config.json + chosen tensors with HTTP range requests (no 60 GB download)
cadence_decks/ Spectre decks (were placeholders, see section 10, fix F)
tests/        unit + ngspice integration tests
report/, docs/ LaTeX report/monograph and notes
```

**Quick start:**
```bash
python3 -m unittest discover -s tests
python3 scripts/trace_end_to_end.py
python3 scripts/fetch_hf_slice.py Qwen/Qwen3-30B-A3B --layers 0 --proj q_proj model.layers.0.mlp.experts.0.gate_proj.weight
python3 scripts/walkthrough_hf_to_spice.py
```

---

## 3. The stack, top to bottom (the blackboard picture)

```
L0  Model       config: layers, width d, heads, experts, top-k, precision
L1  Operators   per operator: MACs, weight bytes, state (KV/recurrent) bytes, activation bytes, precision
L2  Bits        how often a wire flips 0→1 (α) and how much neighbours add (Miller factor M), from quantized weights; C_T matrix energy
L3  Floorplan   areas → wire length L, number of parallel lanes N, bandwidth; SRAM ports; DRAM spill; thermal cap
L4  One lane    closed-form delay and energy per bit, plus the pitch floor p*
L5  SPICE       BSIM4 45 nm netlist of ONE lane, used to check L4
L6  Layout      (planned) Virtuoso layout + Quantus extraction → real capacitances and cell area
       ↑ roll-up: Σ over operators of max(math time, wire time, DRAM time); Σ of bits × energy per bit
```

### L0 → L1: lowering a model to operators (`workloads/models.py`)
- **Rule 1:** MACs scale with batch B. **Weight bytes don't**: weights are loaded once per step and shared by every token in the batch.
- **Rule 2 (mixture-of-experts):** unique experts loaded per layer, with mild routing locality (0.15):
  `E[U] = E_total · [1 − (1 − k/E_total)^(1 + (B−1)·0.85)]`. Qwen4 at B=8 gives 50.7 of 256.
- **NVFP4** = 4 bits per weight + one 8-bit scale per 16 weights = 4.5 bits = **0.5625 bytes per parameter**.

Hand-checked example, Qwen3-30B-A3B layer 0, B=8, S=4096, NVFP4 (the walkthrough script asserts each of these):

| Operator | Formula | Value |
|---|---|---|
| attn_proj params | d·hd·(nq+2nkv) + nq·hd·d = 2048·128·40 + 32·128·2048 | 18.87 M |
| attn_proj MACs | B × params | 1.51e8 |
| attn_proj weight bytes | params × 0.5625 (not × B) | 10.6 MB |
| attn_kv bytes | B·2·nkv·hd·S·2 B | 67.1 MB |
| moe_ffn unique experts | 128·[1−(1−8/128)^(1+7·0.85)] | 46.26 |
| moe_ffn weight bytes | 46.26 × 3·2048·768 × 0.5625 | 122.8 MB |
| Whole model | 30.53 B params (model card says 30.5 B) | 37.2 GMAC, 9.86 GB per step, 7.55 FLOP/byte |

**Arithmetic intensity** (FLOPs per byte) of 7.5–7.8 is near the chip's ridge point (~4 FLOP/B), so decode is memory-bound, which is why wires matter.

### L1 → L2: bits on wires (`workloads/weight_stats.py`)
Done concretely on real Qwen3-30B-A3B layer-0 `q_proj` weights:
1. **Read** 65,536 BF16 weights from the safetensors file.
2. **Quantize to NVFP4.** In each block of 16: find the largest magnitude, set a shared 8-bit (FP8 E4M3) scale, round each weight to the nearest of {0, 0.5, 1, 1.5, 2, 3, 4, 6} × scale, and encode it as 4 bits (1 sign + 3-bit index). The block becomes 16 weight codes + 2 scale nibbles = 18 nibbles.
3. **Pack onto a 64-wire bus.** 16 nibbles per clock cycle ("beat"); nibble j drives wires 4j..4j+3.
4. **α** = the fraction of (wire, cycle) pairs that go 0→1. Only that edge draws charge from the supply.
5. **Energy (Lecture 13 matrix form):** for consecutive beats, `E = V_newᵀ · C_T · (V_new − V_old) · V_DD²`. C_T is the capacitance matrix: the diagonal is self + coupling capacitance, off-diagonals are −coupling to neighbours (direct and diagonal on a bond grid). Sum over beats, divide by payload bits.
   - Toy check, 3 wires (C_L = 1 fF, C_I = 0.5 fF): all rise together = 3 fJ; middle falls while neighbours rise = 4 fJ (Miller effect).
6. **Bus-Invert coding:** one extra flag wire per 4-bit group. If more than 2 of the 4 wires would flip, send the complement and set the flag. At most 2 data flips per group per cycle.

Results on 4 µm bonds, after the two-level-scaling fix (section 10, fix A):

| Packing | Coding | α | Energy (fJ/bit) | vs raw |
|---|---|---|---|---|
| word-contiguous | raw | 0.249 | 1.331 | — |
| word-contiguous | Bus-Invert | 0.167 | 1.106 | −16.9% |

Before the fix: α 0.246, Bus-Invert −15.3%.

**How 65,536 weights stand in for the whole model:** step energy = Σ over operators of (exact bits moved, from L1) × (energy per bit, a *statistic* measured on a sample). Sampling noise is tiny (standard error on α ≈ 0.0008). **Representativeness is the real issue:** one slice of one layer is not every layer, projection, expert, or the KV/activation traffic. See task T4.

### L2 → L3: floorplan (`arch/tile.py`)
Default tile: 256×256 MAC array (101.7 mm², 1.8 GHz, 472 TOPS FP4) + 16 MB SRAM (87.2 mm²).

| Package | Wire length / pitch | Lanes | Bandwidth | What limits lanes |
|---|---|---|---|---|
| 2D slab | 9.7 mm (M8) | 8,768 | 1.97 TB/s | 35% of two die edges / M8 pitch |
| 2D 4×4 checkerboard | 2.7 mm | 26,432 | 5.95 TB/s | Die perimeter |
| 2.5D interposer | 10.2 mm | 2,304 | 0.37 TB/s | 35 µm microbumps |
| 3D hybrid bond | 4 µm pitch | 524,288 | 118 TB/s | Overlap area / pitch², capped by 256 subbanks × 2048 ports |

Formulas (all hand-checked in the walkthrough):
- Logic area = 65,536 × 1150 µm² × 1.35
- SRAM area = bits × 0.65 µm²
- 2D wire length = ½(logic side + SRAM side)
- Bandwidth = lanes × min(lane rate, core clock) / 8000

**External memory tiers:** 3D-stacked DRAM 12 TB/s and 1.10 pJ/b; HBM on interposer 2.4 TB/s and ~4.2 pJ/b; LPDDR 0.4 TB/s.
**Thermal caps:** 0.85 W/mm² with air cooling, 1.50 W/mm² with liquid.

### L3 → L4: one lane, closed form (`silicon/analytical.py`)
See section 4 for exact equations. Results:

| Link | Delay | Energy per bit |
|---|---|---|
| 2D slab (9.7 mm, 11 repeaters) | 226 ps | 1,234 fJ/b |
| 2D checkerboard | 63 ps | 360 fJ/b |
| 2.5D interposer | 355 ps | 605 fJ/b |
| 3D bond, 4 µm | 25 ps | 3.9 fJ/b |

### L4 ↔ L5: SPICE check
- The netlist: BSIM4 45 nm inverter driver chain → metal stub R/C → bond R → pad capacitance to ground → capacitors to 4 side and 4 diagonal neighbour pads (neighbours held still, or switched the opposite way for the worst case) → receiver inverter.
- **Delay** = time from input crossing V_DD/2 to output crossing V_DD/2.
- **Energy** = |∫ I_supply dt| × V_DD over one 0→1→0 cycle, × 0.25 for random data.

| Test | SPICE | Equations |
|---|---|---|
| FO4 inverter (sets transistor strength R_inv = 4230 Ω) | 13.01 ps | — |
| 3D bond, 4 µm | 26.7 ps, 4.29 fJ | 24.8 ps, 3.9 fJ |
| 2D M6 wire, 2 mm | 127.5 ps, 277 fJ | 121.5 ps, 242 fJ |

**The equations come out 5–13% too low** compared with SPICE: they underestimate cost.

### Roll-up (`workloads/roofline_bridge.py`)
- Per operator: time = max(2·MACs / peak compute, bytes / on-chip bandwidth, spilled bytes / DRAM bandwidth).
- Energy = MACs × E_MAC + bits × (SRAM read + SRAM-internal routing + link wire + driver/receiver + leakage) + spilled bits × DRAM energy.

Qwen4-35B-A3B, B=8, S=4096, 3D-stacked DRAM (pre-fix):

| Package | ms/step | Limited by | tok/s | tok/J | W/mm² |
|---|---|---|---|---|---|
| 2D slab | 2.66 | on-chip wires | 3,011 | 84 | 0.19 |
| 2D checkerboard | 0.88 | on-chip wires | 9,076 | 120 | 0.40 |
| 2.5D | 14.2 | on-chip wires | 563 | 115 | 0.03 |
| 3D | 0.40 | DRAM spill | 20,171 | 172 | 1.15 (too hot for air) |

Qwen3-30B-A3B from its HF config, same settings: 2D slab 43.7 tok/J, 3D 83.9 tok/J.

**Two separate "ridges":** the batch size where the chip becomes compute-bound differs for time and for energy. 3D is compute-bound in time from B=1 but in energy only from B≈64. Between them, it's fast enough but energy still goes to moving bits.

---

## 4. Exact analytical models

Units: R in Ω, C in fF, V in volts. α = probability a wire goes 0→1 per cycle.

**Transistor strength (α-power law):** `R_inv(V) = 4230 · V · ((1 − 0.32)/(V − 0.32))^1.35`, where 4230 Ω comes from the SPICE FO4 run.

**2D repeated wire:**
```
c_w = c_ground + 2·M·c_neighbour            (M = Miller factor; 1 = neighbours still)
ℓ_opt = √(2·R_inv·C_in·(1+γ) / (r_w·c_w))   repeater spacing (Bakoglu)
k_opt = √(R_inv·c_w / (r_w·C_in))           repeater size
N = round(L / ℓ_opt)
delay = N · 0.69·[ (R_inv/k)(γkC_in + c_w ℓ + kC_in) + r_w ℓ (0.5 c_w ℓ + kC_in) ]     (Elmore)
E = α·c_w·L·V²  +  α·1.12·(N+1)(1+γ)·k·C_in·V²  +  leakage
```
Example, M8 at 9.7 mm: ℓ_opt = 893 µm, k_opt = 105×, 11 repeaters. Without repeaters, delay would be 0.38·r·c·L² = 678 ps, against 226 ps with them.

**3D hybrid bond:** pad parasitics are a fit to published hybrid-bonding numbers (p = pitch in µm):
```
C_self = 1.1 + 0.18p,  C_side = 0.35 + 0.9/p,  C_diag = C_side/4,  R_bond = (4/p)^1.4
C_eff  = C_self + M·(4·C_side + 4·C_diag) + C_stub        (4 µm: 5.09 fF)
driver = 1–3 inverter stages sized by logical effort; delay = Σ 0.69·R·C + bond RC + receiver
E      = α·C_eff·V² + α·(driver + receiver gate caps)·V² + leakage
```

**Constants that are NOT simulated (scope boundary):**

| Constant | Value |
|---|---|
| MAC energy | 0.16 pJ (FP8), 0.085 pJ (FP4), × V² (Horowitz-style published values) |
| SRAM read | 0.065 pJ/bit (CACTI-style; sweep 0.065–0.25) |
| Core clock | min(1.8 GHz, 1/(26 × FO4)) |
| MAC cell area | 1150 µm² × 1.35 overhead |

**Receivers, in plain words:** low-swing schemes cut wire energy by swinging less than V_DD, but need a special receiver with a fixed per-bit cost.
- **StrongARM:** a clocked comparator; ~32 fJ per bit for its clock.
- **Hiraki95** (Hiraki et al., 1995): charge-sharing stacked bus; swing V_DD/4.
- **Zhang98** (low-swing signaling work by Zhang, George & Rabaey): a two-wire reduced-swing link with no clock; swing 0.3·V_DD.

Energy per bit = (slope × length) + fixed cost, so full swing wins on short wires and low swing on long ones. Our model's crossover points on M6: CMOS below 159 µm, Zhang98 from 159 to 910 µm, Hiraki95 above 910 µm. A 3D bond is roughly the capacitance of 25 µm of M6 wire, so **plain CMOS wins in 3D**: StrongARM would spend 32 fJ to save about 1 fJ, 8.55× worse.

**Conclusion:** in 2D, engineer the wire. In 3D, the wire almost disappears, and the cost moves to the flip-flop (a transmission-gate flip-flop is 68% of 3D link energy), the SRAM read and DRAM.

**Corners:** FF 0°C (fast, cold), TT 27°C (typical), SS 85°C (slow, hot). Zhang98's 0.195 V swing at 0.65 V supply **fails** at SS 85°C, so it's not reliable at low voltage.

---

## 5. Where numbers come from: analytical vs SPICE vs layout

**Every number in tokens/s, tokens/J and W/mm² comes from the analytical formulas. SPICE is never called inside the evaluation loop.**

SPICE enters in three ways only:
1. FO4 = 13.01 ps sets R_inv.
2. Some constants were **hand-set** to match SPICE (for example the 32 fJ StrongARM cost), not fitted automatically.
3. Validation plots (fig1, `run_day1.py`).

**Layout: nothing comes from Cadence yet.**

| Quantity | Current source |
|---|---|
| Metal resistance and capacitance per µm (M4/M6/M8) | Table of typical 45 nm-class values |
| Bond capacitances and resistance | Formula fit to published numbers |
| Miller factor M | Measured from bit statistics, applied to an **assumed 45% coupling share** of total capacitance |
| Pitch floor p* = √(I/O cell area) | Transistor-count area estimate, not a drawn cell |

---

## 6. Architecture: what the "tile" is and how it maps to real chips

- **256×256 MACs:** the size of Google TPU v1's matrix unit (28 nm, about 28 MB on-chip). **16 MB SRAM** is a round choice. Neither is derived.
- **The tile** = one compute array + one SRAM pool + one link + an external DRAM tier: a single-level, single-core abstraction.
- **TPU:** close in spirit. Missing: the vector unit (VPU), accumulators, multiple levels.
- **GPU (H100):** poor match. It's about 132 small cores (~228 KB SRAM each) + 50 MB shared L2 + an on-chip network + HBM.
- **What transfers to real hardware:** ratios, which term dominates, crossovers, where the ridges sit. **What doesn't:** absolute tok/s or tok/J for a product.

**Generalization plan (discussed, not built):** describe any accelerator as three kinds of thing:
1. **Compute units** with peak rate and energy per op per precision (MXU/VPU on TPU; tensor cores/CUDA cores on GPU).
2. **Memory levels** with capacity, bandwidth and energy per bit (registers → VMEM/SMEM/L2 → HBM).
3. **Links between levels**, whose bandwidth and energy come from **our physics model** (packaging, length, pitch). That's our unique contribution.

Each operator is then mapped to a compute unit and given a byte count per level, and evaluated with a roofline at each level. This is the Timeloop/Accelergy pattern (MIT). **We become the physics-based interconnect and packaging plug-in** rather than a new simulator. Out of scope, because it's what makes scope explode: cycle accuracy, scheduling, network congestion, re-implementing XLA or CUDA. Calibrate against one or two published or measured results instead.

---

## 7. Kernels and the "compiler"

Today's model is an **ideal kernel**:

| Assumption | Reality | Direction of error |
|---|---|---|
| Each weight byte read exactly once per step | Tiling may force re-reads | Underestimates bytes |
| Activations read and written once per operator | Fusion saves trips; unfused kernels add them | Either way |
| Compute and data fully overlap (max, not sum) | Bubbles and synchronization | Underestimates time |
| 100% MAC utilization | **B=8 decode on a 256×256 array uses ~8 of 256 columns, about 3%** | Compute time very optimistic (decode is memory-bound anyway) |
| Bus bit order = row-major, 64-wide | Set by the kernel's tile loading order | Changes α and M, so link energy |

The kernel decides **how many bytes move** and **in what order the bits cross the wires**. Options, from least to most effort:
1. Sensitivity knobs: re-read multiplier, utilization, overlap fraction.
2. An explicit tiling/dataflow model per operator (Timeloop/MAESTRO style).
3. Real profiled kernel traces via `from_cuda_graph_json`.

---

## 8. Experiments and fairness

**FO4 is a calibration, not a baseline.** The comparisons:

| Comparison | Held equal | Varies | Code |
|---|---|---|---|
| Iso-capacity | SRAM MB and MAC count | Packaging | `build_tile(iso_mode="iso_capacity")` |
| Iso-footprint | Package area | 2D splits area; 3D stacks (~2× silicon) | `build_iso_die_tile(iso_scope="footprint")` |
| Iso-silicon | Total silicon area | Packaging only (cost-fair) | `iso_scope="silicon_area"` |
| Iso-bandwidth | Target bandwidth | Lowest link voltage that meets it | `iso_mode="iso_bandwidth"` |
| Pareto sweep | Model, thermal cap, latency target | 3 packages × 3 core V × 5 link V × pitch × 4 logic/SRAM splits × batch | `solve_pareto_accelerators` |
| Prior-art baselines | — | Fixed-bandwidth roofline (GenZ-style), Horowitz table | `baselines/` |

**Known confound:** the DRAM tier changes with packaging (3D DRAM for 3D, HBM for 2.5D), so packaging and memory technology are mixed together. A clean matrix holds model, batch, context, **total memory capacity and the same DRAM tier for every package**, and thermal cap fixed. Vary only packaging under both iso-footprint and iso-silicon, then vary the DRAM tier as a separate experiment.

**PPA coverage:**

| | Covered | Not covered |
|---|---|---|
| Power | Energy/token by component; W/mm² vs air/liquid | Clock tree, power delivery (IR drop), idle leakage |
| Performance | tok/s, time per token, lane delay/rate, bandwidth | Timing closure, real utilization, network contention, latency tails |
| Area | Logic/SRAM area, footprint, silicon area, pitch floor, lanes | Routing congestion, real cell layouts, bond yield/repair, cost |

---

## 9. Concerns and questions Abiral raised (answer these clearly in any write-up)

1. "Where exactly are analytical models used vs SPICE?" → section 5. **Make this explicit in the report.**
2. "What determines 16 MB / 256×256? How does this relate to a GPU or TPU?" → section 6. Arbitrary today; calibrate to a real chip (task T6).
3. "The compiler and architecture seem arbitrary; how does this map to real hardware?" → sections 6–7.
4. "Are the Miller factor and capacitances from a real Cadence layout? Is the layout optimal?" → no (section 5). Plan in task T5.
5. "What iso-memory experiment stack are we using? FO4 is a naive comparison." → section 8. Fix the DRAM-tier confound (task T7).
6. "What parts of PPA do we explore?" → section 8.
7. "How do kernels change the result?" → section 7 (task T8).
8. "Isn't the FP32 per-tensor scale fundamental for NVFP4?" → **Yes, for bit statistics.** Without it, block scales fall below FP8 E4M3's smallest normal value and get clipped, which distorts α and M. It doesn't change byte counts (4 bytes per tensor). Fixed (fix A).
9. "How do 65,536 weights represent the whole model?" → section 3, L1→L2; task T4.
10. "How would we model TPU v6 with its vector units, and generalize to GPUs without scope spiralling?" → section 6.

---

## 10. What was done this session

| ID | Change | Commit | Test |
|---|---|---|---|
| G | `from_hf_config`: lowers HF `config.json` (Llama/Mistral/Qwen2/Qwen3 dense; Qwen2-MoE/Qwen3-MoE/Mixtral/OLMoE) to operators; `scripts/fetch_hf_slice.py`; `scripts/walkthrough_hf_to_spice.py` (asserted hand derivations) | 10eff1d | `tests/test_hf_config.py` |
| A + B | NVFP4 **two-level scaling** (FP32 per-tensor + E4M3 block scales) in the synthetic sampler and real quantizer. `bus_activity_from_bits`, `measure_checkpoint_bus_activity`, and `evaluate_model_on_tile(..., bus_stats={...})` to feed real-weight statistics into the roofline | e017e66 | `tests/test_bit_stats_fixes.py` |
| C | Qwen4: explicit parameter total (34.06 B); `qwen4_lm_head` op; `qwen4_L*_qsa_indexer` op (sparse indexer scores all S cached keys) | 042d35e | `tests/test_silicon_and_models.py` |
| D | ngram/embed ops use their own footprint (20.5 GB only as default); `ModelSummary.num_experts`; MoE weight bytes rescale with batch in custom graphs | 297564e | `tests/test_custom_graph_fixes.py` |
| E | torch.fx: weights only for Linear / `get_attr` / parameter operands; QKᵀ-style matmuls move activation bytes only; elementwise ops = 0 MACs | c68095b | `tests/test_cli_and_adapters.py` |
| F | `export_spectre_scs` now emits the real ngspice transistor netlist (PDK include, corner, temperature, placeholder device names, `.meas`). All decks regenerated, plus `fo4_calibration.scs`, `zhang98_pd_2d_500um.scs`; `scripts/export_cadence_decks.py`. **Not yet run in Spectre**: set the PDK path and device names | 050da67 | `tests/test_spectre_decks.py` (same body in ngspice matches the original within 1%) |
| Docs | README guardrails updated; walkthrough step 6 uses real-tensor statistics | 5f2a2a6 | — |

Suite: 32 tests, all pass; the walkthrough passes all hand checks.

**Headline Qwen4 numbers after the fixes** (B=8, S=4096, 3D-stacked DRAM). They drop because of the added `lm_head` and indexer traffic. The 3D-over-slab ratio is unchanged at ~2.04×.

| Package | tok/J before → after | tok/s before → after |
|---|---|---|
| 2D slab | 84 → 77.7 | 3,011 → 2,810 |
| 2D checkerboard | 120 → 111.2 | 9,076 → 8,472 |
| 3D | 172 → 158.7 | 20,171 → 18,716 (1.16 W/mm²) |

Findings from the fixes so far:
- Real weights give a 2D Miller factor of **1.05**, against **1.25** from the synthetic Gaussian stand-in: synthetic data overstated 2D crosstalk. Headline tok/J moved less than 1%.
- Qwen4 with fix C: 172 operators, 34.06 B params total, 2.85 B active per token, 5.62 GB per step at B=8.

---

## 11. Known gaps and assumptions (state them openly)

1. SPICE checks the equations but doesn't drive them; constants are partly hand-set. Equations are 5–13% low.
2. No Cadence layout yet: capacitances and pitch floor are estimates. Spectre decks are now real netlists but have not been run with the PDK.
3. The default roofline still uses **synthetic** bit statistics unless `bus_stats` is passed. Real Qwen3 weights give 2D Miller 1.05 vs synthetic 1.25; tok/J moves <1%.
4. Bit statistics come from one tensor slice; not stratified across layers, projections, experts, KV or activations.
5. Ideal-kernel assumptions (section 7), including ~3% real MAC utilization at small batch.
6. Single-level tile; no vector unit; no multi-level memory hierarchy.
7. DRAM tier is tied to packaging in the comparisons (confound).
8. No Monte Carlo variation, only corners (StrongARM offset is the one mismatch term).
9. 16 MB / 256×256 are choices; no real-chip calibration.
10. DRAM spill re-streams every touched weight every step (fine for decode; state it).
11. The per-tensor NVFP4 scale is computed from the *slice* maximum, not the whole tensor's (`tensor_amax=` can override).

---

## 12. Prioritized task list (with acceptance criteria)

**T1. Regenerate results after fixes A–F (all landed).** Re-run `reproduce_all.py` (needs `pip install matplotlib`) and record which headline numbers changed in `results/CHANGES.md`.

**T2. Fit the analytical constants to SPICE automatically.**
- A script sweeps 2D length (0.25–10 mm, M4/M6/M8), 3D pitch (1.5–40 µm), supply voltage and the 3 corners in ngspice, then fits the hand-set constants (receiver fixed costs, short-circuit factor, delay multipliers) by least squares.
- **Done when:** the fitted model is within ±5% of SPICE on held-out points, with per-corner error bars stored in JSON, and the roofline reads the fitted constants.

**T3. Real-weight statistics by default.**
- Use `measure_checkpoint_bus_activity` per operator category in the roofline when the checkpoint is cached; keep synthetic data as an explicit fallback with a warning.
- **Done when:** headline runs print which source they used.

**T4. Stratified bit statistics.**
- Sample early/middle/late layers × q/k/v/o × gate/up/down × ~8 experts. Add KV-cache and activation traffic captured from a real forward pass (a small model on CPU is fine).
- **Done when:** convergence plots of α and energy per bit vs sample size, plus the spread across layers, are reported. Optionally stream a whole small model once as a check (Della CPU job script exists).

**T5. Cadence layout loop.**
- Virtuoso: an I/O cell (driver + flip-flop + receiver) and a 3×3 / 8×8 bond pad grid at 2–10 µm pitch; DRC/LVS clean; Quantus extraction.
- Replace `hybrid_bond_parasitics` and the p* estimates with extracted values (store **summaries only**, never raw PDK files).
- Then **optimize bit-to-pad assignment** over the extracted C_T using real-weight correlations.
- **Done when:** extracted vs assumed capacitances are tabulated, with the energy change and the gain from the optimized mapping.

**T6. Real-chip calibration.**
- Configure the tile as TPU v1 from published numbers and compare energy and throughput with what's reported.
- **Done when:** we report % error and use it as the anchor for relative claims.

**T7. Clean iso-memory experiment matrix.**
- Same DRAM tier across packages; iso-footprint and iso-silicon; DRAM tier varied separately.
- **Done when:** one figure and one table replace the confounded comparison.

**T8. Kernel sensitivity, then a tiling model.**
- Add utilization, re-read and overlap knobs and show sensitivity.
- Then a simple per-operator tiling model (weight-stationary systolic) that gives bytes per level, utilization, and the beat order on the wires (feeding packing in L2).

**T9. Generalized hardware description (section 6).**
- Compute units + memory levels + links, roofline per level, plus a vector-op category for the VPU (softmax, norm, activation, dequantize).
- Instantiate TPU v6e-like and H100-like configs from public specs, labelled approximate.
- Consider plugging into Timeloop/Accelergy as an interconnect plug-in.
- **Gate:** do this only after T2, T6 and T7.

**T10. Report rewrite.** Plain English, the 7-level stack figure, section 5's table of where numbers come from, and the honest gaps list.

---

## 13. Questions to settle with Prof. Verma

1. SRAM array energy is our scope boundary (a 0.065 pJ/b constant). In 3D, the SRAM read plus SRAM-internal routing (~92 fJ/b) is ~24× the bond (3.9 fJ/b). Should the project take on in-memory or near-memory compute as the "next lever," or keep SRAM as a swept constant?
2. Which claims may we make from 45 nm? Proposed: ratios and crossovers, not absolute numbers.
3. Which comparison is the headline: iso-footprint, iso-silicon, or iso-cost?
4. Is corner analysis enough, or do we need Monte Carlo for receiver offset?
5. Which real chip should we calibrate against (TPU v1 is the best-documented)?
6. Is generalizing to TPU v6 / GPUs in scope for the course, or future work?

---

## 14. Glossary

- **α (alpha):** fraction of cycles a wire goes 0→1. Random data = 0.25.
- **Miller factor M:** multiplier on neighbour coupling capacitance. 0 if a neighbour switches the same way, 1 if it's still, 2 if it switches opposite.
- **C_T matrix:** capacitance matrix of a group of wires or pads; gives exact switching energy for any bit pattern.
- **FO4:** delay of an inverter driving 4 copies of itself; the standard speed unit for a technology.
- **Elmore delay:** first-order RC delay estimate (0.69·R·C per stage).
- **Bakoglu repeaters:** optimally spaced and sized inverters that make long-wire delay linear in length.
- **Logical effort:** method for sizing a chain of gates to drive a big load fast.
- **Hybrid bond:** direct copper-to-copper die-to-die connection at µm pitch (3D stacking).
- **Microbump / interposer:** larger solder bumps on a silicon carrier connecting dies side by side (2.5D).
- **p\* (pitch floor):** the smallest useful bond pitch, set by the area of the I/O circuit under each bond.
- **NVFP4:** NVIDIA's 4-bit float format with an FP8 scale per 16 values and an FP32 scale per tensor.
- **Roofline:** time = max(compute time, data-movement time).
- **Spill:** data that doesn't fit in on-chip SRAM and must come from external DRAM.
- **PVT corners:** process (fast/typical/slow transistors), voltage, temperature.
