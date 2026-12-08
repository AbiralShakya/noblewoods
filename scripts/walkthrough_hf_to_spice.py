"""Walkthrough: a HuggingFace model, from its files on the Hub down to one SPICE-simulated bit-lane.

Every step prints (a) the hand derivation from first principles and (b) what the code returns,
and asserts they agree, so the numbers you write on the board are the numbers the tool uses.

    python3 scripts/fetch_hf_slice.py Qwen/Qwen3-30B-A3B --layers 0 \
        --proj q_proj model.layers.0.mlp.experts.0.gate_proj.weight
    python3 scripts/walkthrough_hf_to_spice.py

Example: Qwen3-30B-A3B (public MoE, same shape of problem as Qwen4), NVFP4, decode, B=8, S=4096,
3D hybrid-bond tile, spilling to 3D-stacked DRAM.
"""
import json, math, os, shutil, struct, sys, warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arch.tile import build_tile, get_external_memory_spec
from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical, r_eff_at_vdd
from silicon.tech_45nm import METAL_LAYERS_45NM, Tech45nm, hybrid_bond_parasitics
from workloads.models import _bytes_per_param, _expected_unique_experts, from_hf_config
from workloads.roofline_bridge import _cached_bus_activity, evaluate_model_on_tile
from workloads.weight_stats import (
    _load_checkpoint_2d_slice, build_1d_ct_matrix, compute_ct_transition_energy,
    evaluate_real_checkpoint_ct, measure_checkpoint_bus_activity, quantize_tensor_to_bits,
)

REPO, B, S, PREC, TIER = "Qwen/Qwen3-30B-A3B", 8, 4096, "nvfp4", "dram_3d_stacked"
T = Tech45nm()


def step(n, title):
    print(f"\n{'#' * 88}\n# STEP {n}: {title}\n{'#' * 88}")


def check(label, hand, code, rtol=1e-6):
    ok = math.isclose(hand, code, rel_tol=rtol, abs_tol=1e-12)
    print(f"  {label:<44} hand = {hand:>14.6g}   code = {code:>14.6g}   {'OK' if ok else 'MISMATCH'}")
    assert ok, label


hub = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
snap = hub / f"models--{REPO.replace('/', '--')}" / "snapshots" / "range-slice"
if not (snap / "config.json").is_file():
    sys.exit(f"run scripts/fetch_hf_slice.py {REPO} first (see module docstring)")

# ---------------------------------------------------------------------------------------------
step(0, "What a HuggingFace model IS: config.json (architecture) + *.safetensors (weights)")
cfg = json.loads((snap / "config.json").read_text())
used = ["model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "num_experts", "num_experts_per_tok", "moe_intermediate_size", "vocab_size",
        "tie_word_embeddings", "sliding_window"]
for k in used:
    print(f"  config.{k:<24} = {cfg.get(k)}")
sf = snap / "model.safetensors"
with sf.open("rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
print(f"  safetensors layout: [8-byte header length][JSON header][raw tensor bytes]; header = {n} B")
for k, v in hdr.items():
    print(f"    {k}: dtype={v['dtype']} shape={v['shape']} bytes {v['data_offsets']}")
print("  -> config.json drives STEP 1 (operator graph); safetensors drives STEP 2 (bits on wires).")

# ---------------------------------------------------------------------------------------------
step(1, "config.json -> operator graph   [workloads/models.py: from_hf_config]")
m = from_hf_config(cfg, batch_size=B, seq_len=S, weight_precision=PREC)
d, L, nq, nkv, hd = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
E, k, dff, V = cfg["num_experts"], cfg["num_experts_per_tok"], cfg["moe_intermediate_size"], cfg["vocab_size"]
bpp = _bytes_per_param(PREC)
print(f"  {len(m.operators)} operators = {L} layers x 4 (attn_proj, attn_kv, router, moe_ffn) + lm_head")
print(f"  bytes/param: NVFP4 = (16 x 4 bit + 8-bit E4M3 scale) / 16 / 8 = {bpp} B")
ops = {o.name: o for o in m.operators}

o = ops["L0_attn_proj"]
attn = d * hd * (nq + 2 * nkv) + nq * hd * d
print(f"\n  L0_attn_proj: params = d*hd*(nq+2nkv) + nq*hd*d = {d}*{hd}*({nq}+2*{nkv}) + {nq}*{hd}*{d} = {attn:,}")
check("MACs = B * params", B * attn, o.macs)
check("weight_bytes = params * 0.5625 (NOT x B)", attn * bpp, o.weight_bytes)

o = ops["L0_attn_kv"]
print(f"\n  L0_attn_kv: KV cache read for S={S} tokens, BF16")
check("state_bytes = B*2(K,V)*nkv*hd*S*2B", B * 2 * nkv * hd * S * 2.0, o.state_bytes)
check("MACs = B*2(QK,PV)*nq*hd*S", B * 2 * nq * hd * S, o.macs)

o = ops["L0_moe_ffn"]
one = 3 * d * dff
u = E * (1 - (1 - k / E) ** (1 + (B - 1) * 0.85))
print(f"\n  L0_moe_ffn: one expert = 3*d*dff = 3*{d}*{dff} = {one:,} params")
print(f"    unique experts touched by B={B} tokens: {E}*[1-(1-{k}/{E})^(1+{B-1}*0.85)] = {u:.2f} of {E}")
check("MACs = B*k*one_expert", B * k * one, o.macs)
check("weight_bytes = E[U]*one_expert*0.5625", u * one * bpp, o.weight_bytes)
check("E[U] from code", u, _expected_unique_experts(E, k, B))

o = ops["lm_head"]
check("lm_head weight_bytes = d*V*0.5625", d * V * bpp, o.weight_bytes)
print(f"\n  model: {m.physical_params_b:.2f}B params total (HF card: 30.5B), {m.active_params_per_visit_b:.2f}B active (card: 3.3B)")
print(f"  step totals: {m.total_macs / 1e9:.2f} GMAC, {m.total_bytes / 1e6:.0f} MB moved, AI = {m.overall_ai:.2f} FLOP/B")
by = {}
for x in m.operators:
    by.setdefault(x.category, [0.0, 0.0])
    by[x.category][0] += x.macs
    by[x.category][1] += x.total_bytes
for c, (mc, bt) in by.items():
    print(f"    {c:<18} {mc / 1e9:8.2f} GMAC {bt / 1e6:9.1f} MB   AI {2 * mc / bt:6.1f}")

# ---------------------------------------------------------------------------------------------
step(2, "safetensors -> quantized bits -> bus beats -> C_T energy, alpha, Miller   [weight_stats.py]")
w2d, src = _load_checkpoint_2d_slice(REPO.split("/")[1], 0, "q_proj", max_weights=65536)
print(f"  loaded {src}: slice {w2d.shape}, BF16 -> float64")
blk = w2d.reshape(-1)[:16]
amax = np.abs(blk).max()
print(f"  first NVFP4 block (16 real weights): {np.array2string(blk, precision=4, max_line_width=200)}")
print(f"    amax = {amax:.5f}; scale = amax/6 = {amax / 6:.6f} -> rounded to nearest FP8 E4M3 value")
bits, _ = quantize_tensor_to_bits(blk, "nvfp4")
nib = bits @ (1 << np.arange(4))
print(f"    18 nibbles on the wire (16 E2M1 sign|mag codes + 2 scale nibbles): {nib.tolist()}")
print(f"    = 18 x 4 bit = 72 bits for 16 weights -> 4.5 bit/weight = 0.5625 B/param (STEP 1's bpp)")

print("\n  Lecture 13 matrix on a 3-wire toy bus (C_L = 1 fF to ground, C_I = 0.5 fF between neighbours):")
ct = build_1d_ct_matrix(3, 1.0, 0.5)
print("    C_T =\n" + "\n".join("      " + str(r) for r in ct.tolist()))
for vo, vn, note in [([0, 0, 0], [1, 1, 1], "all rise together (no Miller)"),
                     ([0, 1, 0], [1, 0, 1], "middle falls while neighbours rise (2x Miller)")]:
    vo_, vn_ = np.array(vo, float), np.array(vn, float)
    hand = float(vn_ @ ct @ (vn_ - vo_))
    check(f"E {vo}->{vn} [{note}] fJ", hand, float(compute_ct_transition_energy(vo_, vn_, ct)))

print("\n  Real stream: 65,536 weights of L0 q_proj, packed 16 nibbles per 64-wire beat over 4 um hybrid bonds")
rows = []
for pack, code in [("word_contiguous", "raw"), ("word_contiguous", "bus_invert"),
                   ("col_major_bitplane", "raw"), ("col_major_bitplane", "bus_invert")]:
    r = evaluate_real_checkpoint_ct(REPO.split("/")[1], "q_proj", PREC, "2d_hb_4um", pack, code)
    rows.append(r)
    print(f"    {pack:<19} {code:<11} alpha={r['alpha_01']:.3f}  E_CT={r['e_ct_ff_per_bit']:.3f} fF/bit"
          f"  coupling x{r['coupling_multiplier']:.3f}  vs raw {r['reduction_vs_word_contiguous_raw_pct']:+6.2f}%"
          f"  real={r['used_real_checkpoint']}")
syn = _cached_bus_activity(PREC, False)
real_stats = measure_checkpoint_bus_activity(REPO.split("/")[1], PREC, proj_kinds=("q_proj",))
print(f"  Roofline default: synthetic Gaussian stats alpha={syn.alpha_01:.3f}, M_1D={syn.miller_1d_bus:.3f}, "
      f"M_2D={syn.miller_2d_bond_grid:.3f}")
print(f"  Measured on the real tensor:            alpha={real_stats.alpha_01:.3f}, M_1D={real_stats.miller_1d_bus:.3f}, "
      f"M_2D={real_stats.miller_2d_bond_grid:.3f}  -> passed to STEP 6 via bus_stats=")

# ---------------------------------------------------------------------------------------------
step(3, "Floorplan -> areas, wire length, lane count, bandwidth   [arch/tile.py: build_tile]")
t3 = build_tile("3d_hybrid", bond_pitch_um=4.0, external_memory=TIER)
t2 = build_tile("2d_planar", external_memory=TIER)
n_mac = 256 * 256
check("logic mm2 = 65536 MACs * 1150 um2 * 1.35 /1e6", n_mac * 1150 * 1.35 / 1e6, t3.logic_area_mm2)
sram_bits = 16 * 8 * 1024 * 1024
check("SRAM mm2 = 16MB * 8 * 2^20 bit * 0.65 um2 /1e6", sram_bits * 0.65 / 1e6, t3.sram_area_mm2)
f_ghz = min(1.8, 1000 / (26 * 13.0))
check("f_core GHz = min(1.8, 1/(26 FO4))", f_ghz, t3.f_core_ghz)
check("peak FP4 TOPS = 2 ops * 2 (FP4 packing) * N^2 * f", 2 * 2 * n_mac * f_ghz / 1e3, t3.peak_tops_fp4)
ls, ss = math.sqrt(t3.logic_area_mm2) * 1e3, math.sqrt(t3.sram_area_mm2) * 1e3
print(f"\n  2D slab: logic side {ls:.0f} um, SRAM side {ss:.0f} um, side by side")
check("L_2D um = 0.5*(logic_side + sram_side)", 0.5 * (ls + ss), t2.wire_len_2d_um)
lanes2 = (int(2.0 * ls * 0.35 / METAL_LAYERS_45NM["M8"].pitch_um) // 64) * 64
check("lanes_2D = 2 edges*side*35% routable / M8 pitch", lanes2, t2.n_lanes)
check("BW_2D TB/s = lanes * min(lane Gb/s, f) / 8000", lanes2 * min(t2.link_point.max_rate_gbps, f_ghz) / 8000, t2.bandwidth_tbps)
print("\n  3D hybrid bond: SRAM die face-to-face on logic die")
raw = int(min(t3.logic_area_mm2, t3.sram_area_mm2) * 1e6 * 0.25 / 4.0 ** 2)
print(f"    bonds that fit = overlap * 25% fill / pitch^2 = {raw:,}; SRAM subbank port cap = 256*2048 = 524,288")
check("lanes_3D = min(fit, port cap)", (min(raw, 524288) // 64) * 64, t3.n_lanes)
check("BW_3D TB/s", t3.n_lanes * f_ghz / 8000, t3.bandwidth_tbps)
ext = get_external_memory_spec(TIER)
print(f"\n  Spill tier {TIER}: {ext.bandwidth_tbps} TB/s, {ext.e_total_pj_per_bit:.3f} pJ/b "
      f"(I/O {ext.e_io_pj_per_bit:.3f} + DRAM array {ext.e_array_pj_per_bit})")
print(f"  {m.physical_params_b:.1f}B params x 0.5625 B = {m.physical_params_b * 0.5625:.1f} GB  vs  16 MB SRAM -> most bytes spill")

# ---------------------------------------------------------------------------------------------
step(4, "One bit-lane, closed form   [silicon/analytical.py]")
bond = hybrid_bond_parasitics(4.0)
m6 = METAL_LAYERS_45NM["M6"]
c_stub = m6.c_total_ff_per_um * bond.stub_len_um
print(f"  3D bond @ 4 um: C_self = 1.1+0.18p = {bond.c_self_ff:.3f} fF, C_ax = 0.35+0.9/p = {bond.c_coup_axial_ff:.3f} fF,"
      f" C_diag = C_ax/4 = {bond.c_coup_diag_ff:.4f} fF, stub {bond.stub_len_um} um M6 = {c_stub:.3f} fF")
c_eff = bond.c_self_ff + 1.0 * (4 * bond.c_coup_axial_ff + 4 * bond.c_coup_diag_ff) + c_stub
lp3 = eval_3d_bond_analytical(4.0)
print(f"    C_eff = C_self + M*(4C_ax + 4C_diag) + C_stub = {c_eff:.3f} fF (M=1)")
check("E_bond pJ = alpha * C_eff * Vdd^2 (alpha=0.25)", 0.25 * c_eff * 1e-3, lp3.e_wire_or_bond_pj)
print(f"    + driver/receiver {lp3.e_drv_rx_pj * 1e3:.2f} fJ + leak {lp3.e_leak_pj * 1e3:.3f} fJ "
      f"= {lp3.e_total_pj * 1e3:.2f} fJ/bit, delay {lp3.delay_ps:.1f} ps, p* = sqrt(A_IO) = {math.sqrt(lp3.io_area_um2):.2f} um")

m8 = METAL_LAYERS_45NM["M8"]
r_w, c_w = m8.r_ohm_per_um, m8.c_gnd_ff_per_um + 2 * m8.c_coup_each_ff_per_um
r_inv, c_in = r_eff_at_vdd(T, 1.0), T.c_in_1x_ff
l_opt = math.sqrt(2 * r_inv * c_in * (1 + T.gamma_par) / (r_w * c_w))
k_opt = math.sqrt(r_inv * c_w / (r_w * c_in))
L2 = t2.wire_len_2d_um
lp2 = t2.link_point
print(f"\n  2D slab, M8 wire L = {L2:.0f} um: r_w = {r_w} ohm/um, c_w = c_g + 2c_c = {c_w:.3f} fF/um, R_inv = {r_inv:.0f} ohm")
print(f"    Bakoglu: l_opt = sqrt(2 R C_in (1+gamma)/(r_w c_w)) = {l_opt:.0f} um, k_opt = sqrt(R c_w/(r_w C_in)) = {k_opt:.0f}x")
print(f"    unrepeated Elmore 0.38 r c L^2 = {0.38 * r_w * c_w * L2 ** 2 * 1e-3:.0f} ps  vs  repeated {lp2.delay_ps:.0f} ps")
check("repeaters = round(L / l_opt)", round(L2 / l_opt), lp2.n_repeaters)
check("E_wire pJ = alpha * c_w * L * Vdd^2", 0.25 * c_w * L2 * 1e-3, lp2.e_wire_or_bond_pj)
print(f"    total {lp2.e_total_pj * 1e3:.0f} fJ/bit  ->  3D is {lp2.e_total_pj / lp3.e_total_pj:.0f}x cheaper per bit")

# ---------------------------------------------------------------------------------------------
step(5, "What is SIMULATED: one bit-lane netlist in ngspice (BSIM4 45 nm)   [spice_gen.py / spice_runner.py]")
if shutil.which("ngspice"):
    from silicon.spice_gen import gen_3d_bond_grid_cir
    from silicon.spice_runner import measure_fo4, simulate_3d_bond
    cir = gen_3d_bond_grid_cir(4.0)
    body = [ln for ln in cir.splitlines() if ln[:1] in ("X", "R", "C", "V", "*") or ln.startswith("meas") or ln.startswith(".tran")]
    print("  netlist (model cards omitted):")
    print("\n".join("    " + ln for ln in body))
    fo4 = measure_fo4()
    sp = simulate_3d_bond(4.0)
    print(f"\n  FO4 calibration = {fo4['fo4_ps']:.2f} ps (this sets R_inv = {T.r_inv_1x_ohm:.0f} ohm used in STEP 4)")
    print(f"  measured: delay = {sp.delay_ps:.1f} ps; E = |INTEG I(Vdd) dt| * Vdd over a 0->1->0 cycle = "
          f"{sp.e_cycle_010_pj * 1e3:.2f} fJ; random bit = 0.25x = {sp.e_random_bit_pj * 1e3:.2f} fJ")
    print(f"  analytical (STEP 4): {lp3.delay_ps:.1f} ps, {lp3.e_total_pj * 1e3:.2f} fJ  ->  "
          f"error {100 * (lp3.delay_ps / sp.delay_ps - 1):+.1f}% delay, {100 * (lp3.e_total_pj / sp.e_random_bit_pj - 1):+.1f}% energy")
else:
    print("  ngspice not on PATH; skipping")

# ---------------------------------------------------------------------------------------------
step(6, "Roll back up: every operator through the dual roofline   [roofline_bridge.py]")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    bs = {PREC: real_stats}
    r3 = evaluate_model_on_tile(m, t3, batch_size=B, seq_len=S, memory_tier=TIER, bus_stats=bs)
    r2 = evaluate_model_on_tile(m, t2, batch_size=B, seq_len=S, memory_tier=TIER, bus_stats=bs)
o = ops["L0_moe_ffn"]
sram = 16 * 1024 * 1024
pool = sum(x.full_weight_bytes for x in m.operators) + sum(
    (x.state_footprint_bytes or x.state_bytes) for x in m.operators if x.category not in ("ngram_lookup", "optimizer_update"))
fit = min(1.0, sram / pool)
ext_b = o.full_weight_bytes * (1 - fit)
st = real_stats
t_math = 2 * o.macs / (t3.peak_tops_fp4 * 1e12)
t_wire = o.total_bytes / (t3.bandwidth_tbps * 1e12)
t_ext = ext_b / (ext.bandwidth_tbps * 1e12)
print(f"  One op by hand, L0_moe_ffn on the 3D tile (SRAM holds {100 * fit:.3f}% of the {pool / 1e9:.1f} GB working set):")
print(f"    t_math = 2*MACs/peak   = {t_math * 1e6:8.3f} us")
print(f"    t_wire = bytes/BW_3D   = {t_wire * 1e6:8.3f} us")
print(f"    t_ext  = spill/BW_DRAM = {t_ext * 1e6:8.3f} us   -> op time = max = {max(t_math, t_wire, t_ext) * 1e6:.3f} us"
      f" ({['math', 'wire', 'DRAM'][int(np.argmax([t_math, t_wire, t_ext]))]}-bound)")
a = st.alpha_01 / 0.25
bits_moved = o.total_bytes * 8
e = {
    "MAC": o.macs * t3.e_mac_fp4_pj,
    "SRAM array": bits_moved * t3.e_sram_array_pj_per_bit * a,
    "subbank redist": bits_moved * t3.e_redist_pj_per_bit * a,
    "bond wire": bits_moved * t3.link_point.e_wire_or_bond_pj * a * (0.55 + 0.45 * st.miller_2d_bond_grid),
    "drv/rx": bits_moved * t3.link_point.e_drv_rx_pj * a,
    "DRAM spill": ext_b * 8 * (ext.e_io_pj_per_bit * a + ext.e_array_pj_per_bit),
}
tot = sum(e.values())
for kk, v in e.items():
    print(f"    E_{kk:<16} {v / 1e6:9.3f} uJ  ({100 * v / tot:5.1f}%)")
print(f"\n  Whole model, B={B}, S={S}, {TIER}:")
print(f"  {'tile':<14}{'ms/step':>9}{'math':>8}{'wire':>8}{'DRAM':>8}{'tok/s':>9}{'tok/J':>8}{'W/mm2':>8}{'%E DRAM':>9}")
for nm, r in [("2D slab", r2), ("3D hybrid", r3)]:
    print(f"  {nm:<14}{r.latency_ms_per_step:>9.3f}{r.t_math_ms:>8.3f}{r.t_wire_ms:>8.3f}{r.t_ext_mem_ms:>8.3f}"
          f"{r.tokens_per_sec:>9.0f}{r.tokens_per_joule:>8.1f}{r.power_density_w_mm2:>8.2f}"
          f"{100 * r.e_ext_mem_mj / r.energy_mj_per_step:>9.1f}")
print("\nAll hand derivations matched the code.")
