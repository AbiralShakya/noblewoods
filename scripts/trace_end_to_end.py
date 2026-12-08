"""End-to-end trace: one workload (Qwen4-35B-A3B, NVFP4, B=8, S=4096) from model
architecture down to the single-bit circuit we simulate, then back up to tokens/s & tokens/J.

Run:  python3 scripts/trace_end_to_end.py   (Stage 5 needs ngspice on PATH; skipped otherwise)
"""
import math, shutil, sys, warnings
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workloads.models import build_qwen4_35b_a3b, _expected_unique_experts
from workloads.weight_stats import measure_bus_activity
from arch.tile import build_tile, get_external_memory_spec
from silicon.analytical import eval_3d_bond_analytical, eval_2d_wire_analytical
from workloads.roofline_bridge import evaluate_model_on_tile

B, S, PREC, TIER = 8, 4096, "nvfp4", "dram_3d_stacked"
bar = lambda t: print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")

bar("STAGE 1  Model architecture -> operator graph   (workloads/models.py)")
m = build_qwen4_35b_a3b(batch_size=B, seq_len=S, weight_precision=PREC)
print(f"{m.name}: {m.physical_params_b:.1f}B physical params, {m.active_params_per_visit_b:.2f}B active/token, "
      f"{len(m.operators)} operators")
print(f"E[unique experts loaded per layer | B={B}] = {_expected_unique_experts(256, 8, B):.1f} of 256")
cat = defaultdict(lambda: [0.0, 0.0, 0])
for op in m.operators:
    c = cat[op.category]; c[0] += op.macs; c[1] += op.total_bytes; c[2] += 1
print(f"{'category':<18}{'#ops':>5}{'GMACs':>10}{'MB moved':>11}{'FLOP/B':>9}")
for k, (macs, by, n) in cat.items():
    print(f"{k:<18}{n:>5}{macs/1e9:>10.2f}{by/1e6:>11.1f}{2*macs/max(by,1):>9.1f}")
print(f"{'TOTAL':<18}{len(m.operators):>5}{m.total_macs/1e9:>10.2f}{m.total_bytes/1e6:>11.1f}{m.overall_ai:>9.1f}")
ex = next(o for o in m.operators if o.name == "qwen4_L0_moe_ffn")
print(f"example op {ex.name}: macs={ex.macs:.3e}  weight_bytes={ex.weight_bytes:.3e}  precision={ex.precision}")

bar("STAGE 2  Precision -> bits on wires -> alpha_01, Miller M   (workloads/weight_stats.py)")
print(f"{'precision':<8}{'coding':<12}{'alpha_01':>9}{'M_1D(2D wire)':>15}{'M_2D(3D bond)':>15}")
for p in ("nvfp4", "mxfp8", "int8", "bf16"):
    for bi in (False, True):
        st = measure_bus_activity(p, use_bus_invert=bi)
        print(f"{p:<8}{st.coding:<12}{st.alpha_01:>9.3f}{st.miller_1d_bus:>15.3f}{st.miller_2d_bond_grid:>15.3f}")
st = measure_bus_activity(PREC)
print(f"-> random-data assumption is alpha=0.250, M=1.000; {PREC} actually gives "
      f"alpha={st.alpha_01:.3f}, M_2D={st.miller_2d_bond_grid:.3f}")

bar("STAGE 3  Floorplan / packaging -> wire length, lanes, bandwidth   (arch/tile.py)")
tiles = {
    "2D slab (M8)":          build_tile("2d_planar", external_memory=TIER),
    "2D 4x4 checkerboard":   build_tile("2d_planar", layout_pattern="clustered_checkerboard", external_memory=TIER),
    "2.5D interposer":       build_tile("25d_interposer", external_memory=TIER),
    "3D hybrid bond 4um":    build_tile("3d_hybrid", bond_pitch_um=4.0, external_memory=TIER),
}
t0 = tiles["3D hybrid bond 4um"]
print(f"logic {t0.logic_area_mm2:.1f} mm2 ({t0.mac_array_dim}x{t0.mac_array_dim} MACs @ {t0.f_core_ghz:.2f} GHz "
      f"-> {t0.peak_tops_fp8:.1f} TOPS FP8 / {t0.peak_tops_fp4:.1f} FP4), SRAM {t0.sram_mb:.0f} MB = {t0.sram_area_mm2:.1f} mm2")
print(f"{'package':<22}{'L / pitch (um)':>15}{'lanes':>9}{'BW TB/s':>9}{'footprint mm2':>14}")
for n, t in tiles.items():
    lp = t.bond_pitch_eff_um if t.topology == "3d_hybrid" else t.wire_len_2d_um
    print(f"{n:<22}{lp:>15.1f}{t.n_lanes:>9}{t.bandwidth_tbps:>9.2f}{t.footprint_mm2:>14.1f}")
ext = get_external_memory_spec(TIER)
print(f"spill tier {TIER}: {ext.bandwidth_tbps} TB/s, {ext.e_total_pj_per_bit:.2f} pJ/b, {ext.capacity_gb} GB")
print(f"model footprint ~{m.physical_params_b*0.5625:.1f} GB weights + 20.5 GB Engram  >>  {t0.sram_mb:.0f} MB SRAM -> must spill")

bar("STAGE 4  Link equations -> one lane's delay, energy, pitch floor   (silicon/analytical.py)")
for n, t in tiles.items():
    lp = t.link_point
    print(f"{n:<22} t_d={lp.delay_ps:7.1f} ps  rate={lp.max_rate_gbps:5.2f} Gb/s  "
          f"E_link={lp.e_total_pj*1e3:7.1f} fJ/b (wire {lp.e_wire_or_bond_pj*1e3:6.1f} + drv/rx {lp.e_drv_rx_pj*1e3:5.1f} "
          f"+ leak {lp.e_leak_pj*1e3:4.2f})  reps={lp.n_repeaters}  p*={math.sqrt(lp.io_area_um2):.2f} um")
print(f"3D tile per-bit stack: SRAM array {t0.e_sram_array_pj_per_bit*1e3:.1f} fJ + subbank/overhang redist "
      f"{t0.e_redist_pj_per_bit*1e3:.1f} fJ + bond {t0.e_link_pj_per_bit*1e3:.1f} fJ")

bar("STAGE 5  What is actually simulated: ONE bit-lane in SPICE   (silicon/spice_runner.py)")
if shutil.which("ngspice"):
    from silicon.spice_runner import measure_fo4, simulate_3d_bond, simulate_2d_wire
    fo4 = measure_fo4()
    print(f"FO4 calibration (BSIM4 45nm PTM, TT_27C): {fo4['fo4_ps']:.2f} ps")
    for name, sp, an in [
        ("3D bond 4um, 3x3 grid", simulate_3d_bond(4.0), eval_3d_bond_analytical(4.0)),
        ("2D M6 wire 2000um", simulate_2d_wire(2000.0, layer_name="M6"), eval_2d_wire_analytical(2000.0, layer_name="M6")),
    ]:
        print(f"{name:<24} SPICE: {sp.delay_ps:7.1f} ps, {sp.e_random_bit_pj*1e3:7.1f} fJ/b   |   "
              f"analytical: {an.delay_ps:7.1f} ps, {an.e_total_pj*1e3:7.1f} fJ/b")
else:
    print("ngspice not found: skipping (install ngspice to run this stage)")

bar("STAGE 6  Roll back up: per-op roofline -> tokens/s, tokens/J, W/mm2   (workloads/roofline_bridge.py)")
print(f"{'package':<22}{'step ms':>8}{'math':>7}{'wire':>7}{'ext':>7}{'tok/s':>9}{'tok/J':>8}"
      f"{'mJ':>8}{'%MAC':>6}{'%ext':>6}{'W/mm2':>7}{'air?':>6}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for n, t in tiles.items():
        r = evaluate_model_on_tile(m, t, batch_size=B, seq_len=S, memory_tier=TIER)
        print(f"{n:<22}{r.latency_ms_per_step:>8.3f}{r.t_math_ms:>7.3f}{r.t_wire_ms:>7.3f}{r.t_ext_mem_ms:>7.3f}"
              f"{r.tokens_per_sec:>9.0f}{r.tokens_per_joule:>8.0f}{r.energy_mj_per_step:>8.2f}"
              f"{100*r.e_mac_mj/r.energy_mj_per_step:>6.1f}{100*r.e_ext_mem_mj/r.energy_mj_per_step:>6.1f}"
              f"{r.power_density_w_mm2:>7.2f}{'yes' if r.power_density_w_mm2 <= 0.85 else 'NO':>6}")
r = evaluate_model_on_tile(m, t0, batch_size=B, seq_len=S, memory_tier=TIER)
print("\n3D energy breakdown (mJ/step): " + ", ".join(f"{k}={getattr(r, k):.3f}" for k in
      ("e_mac_mj", "e_sram_array_mj", "e_redist_mj", "e_link_wire_or_bond_mj", "e_link_drv_rx_mj", "e_link_leak_mj", "e_ext_mem_mj")))
