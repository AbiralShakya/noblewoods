"""Qwen4-35B-A3B, expert parallel, on 64 of our chips: a switched rack against an 8x8 and a 4x4x4 torus (docs/results/engine_fixes.md, section 10).

usage: python repro/torus_rack.py      seconds, from the stored rank steps of data/rack/arch_scale_steps.json; also prints the checks against measurements"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlsr import accuracy, arch_scale, rack, torus  # noqa: E402

STEPS = json.loads((ROOT / "data/rack/arch_scale_steps.json").read_text())
MODEL = str(ROOT / "examples/chips/qwen4_35b_a3b_config.json")
RACKS = [("switched, 41 switches for 72 (derived)", "nvl72", {}), ("switched, 18 (published)", "nvl72", {"switch_chips": "published"}),
         ("torus 8x8", "torus2d:8x8", {}), ("torus 4x4x4, copper", "torus3d:4x4x4", {}), ("torus 4x4x4, optical switches", "torus3d:4x4x4+ocs", {})]


def answer(hop_us=torus.HOP_US):
    one, rank = STEPS["qwen4"], STEPS["qwen4/ep64"]
    shape = rack.model_shape(MODEL, one.get("activation_format"))
    rows, saved = [], torus.HOP_US
    torus.HOP_US = hop_us
    try:
        for port in (1.0, 0.125):
            for name, topology, options in RACKS:
                with accuracy.scope(options):
                    r = arch_scale.scale(shape, one, 64, topology=topology, strategy="ep", algorithm="switch", port_fraction=port, latency="gb200", rank=rank)
                e, tokens = r["energy_j_per_step"], r["rack_tokens_per_step"]
                part = lambda *ends: sum(v for k, v in e.items() if k.endswith(ends)) / tokens
                rows.append({"rack": name, "port": port, "step_ms": r["step_s"] * 1e3, "comm_ms": r["comm_s"] * 1e3, "tokens_per_s": r["tokens_per_s"], "j_per_token": r["j_per_token"],
                             "chips": part("chips_compute_j", "chips_waiting_j"), "switches": part("_switch_j"), "moving": part("_link_j"), "idle_lanes": part("_lanes_idle_j")})
    finally:
        torus.HOP_US = saved
    return rows


def checks():
    """(what, ours, measured, unit)."""
    v5e, v4, trn = (torus.LINKS[k]["bytes_per_s"] for k in ("v5e", "v4", "trainium2"))
    gather = lambda size: 1e6 * (3 * torus.HOP_US * 1e-6 + torus._one_axis(size, 4, v5e, False, 2))
    out = [("TPU v5e all-gather, 34 MB, 4-chip mesh axis", gather(2048 * 8192 * 2), 680, "us"), ("same, 128 KiB", gather(256 * 256 * 2), 8, "us")]
    for dims, seen in (((4, 4, 8), 40.0), ((4, 8, 8), 39.6)):
        out.append((f"TPU v4 all-to-all {'x'.join(map(str, dims))}", 1e-9 / torus.collective("all_to_all", 1.0, dims, v4, 0.0)["bandwidth_s"], seen, "GB/s a chip"))
    size, dims = 1e9, (4, 4)
    out.append(("Trainium2 all-reduce, 16 chips", torus.collective("all_reduce", size, dims, trn, 0.0)["link_bytes"] / torus.collective("all_reduce", size, dims, trn, 0.0)["bandwidth_s"] / 1e9,
                325, "GB/s leaving a chip"))
    out.append(("Trainium2 all-to-all, 16 chips", 15 / 16 * size / torus.collective("all_to_all", size, dims, trn, 0.0)["bandwidth_s"] / 1e9, 4 * 22 * 60 / 63, "GB/s leaving a chip"))
    return out


if __name__ == "__main__":
    for what, ours, seen, unit in checks():
        print(f"{what:48s} ours {ours:7.1f}  measured {seen:7.1f} {unit}  ({ours / seen - 1:+.0%})")
    for hop in (1.0, 8 / 3):
        print(f"\nhop {hop:.2f} us")
        for r in answer(hop):
            print(f"  port {r['port']:<5} {r['rack']:40s} step {r['step_ms']:6.2f} ms (network {r['comm_ms']:5.2f})  {r['tokens_per_s']:8,.0f} tok/s  {r['j_per_token'] * 1e3:6.1f} mJ/token: "
                  f"chips {r['chips'] * 1e3:.1f}, switches {r['switches'] * 1e3:.1f}, moving {r['moving'] * 1e3:.2f}, idle lanes {r['idle_lanes'] * 1e3:.1f}")
