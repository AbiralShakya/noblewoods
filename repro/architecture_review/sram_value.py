"""What the 16 MiB of shared SRAM buys, and what the same area buys elsewhere.

usage: python repro/architecture_review/sram_value.py        seconds, from runs/ (points.py)"""
import json

from points import HERE, REAL, load

MM2_A_MIB = (220.5 - 24.5) / 16                          # the chip's shared SRAM macros and wires; the 2 MiB of local SRAM is 24.5
CASES = [("qwen4", b, m) for b in (1, 16, 64) for m in (2, 8)] + [("qwen3_8b", 16, 2)]

if __name__ == "__main__":
    print(f"{'':22s}{'shared SRAM':>12}{'tok/s':>9}{'':>8}{'mJ/token':>10}{'':>8}   HBM bytes a step, GB   shared SRAM busy")
    out = {}
    for model, b, small in CASES:
        full = load(f"{REAL}:{model}:{b}")
        try:
            less = load(f"{REAL}+sram{small}:{model}:{b}")
        except FileNotFoundError:
            continue
        gb = lambda d: sum((o.get("bytes_by_level") or {}).get("hbm", 0) for o in d["ops"]) / 1e9
        busy = lambda d: sum(o["terms_s"].get("memory:sram", 0) for o in d["ops"]) / d["step_time_s"]
        bound = lambda d: sum(o["time_s"] for o in d["ops"] if o["bound_by"] == "memory:sram") / d["step_time_s"]
        for m, d in ((16, full), (small, less)):
            ds, de = d["tokens_per_s"] / full["tokens_per_s"] - 1, d["energy_j_per_token"] / full["energy_j_per_token"] - 1
            print(f"{model + ', ' + str(b) + ' users' if m == 16 else '':22s}{m:>8} MiB{d['tokens_per_s']:9.1f}{ds:+8.1%}{1e3 * d['energy_j_per_token']:10.1f}{de:+8.1%}   {gb(d):8.2f}   {100 * busy(d):9.1f}% (limits {100 * bound(d):.1f}%)")
        freed = (16 - small) * MM2_A_MIB
        gain_s, gain_e = full["tokens_per_s"] / less["tokens_per_s"] - 1, 1 - full["energy_j_per_token"] / less["energy_j_per_token"]
        out[f"{model} {b} {small}"] = {"freed_mm2": freed, "speed_lost": gain_s, "energy_lost": gain_e}
        print(f"{'':22s}{16 - small} MiB, {freed:.0f} mm2, buy {100 * gain_s:+.2f}% speed and {-100 * gain_e:+.2f}% energy: {100 * gain_s / freed * 100:+.2f}% speed for each 100 mm2")
    (HERE / "sram_value.json").write_text(json.dumps(out, indent=1) + "\n")
