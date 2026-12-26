"""Our BF16 multiply-add beside published floating-point units and chips, moved to 45 nm: ``python repro/bf16_published.py``. Page: docs/results/bf16_and_hbm_standby.md."""
from math import sqrt

# name, kind, pJ a multiply-add with its clock, volts, gate pitch and first wire pitch in nm. A multiply-add is two operations.
ROWS = [
    ("FPnew BF16 unit, 22 nm", "silicon, the unit's share by simulation", 2 * 2.18, 0.80, (104, 80)),
    ("Intel 4 x 4 array, FP16 with FP32 sums, 14 nm", "silicon", 2 * 82.7 / 34, 0.90, (70, 70)),
    ("IBM core, 14 nm", "silicon, whole core", 2 / 1.4, 0.54, (80, 64)),
    ("IBM 4-core chip, 7 nm", "silicon, whole chip", 2 / 1.8, 0.55, (54, 36)),
    ("RedMulE, 22 nm", "post-layout", 1.77, 0.65, (104, 80)),
    ("LNPU, 65 nm", "silicon, whole chip", 2 * 367 / 300, 1.10, (200, 180)),
    ("TSUNAMI, 65 nm", "silicon, whole chip", 2.74, 1.10, (200, 180)),
]


def table():
    from vlsr import bundled
    from vlsr.ideas.circuits import installed
    from vlsr.node_scaling import _cell
    cell = installed(bundled.chip("nw45_vlsr_realistic"))["mac:bf16"]
    ours = cell["energy_pj"] + cell["idle_pj"]
    pitch, volts = _cell(45, "cpp_nm") * _cell(45, "m1_pitch_nm"), _cell(45, "vdd_v")
    rows = [(name, kind, pj, pj / (sqrt(gate * wire / pitch) * (v / volts) ** 2)) for name, kind, pj, v, (gate, wire) in ROWS]
    return ours, [(*row, ours / row[-1]) for row in rows]


if __name__ == "__main__":
    ours, rows = table()
    print(f"ours, with its clock: {ours:.1f} pJ")
    for name, kind, pj, moved, ratio in rows:
        print(f"{name:48s}{pj:6.2f} pJ  at 45 nm, 1.1 V {moved:5.1f}   ours over it {ratio:4.2f}   {kind}")
