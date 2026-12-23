"""HBM energy and standby against three H200 boards, and the interface beside whole interfaces others measured.

    python -m vlsr.ideas.library.study_circuits_hbm          # 2 seconds

The boards: six HBM3E stacks each, memory power from nvidia-smi while a kernel streams, less the same board idle (Olgun et al., arXiv:2610.14244, section 6.2 and Fig. 22; data in
github.com/CMU-SAFARI/HBM-Power, case_studies/hbm3e_validation/data). NVIDIA does not say what that reading includes; the authors take it as the memory devices'.
"""
from __future__ import annotations

from typing import Dict

from vlsr import dram_published_energy as dram
from vlsr.accuracy import scope

# kernel and data: W while streaming, W idle, GB/s. The first board's tuning sweep, then the random read of the other two.
H200 = {
    "read, all zeros": (226.70, 42.24, 4519.9), "read, all ones": (228.81, 45.31, 4519.8), "read, random": (255.22, 44.95, 4510.6), "read, random, board 2": (247.75, 35.55, 4520.6),
    "read, random, board 3": (241.71, 34.75, 4517.3), "write, all zeros": (189.30, 44.86, 4327.5), "copy, random": (212.81, 44.88, 3977.5), "triad, random": (222.49, 44.95, 4132.7),
}
# One pseudochannel of the engine's own HBM3E reference: 32 pins at 6.4 Gb/s, 1 KiB pages.
TIMING = {"organization": {"page_bytes": 1024, "burst_bytes": 32, "bits_per_pseudochannel": 32, "pseudochannels_per_instance": 32, "banks_per_pseudochannel": 16}, "timings_ns": {}, "instance_capacity_bytes": 24 * 2 ** 30,
          "refresh_mode": "all_bank", "refresh_rate_multiplier": 1.0}


def measured() -> Dict[str, float]:
    """pJ a bit above idle."""
    return {k: (w - idle) / (rate * 8e-3) for k, (w, idle, rate) in H200.items()}


def ours(option=None) -> Dict[str, float]:
    """The engine's price of a streamed bit in the device: the transfer, and one opened row for every 1 KiB page."""
    with scope({"hbm_data": option} if option else None):
        q = dram.estimated_energy("hbm3e", TIMING)
    row = q["activation_precharge_pj_per_page"]["value"] / 8192
    return {"read": q["read_pj_per_dq_bit"]["value"] + row, "write": q["write_pj_per_dq_bit"]["value"] + row, "row": row, "standby, W a stack": q["standby_w_per_instance"]["value"]}


def main() -> None:
    from vlsr.ideas.links import INTERFACES
    print("pJ a bit above idle, H200:")
    for name, pj in measured().items():
        print(f"  {name:24s}{pj:6.2f}")
    print("the engine, device alone:")
    for option in (None, "random", "h200"):
        r = ours(option)
        print(f"  hbm_data {option or 'off':8s} read {r['read']:.2f}  write {r['write']:.2f}  (a row for each page: {r['row']:.2f})")
    idle = [i for _, i, _ in (H200["read, random"], H200["read, random, board 2"], H200["read, random, board 3"])]
    print(f"idle, W a stack, refresh included: boards {min(idle) / 6:.1f} to {max(idle) / 6:.1f}; the engine {ours()['standby, W a stack']:.1f} before refresh")
    print("interfaces measured whole, pJ a bit; the engine's HBM lane is 0.25, a driver and a wire:")
    for i in INTERFACES.values():
        print(f"  {i.name:14s}{i.kind:12s}{i.pj:6.2f}  {i.evidence}")


if __name__ == "__main__":
    main()
