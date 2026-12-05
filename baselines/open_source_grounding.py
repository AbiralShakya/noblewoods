"""Open-source simulator grounding and classic VLSI energy/roofline baselines.

Provides explicit comparative baselines so `noblewoods` is grounded directly against:
1. Horowitz (ISSCC 2014) 45nm energy table (MAC vs SRAM vs off-chip DRAM)
2. Fixed-bandwidth ML roofline baselines (How to Scale Your Model / GenZ style)
3. Literature hybrid-bond & 3D-IC packaging anchors (TSMC SoIC / IMEC / CACTI-3DD)
"""

from dataclasses import dataclass
from typing import Dict

from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical


@dataclass(frozen=True)
class HorowitzEntry:
    operation: str
    energy_pj: float
    source_note: str


# Classic Mark Horowitz (ISSCC 2014) 45nm 0.9V-1.0V reference operations
HOROWITZ_2014_45NM: Dict[str, HorowitzEntry] = {
    "8bit_int_add": HorowitzEntry("8-bit Int Add (45nm)", 0.03, "Horowitz ISSCC 2014"),
    "8bit_int_mult": HorowitzEntry("8-bit Int Mult (45nm)", 0.20, "Horowitz ISSCC 2014"),
    "32bit_fp_mult": HorowitzEntry("32-bit FP Mult (45nm)", 3.70, "Horowitz ISSCC 2014"),
    "32kb_sram_64b_read": HorowitzEntry("32 KB SRAM 64-bit read (~5 pJ / 64b = 0.078 pJ/b)", 5.0, "Horowitz ISSCC 2014"),
    "dram_64b_read": HorowitzEntry("Off-chip DRAM 64-bit read (~640-1280 pJ / 64b)", 640.0, "Horowitz ISSCC 2014 (~10-20 pJ/bit)"),
}


def build_2026_interconnect_extension_table() -> Dict[str, Dict[str, float]]:
    """Extend Horowitz's 2014 45nm table with 2D repeated wires and 3D hybrid bonds (64-bit transfer)."""
    rows: Dict[str, Dict[str, float]] = {}
    for label, kind, param, vdd, sig in [
        ("2D M6 0.5mm (Full-Swing)", "2d", 500.0, 1.0, "full_swing"),
        ("2D M6 2.0mm (Full-Swing)", "2d", 2000.0, 1.0, "full_swing"),
        ("2D M6 5.0mm (Full-Swing)", "2d", 5000.0, 1.0, "full_swing"),
        ("2D M6 5.0mm (Low-Swing SA)", "2d", 5000.0, 1.0, "low_swing_sa"),
        ("3D Microbump 40um (1.0V)", "3d", 40.0, 1.0, "full_swing"),
        ("3D Hybrid Bond 10um (1.0V)", "3d", 10.0, 1.0, "full_swing"),
        ("3D Hybrid Bond 4um (1.0V)", "3d", 4.0, 1.0, "full_swing"),
        ("3D Hybrid Bond 4um (0.65V)", "3d", 4.0, 0.65, "full_swing"),
        ("3D Hybrid Bond 4um (Low-Swing SA)", "3d", 4.0, 1.0, "low_swing_sa"),
    ]:
        if kind == "2d":
            pt = eval_2d_wire_analytical(param, vdd=vdd, layer_name="M6", signaling=sig, alpha_01=0.25)  # type: ignore[arg-type]
        else:
            pt = eval_3d_bond_analytical(param, vdd=vdd, signaling=sig, alpha_01=0.25)  # type: ignore[arg-type]
        rows[label] = {
            "e_random_pj_per_bit": pt.e_total_pj,
            "e_64bit_word_pj": pt.e_total_pj * 64.0,
            "delay_ps": pt.delay_ps,
            "max_rate_gbps": pt.max_rate_gbps,
            "equiv_8bit_macs_per_64b_move": (pt.e_total_pj * 64.0) / 0.20,
        }
    return rows


def fixed_bandwidth_roofline_predict(
    total_macs: float,
    total_bytes: float,
    peak_tops_fp8: float,
    fixed_bw_tbps: float,
    batch_size: int,
) -> Dict[str, float]:
    """GenZ / How-to-Scale-Your-Model black-box roofline (no wire energy or Vdd scaling)."""
    t_math_s = (2.0 * total_macs) / (peak_tops_fp8 * 1e12)
    t_mem_s = total_bytes / (fixed_bw_tbps * 1e12)
    t_step_s = max(t_math_s, t_mem_s)
    return {
        "tokens_per_sec": batch_size / max(t_step_s, 1e-12),
        "b_crit_time_ai": peak_tops_fp8 / fixed_bw_tbps,
        "wire_energy_accounted_mj": 0.0,
    }
