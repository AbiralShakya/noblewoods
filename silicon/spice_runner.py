"""Batch runner and waveform measurement parser for ngspice 47."""

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Dict, Optional

from silicon.spice_gen import (
    gen_25d_interposer_cir,
    gen_2d_repeated_wire_cir,
    gen_3d_bond_grid_cir,
    gen_fo4_calibration_cir,
    gen_low_swing_sa_link_cir,
)


@dataclass(frozen=True)
class SpiceResult:
    """Measured delay and energy from an ngspice transient run."""

    delay_ps: float
    e_cycle_010_pj: float     # Total energy drawn from Vdd over one 0->1->0 switch (= C_tot * Vdd^2)
    e_random_bit_pj: float    # Average energy per random i.i.d. bit (0.25 * e_cycle_010_pj)
    raw_stdout: str


def run_ngspice_cir(netlist: str) -> str:
    """Execute an ngspice netlist in batch mode and return stdout."""
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as tf:
        tf.write(netlist)
        path = Path(tf.name)
    try:
        proc = subprocess.run(
            ["ngspice", "-b", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"ngspice exited with {proc.returncode}:\n{out}")
        return out
    finally:
        path.unlink(missing_ok=True)


def _extract_float(pattern: str, text: str, name: str) -> float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Could not parse '{name}' from ngspice output:\n{text[-1200:]}")
    return float(m.group(1))


def measure_fo4(vdd: float = 1.0) -> Dict[str, float]:
    """Run the 45nm BSIM4 FO4 testbench and return tp_hl, tp_lh, fo4_ps, e_4x_cycle_pj."""
    out = run_ngspice_cir(gen_fo4_calibration_cir(vdd=vdd))
    tp_hl = _extract_float(r"tp_hl\s*=\s*([0-9eE.+\-]+)", out, "tp_hl") * 1e12
    tp_lh = _extract_float(r"tp_lh\s*=\s*([0-9eE.+\-]+)", out, "tp_lh") * 1e12
    e_cycle = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return {
        "tp_hl_ps": tp_hl,
        "tp_lh_ps": tp_lh,
        "fo4_ps": 0.5 * (tp_hl + tp_lh),
        "e_4x_cycle_pj": e_cycle,
    }


def simulate_2d_wire(
    length_um: float,
    vdd: float = 1.0,
    layer_name: str = "M6",
    neighbor_mode: str = "quiet",
) -> SpiceResult:
    """Run ngspice on the distributed RC + optimal-repeater 2D bus."""
    cir = gen_2d_repeated_wire_cir(
        length_um=length_um,
        vdd=vdd,
        layer_name=layer_name,
        neighbor_mode=neighbor_mode,  # type: ignore[arg-type]
    )
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


def simulate_25d_interposer(length_um: float, vdd: float = 1.0) -> SpiceResult:
    """Run ngspice on the 2.5D passive silicon interposer + dual microbump link."""
    cir = gen_25d_interposer_cir(length_um=length_um, vdd=vdd)
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


def simulate_low_swing_sa(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    v_swing: float = 0.25,
    v_offset_mv: float = 20.0,
    layer_name: str = "M6",
) -> SpiceResult:
    """Run ngspice on the transistor-level low-swing + clocked StrongARM sense-amp link."""
    cir = gen_low_swing_sa_link_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        v_swing=v_swing,
        v_offset_mv=v_offset_mv,
        layer_name=layer_name,
    )
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


def simulate_25d_interposer(length_um: float, vdd: float = 1.0) -> SpiceResult:
    """Run ngspice on the 2.5D passive silicon interposer + dual microbump link."""
    cir = gen_25d_interposer_cir(length_um=length_um, vdd=vdd)
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


def simulate_3d_bond(
    pitch_um: float,
    vdd: float = 1.0,
    neighbor_mode: str = "quiet",
    bond_scale: float = 1.0,
) -> SpiceResult:
    """Run ngspice on the 3x3 coupled 3D hybrid-bond / microbump link."""
    cir = gen_3d_bond_grid_cir(
        pitch_um=pitch_um,
        vdd=vdd,
        neighbor_mode=neighbor_mode,  # type: ignore[arg-type]
        bond_scale=bond_scale,
    )
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


def simulate_25d_interposer(length_um: float, vdd: float = 1.0) -> SpiceResult:
    """Run ngspice on the 2.5D passive silicon interposer + dual microbump link."""
    cir = gen_25d_interposer_cir(length_um=length_um, vdd=vdd)
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


def simulate_low_swing_sa(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    v_swing: float = 0.25,
    v_offset_mv: float = 20.0,
    layer_name: str = "M6",
) -> SpiceResult:
    """Run ngspice on the transistor-level low-swing + clocked StrongARM sense-amp link."""
    cir = gen_low_swing_sa_link_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        v_swing=v_swing,
        v_offset_mv=v_offset_mv,
        layer_name=layer_name,
    )
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


def simulate_25d_interposer(length_um: float, vdd: float = 1.0) -> SpiceResult:
    """Run ngspice on the 2.5D passive silicon interposer + dual microbump link."""
    cir = gen_25d_interposer_cir(length_um=length_um, vdd=vdd)
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )
