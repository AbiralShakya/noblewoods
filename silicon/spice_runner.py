"""Batch runner and waveform measurement parser for ngspice 47."""

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, Optional, Sequence

from silicon.analytical import sweep_receiver_crossover as _sweep_rx_analytical
from silicon.spice_gen import (
    gen_25d_interposer_cir,
    gen_2d_repeated_wire_cir,
    gen_3d_bond_grid_cir,
    gen_domino_coupling_cir,
    gen_fo4_calibration_cir,
    gen_hiraki95_charge_sharing_cir,
    gen_low_swing_sa_link_cir,
    gen_zhang98_reduced_activity_cir,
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


def _run_link_spice(cir: str) -> SpiceResult:
    """Execute a link netlist in ngspice and parse t_delay and e_cycle_pj."""
    out = run_ngspice_cir(cir)
    t_delay_s = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay")
    e_cycle_pj = _extract_float(r"e_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_pj")
    return SpiceResult(
        delay_ps=t_delay_s * 1e12,
        e_cycle_010_pj=e_cycle_pj,
        e_random_bit_pj=0.25 * e_cycle_pj,
        raw_stdout=out,
    )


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
    return _run_link_spice(cir)


def simulate_25d_interposer(length_um: float, vdd: float = 1.0) -> SpiceResult:
    """Run ngspice on the 2.5D passive silicon interposer + dual microbump link."""
    return _run_link_spice(gen_25d_interposer_cir(length_um=length_um, vdd=vdd))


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
    return _run_link_spice(cir)


def simulate_hiraki95(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    n_cs_stages: int = 3,
    layer_name: str = "M6",
) -> SpiceResult:
    """Run ngspice on the Hiraki95 switched-capacitor charge-sharing driver + latch RX."""
    cir = gen_hiraki95_charge_sharing_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        n_cs_stages=n_cs_stages,
        layer_name=layer_name,
    )
    return _run_link_spice(cir)


def simulate_zhang98(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    v_swing: float = 0.30,
    layer_name: str = "M6",
) -> SpiceResult:
    """Run ngspice on the Zhang98 pseudo-differential reduced-activity keeper RX link."""
    cir = gen_zhang98_reduced_activity_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        v_swing=v_swing,
        layer_name=layer_name,
    )
    return _run_link_spice(cir)


def simulate_domino_coupling(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    keeper_ratio: float = 0.15,
    coupling_aggressors_opp: bool = True,
    layer_name: str = "M8",
) -> Dict[str, float]:
    """Run ngspice on the 45nm Domino capacitive-coupling and Vdd-margin testbench."""
    cir = gen_domino_coupling_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        keeper_ratio=keeper_ratio,
        coupling_aggressors_opp=coupling_aggressors_opp,
        layer_name=layer_name,
    )
    out = run_ngspice_cir(cir)
    v_rx_glitch_max = _extract_float(r"v_rx_glitch_max\s*=\s*([0-9eE.+\-]+)", out, "v_rx_glitch_max")
    v_dyn_min = _extract_float(r"v_dyn_min\s*=\s*([0-9eE.+\-]+)", out, "v_dyn_min")
    droop_frac = _extract_float(r"droop_frac\s*=\s*([0-9eE.+\-]+)", out, "droop_frac")
    v_out_glitch_max = _extract_float(r"v_out_glitch_max\s*=\s*([0-9eE.+\-]+)", out, "v_out_glitch_max")
    delay_ps = _extract_float(r"t_delay\s*=\s*([0-9eE.+\-]+)", out, "t_delay") * 1e12
    e_cycle_010_pj = _extract_float(r"e_cycle_010_pj\s*=\s*([0-9eE.+\-]+)", out, "e_cycle_010_pj")
    e_idle_cycle_pj = _extract_float(r"e_idle_cycle_pj\s*=\s*([0-9eE.+\-]+)", out, "e_idle_cycle_pj")
    return {
        "v_rx_glitch_max": v_rx_glitch_max,
        "v_dyn_min": v_dyn_min,
        "droop_frac": droop_frac,
        "v_out_glitch_max": v_out_glitch_max,
        "delay_ps": delay_ps,
        "e_cycle_010_pj": e_cycle_010_pj,
        "e_idle_cycle_pj": e_idle_cycle_pj,
        "e_random_bit_pj": 0.5 * e_cycle_010_pj + 0.5 * e_idle_cycle_pj,
    }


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
    return _run_link_spice(cir)


def sweep_receiver_crossover(
    lengths_um: Sequence[float] = (200.0, 500.0, 1000.0, 2000.0, 5000.0),
    vdd: float = 1.0,
    layer_name: str = "M6",
    alpha_01: float = 0.25,
    pitch_3d_um: float = 4.0,
    include_spice: bool = False,
) -> Dict[str, Any]:
    """Map exact 2D crossover lengths L_RX* and compare all 4 receiver topologies at 2D and 3D.

    Delegates analytical sweep across dense grid to `silicon.analytical.sweep_receiver_crossover`
    and, when `include_spice=True`, augments with live ngspice 47 measurements across
    `lengths_um` and `pitch_3d_um`.
    """
    dense_grid = tuple(
        sorted(set([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0] + [float(x) for x in lengths_um]))
    )
    result = _sweep_rx_analytical(
        lengths_um=dense_grid,
        vdd=vdd,
        layer_name=layer_name,
        alpha_01=alpha_01,
        pitch_3d_um=pitch_3d_um,
    )
    if not include_spice:
        return result

    spice_2d: Dict[float, Dict[str, Dict[str, float]]] = {}
    for L in lengths_um:
        Lf = float(L)
        runs = {
            "full_swing": simulate_2d_wire(Lf, vdd=vdd, layer_name=layer_name, neighbor_mode="quiet"),
            "low_swing_sa": simulate_low_swing_sa("2d_wire", Lf, vdd=vdd, layer_name=layer_name),
            "hiraki95_cs": simulate_hiraki95("2d_wire", Lf, vdd=vdd, layer_name=layer_name),
            "zhang98_pd": simulate_zhang98("2d_wire", Lf, vdd=vdd, layer_name=layer_name),
        }
        spice_2d[Lf] = {
            m: {
                "delay_ps": r.delay_ps,
                "e_cycle_010_pj": r.e_cycle_010_pj,
                "e_random_bit_pj": r.e_random_bit_pj,
            }
            for m, r in runs.items()
        }

    runs_3d = {
        "full_swing": simulate_3d_bond(pitch_3d_um, vdd=vdd, neighbor_mode="quiet"),
        "low_swing_sa": simulate_low_swing_sa("3d_bond", pitch_3d_um, vdd=vdd),
        "hiraki95_cs": simulate_hiraki95("3d_bond", pitch_3d_um, vdd=vdd),
        "zhang98_pd": simulate_zhang98("3d_bond", pitch_3d_um, vdd=vdd),
    }
    spice_3d = {
        m: {
            "delay_ps": r.delay_ps,
            "e_cycle_010_pj": r.e_cycle_010_pj,
            "e_random_bit_pj": r.e_random_bit_pj,
        }
        for m, r in runs_3d.items()
    }
    result["spice_2d"] = spice_2d
    result["spice_3d"] = spice_3d
    return result
