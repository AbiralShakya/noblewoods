"""Batch runner and waveform measurement parser for ngspice 47."""

from dataclasses import dataclass
import math
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, Literal, Optional, Sequence

from silicon.analytical import sweep_receiver_crossover as _sweep_rx_analytical
from silicon.spice_gen import (
    CornerKind,
    SeqCaptureTopo,
    gen_25d_interposer_cir,
    gen_2d_repeated_wire_cir,
    gen_3d_bond_grid_cir,
    gen_domino_coupling_cir,
    gen_fo4_calibration_cir,
    gen_hiraki95_charge_sharing_cir,
    gen_low_swing_sa_link_cir,
    gen_seq_capture_cir,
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


def measure_fo4(vdd: float = 1.0, corner: CornerKind = "TT_27C") -> Dict[str, float]:
    """Run the 45nm BSIM4 FO4 testbench and return tp_hl, tp_lh, fo4_ps, e_4x_cycle_pj."""
    out = run_ngspice_cir(gen_fo4_calibration_cir(vdd=vdd, corner=corner))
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
    corner: CornerKind = "TT_27C",
) -> SpiceResult:
    """Run ngspice on the distributed RC + optimal-repeater 2D bus."""
    cir = gen_2d_repeated_wire_cir(
        length_um=length_um,
        vdd=vdd,
        layer_name=layer_name,
        neighbor_mode=neighbor_mode,  # type: ignore[arg-type]
        corner=corner,
    )
    return _run_link_spice(cir)


def simulate_25d_interposer(
    length_um: float,
    vdd: float = 1.0,
    corner: CornerKind = "TT_27C",
) -> SpiceResult:
    """Run ngspice on the 2.5D passive silicon interposer + dual microbump link."""
    return _run_link_spice(gen_25d_interposer_cir(length_um=length_um, vdd=vdd, corner=corner))


def simulate_low_swing_sa(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    v_swing: float = 0.25,
    v_offset_mv: float = 20.0,
    layer_name: str = "M6",
    corner: CornerKind = "TT_27C",
) -> SpiceResult:
    """Run ngspice on the transistor-level low-swing + clocked StrongARM sense-amp link."""
    cir = gen_low_swing_sa_link_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        v_swing=v_swing,
        v_offset_mv=v_offset_mv,
        layer_name=layer_name,
        corner=corner,
    )
    return _run_link_spice(cir)


def simulate_hiraki95(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    n_cs_stages: int = 3,
    layer_name: str = "M6",
    corner: CornerKind = "TT_27C",
) -> SpiceResult:
    """Run ngspice on the Hiraki95 switched-capacitor charge-sharing driver + latch RX."""
    cir = gen_hiraki95_charge_sharing_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        n_cs_stages=n_cs_stages,
        layer_name=layer_name,
        corner=corner,
    )
    return _run_link_spice(cir)


def simulate_zhang98(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    v_swing: float = 0.30,
    layer_name: str = "M6",
    corner: CornerKind = "TT_27C",
) -> SpiceResult:
    """Run ngspice on the Zhang98 pseudo-differential reduced-activity keeper RX link."""
    cir = gen_zhang98_reduced_activity_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        v_swing=v_swing,
        layer_name=layer_name,
        corner=corner,
    )
    return _run_link_spice(cir)


def simulate_domino_coupling(
    kind: str,
    param_um: float,
    vdd: float = 1.0,
    keeper_ratio: float = 0.15,
    coupling_aggressors_opp: bool = True,
    layer_name: str = "M8",
    corner: CornerKind = "TT_27C",
) -> Dict[str, float]:
    """Run ngspice on the 45nm Domino capacitive-coupling and Vdd-margin testbench."""
    cir = gen_domino_coupling_cir(
        kind=kind,  # type: ignore[arg-type]
        param_um=param_um,
        vdd=vdd,
        keeper_ratio=keeper_ratio,
        coupling_aggressors_opp=coupling_aggressors_opp,
        layer_name=layer_name,
        corner=corner,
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
    corner: CornerKind = "TT_27C",
) -> SpiceResult:
    """Run ngspice on the 3x3 coupled 3D hybrid-bond / microbump link."""
    cir = gen_3d_bond_grid_cir(
        pitch_um=pitch_um,
        vdd=vdd,
        neighbor_mode=neighbor_mode,  # type: ignore[arg-type]
        bond_scale=bond_scale,
        corner=corner,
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


def _summarize_spice_failure(exc: Exception) -> str:
    """Extract a concise single-line diagnostic reason from an ngspice or .meas error."""
    msg = str(exc)
    for line in msg.splitlines():
        if "meas " in line.lower() and "failed" in line.lower():
            return line.strip()
    for line in msg.splitlines():
        if "error:" in line.lower():
            return line.strip()
    return msg.splitlines()[0].strip() if msg else exc.__class__.__name__


def sweep_pvt_corners(
    kind: Literal["2d_wire", "3d_bond"] = "3d_bond",
    param_um: float = 4.0,
    vdds: Sequence[float] = (1.0, 0.75, 0.65),
    corners: Sequence[CornerKind] = ("FF_0C", "TT_27C", "SS_85C"),
    layer_name: str = "M6",
    sa_v_offset_mv: float = 35.0,
) -> Dict[str, Any]:
    """Run 45nm BSIM4 PVT corner sweeps across FF_0C / TT_27C / SS_85C and Vdd in ngspice 47.

    Tests `full_swing`, `low_swing_sa` (`Vos = sa_v_offset_mv`), `zhang98_pd`, and `hiraki95_cs`.
    Handles `.meas` / threshold misses gracefully by recording `passed: False` with `reason`.
    """
    topologies = ("full_swing", "low_swing_sa", "zhang98_pd", "hiraki95_cs")
    points: list[Dict[str, Any]] = []
    grid: Dict[str, Dict[float, Dict[str, Dict[str, Any]]]] = {
        topo: {float(v): {} for v in vdds} for topo in topologies
    }

    for topo in topologies:
        for vdd in vdds:
            vf = float(vdd)
            for corner in corners:
                try:
                    if topo == "full_swing":
                        res = (
                            simulate_3d_bond(param_um, vdd=vf, neighbor_mode="quiet", corner=corner)
                            if kind == "3d_bond"
                            else simulate_2d_wire(param_um, vdd=vf, layer_name=layer_name, neighbor_mode="quiet", corner=corner)
                        )
                    elif topo == "low_swing_sa":
                        res = simulate_low_swing_sa(
                            kind, param_um, vdd=vf, v_offset_mv=sa_v_offset_mv, layer_name=layer_name, corner=corner
                        )
                    elif topo == "zhang98_pd":
                        res = simulate_zhang98(kind, param_um, vdd=vf, layer_name=layer_name, corner=corner)
                    else:
                        res = simulate_hiraki95(kind, param_um, vdd=vf, layer_name=layer_name, corner=corner)

                    if not (
                        math.isfinite(res.delay_ps)
                        and res.delay_ps > 0.0
                        and math.isfinite(res.e_cycle_010_pj)
                        and res.e_cycle_010_pj > 0.0
                    ):
                        raise ValueError(f"Non-physical measurement delay={res.delay_ps}, e={res.e_cycle_010_pj}")

                    entry: Dict[str, Any] = {
                        "passed": True,
                        "topology": topo,
                        "kind": kind,
                        "param_um": float(param_um),
                        "vdd": vf,
                        "corner": corner,
                        "delay_ps": res.delay_ps,
                        "e_cycle_010_pj": res.e_cycle_010_pj,
                        "e_random_bit_pj": res.e_random_bit_pj,
                        "reason": None,
                    }
                except (ValueError, RuntimeError) as exc:
                    entry = {
                        "passed": False,
                        "topology": topo,
                        "kind": kind,
                        "param_um": float(param_um),
                        "vdd": vf,
                        "corner": corner,
                        "delay_ps": None,
                        "e_cycle_010_pj": None,
                        "e_random_bit_pj": None,
                        "reason": _summarize_spice_failure(exc),
                    }
                points.append(entry)
                grid[topo][vf][corner] = entry

    summary: Dict[str, Dict[str, Any]] = {}
    for topo in topologies:
        t_pts = [p for p in points if p["topology"] == topo]
        ok_pts = [p for p in t_pts if p["passed"]]
        summary[topo] = {
            "n_passed": len(ok_pts),
            "n_total": len(t_pts),
            "worst_delay_ps": max((p["delay_ps"] for p in ok_pts), default=None),
            "worst_e_random_bit_pj": max((p["e_random_bit_pj"] for p in ok_pts), default=None),
            "failed_points": [(p["vdd"], p["corner"], p["reason"]) for p in t_pts if not p["passed"]],
        }

    return {
        "kind": kind,
        "param_um": float(param_um),
        "layer_name": layer_name,
        "sa_v_offset_mv": sa_v_offset_mv,
        "vdds": [float(v) for v in vdds],
        "corners": list(corners),
        "topologies": list(topologies),
        "points": points,
        "grid": grid,
        "failures": [p for p in points if not p["passed"]],
        "summary": summary,
    }


def simulate_seq_capture(
    topo: SeqCaptureTopo,
    vdd: float = 1.0,
    lane_sharing: int = 1,
    load_ff: float = 2.0,
    corner: CornerKind = "TT_27C",
) -> Dict[str, Any]:
    """Run ngspice 47 on a 1.8 GHz 45nm BSIM4 sequential capture circuit (`tg_ff`, `tspc_ff`, `pulsed_latch`, `saff_rx`)."""
    n_eff = max(1, int(lane_sharing)) if topo == "pulsed_latch" else 1
    cir = gen_seq_capture_cir(
        topo=topo,
        vdd=vdd,
        lane_sharing=n_eff,
        load_ff=load_ff,
        corner=corner,
    )
    try:
        out = run_ngspice_cir(cir)
        t_cq_ps = _extract_float(r"t_cq\s*=\s*([0-9eE.+\-]+)", out, "t_cq") * 1e12
        q_hi_v = _extract_float(r"q_hi\s*=\s*([0-9eE.+\-]+)", out, "q_hi")
        q_lo_v = _extract_float(r"q_lo\s*=\s*([0-9eE.+\-]+)", out, "q_lo")
        e_idle_d0_pj = _extract_float(r"e_idle_d0_pj\s*=\s*([0-9eE.+\-]+)", out, "e_idle_d0_pj")
        e_idle_d1_pj = _extract_float(r"e_idle_d1_pj\s*=\s*([0-9eE.+\-]+)", out, "e_idle_d1_pj")
        e_idle_clk_pj = _extract_float(r"e_idle_clk_pj\s*=\s*([0-9eE.+\-]+)", out, "e_idle_clk_pj")
        e_data_only_010_pj = max(
            0.0,
            _extract_float(r"e_data_only_010_pj\s*=\s*([0-9eE.+\-]+)", out, "e_data_only_010_pj"),
        )
        e_cycle_010_pj = e_data_only_010_pj + e_idle_clk_pj
        e_random_bit_pj = 0.25 * e_data_only_010_pj + e_idle_clk_pj

        rail_ok = (q_hi_v >= 0.85 * vdd) and (q_lo_v <= 0.15 * vdd) and (t_cq_ps > 0.0)
        reason = None if rail_ok else f"Failed full-rail capture: q_hi={q_hi_v:.3f}V, q_lo={q_lo_v:.3f}V, t_cq={t_cq_ps:.1f}ps"
        return {
            "passed": rail_ok,
            "topo": topo,
            "vdd": float(vdd),
            "corner": corner,
            "lane_sharing": n_eff,
            "load_ff": float(load_ff),
            "f_clk_ghz": 1.8,
            "t_cq_ps": t_cq_ps,
            "q_hi_v": q_hi_v,
            "q_lo_v": q_lo_v,
            "e_idle_clk_d0_pj": e_idle_d0_pj,
            "e_idle_clk_d1_pj": e_idle_d1_pj,
            "e_idle_clk_pj": e_idle_clk_pj,
            "e_data_only_010_pj": e_data_only_010_pj,
            "e_cycle_010_pj": e_cycle_010_pj,
            "e_random_bit_pj": e_random_bit_pj,
            "reason": reason,
        }
    except (ValueError, RuntimeError) as exc:
        return {
            "passed": False,
            "topo": topo,
            "vdd": float(vdd),
            "corner": corner,
            "lane_sharing": n_eff,
            "load_ff": float(load_ff),
            "f_clk_ghz": 1.8,
            "t_cq_ps": None,
            "q_hi_v": None,
            "q_lo_v": None,
            "e_idle_clk_d0_pj": None,
            "e_idle_clk_d1_pj": None,
            "e_idle_clk_pj": None,
            "e_data_only_010_pj": None,
            "e_cycle_010_pj": None,
            "e_random_bit_pj": None,
            "reason": _summarize_spice_failure(exc),
        }
