"""ngspice checks of the interconnect study (docs/INTERCONNECT.md): the SerDes eye and the ring-VCO PLL core.

Both benches reuse silicon.spice_gen's netlist IR (device card, unit inverter, channel RC ladder) and add a
piecewise-linear data source and a waveform dump. Every measurement states its stimulus, window and strobe, and
``eye_sensitivity`` / ``ring_sensitivity`` vary each one and report the change (docs/INTERCONNECT.md, "Checks").

Eye bench. Stimulus: a PRBS (x^7 + x^6 + 1 or x^9 + x^5 + 1, seed all ones) at the lane rate, each bit a trapezoid
with EDGE_PS edges, reshaped by two unit inverters into the link's own 1x source -> taper -> size-k driver ->
channel ladder -> the StrongARM input capacitance. Window: bits [skip, skip + n) of the sequence (the first `skip`
bits let the channel reach its pattern-dependent steady state). Strobe: every UI at a phase swept over the UI; the
eye is min(v | bit 1) - max(v | bit 0) at each phase (the bit-to-sample mapping includes the measured driver latency:
the phase sweep spans two UIs so the main cursor is found, not assumed). Compared with silicon.serdes.best_eye (peak
distortion analysis on the linear RC model, no parameter fitted to SPICE).

Ring bench. A ring of N unit-size-s inverters started by an initial condition on one node. Window: rising crossings
WINDOW_EDGES of the first node after START_EDGES periods; frequency from their spacing and energy per period from
the supply charge over exactly those periods.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from silicon.links import Channel, taper
from silicon.netlist import Cap, Netlist, VSrc, unit_inverter
from silicon.spice_gen import EDGE_PS, _inv, rc_ladder
from silicon.spice_runner import ngspice_binary, ngspice_version
from silicon.tech import TechSpec

N_PI = 8                        # pi sections per distributed RC element in the SPICE ladder (as spice_gen, x2)
STEP_PS = 0.5                   # transient step ceiling


def prbs(order: int, n: int) -> List[int]:
    """Fibonacci LFSR PRBS-7 (x^7 + x^6 + 1) or PRBS-9 (x^9 + x^5 + 1), seed all ones (ITU-T O.150 polynomials)."""
    taps = {7: (7, 6), 9: (9, 5)}[order]
    reg = [1] * order
    out = []
    for _ in range(n):
        b = reg[taps[0] - 1] ^ reg[taps[1] - 1]
        out.append(reg[-1])
        reg = [b] + reg[:-1]
    return out


def _run(netlist: str, node_names: Sequence[str]) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="nw_ic_") as d:
        path = Path(d) / "bench.cir"
        path.write_text(netlist)
        proc = subprocess.run([ngspice_binary(), "-b", str(path)], capture_output=True, text=True, timeout=600, cwd=d)
        out = Path(d) / "wave.txt"
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"ngspice failed ({proc.returncode}):\n{(proc.stdout + proc.stderr)[-2000:]}")
        raw = np.loadtxt(out)
    t = raw[:, 0] * 1e12
    cols = [raw[:, 1 + i] for i in range(len(node_names))]   # wr_singlescale: one time column
    return np.column_stack([t] + cols)


def _finish(nl: Netlist, stop_ps: float, extra: Sequence[str], vectors: Sequence[str]) -> str:
    text = nl.to_ngspice()
    lines = [ln for ln in text.splitlines() if not ln.startswith(".tran") and ln.strip() != ".end"]
    lines += list(extra)
    lines.append(f".tran {STEP_PS}p {stop_ps:.1f}p")
    lines += [".control", "run", "set wr_singlescale", "wrdata wave.txt " + " ".join(vectors), ".endc", ".end"]
    return "\n".join(lines) + "\n"


def eye_bench(tech: TechSpec, ch: Channel, vdd: float, k: float, c_load_ff: float, rate_gbps: float,
              order: int = 7, n_bits: Optional[int] = None) -> Tuple[str, List[int], float]:
    """Netlist of the driver + channel driven by a PRBS at rate_gbps; returns (netlist, bits, ui_ps)."""
    ui = 1000.0 / rate_gbps
    period = (1 << order) - 1
    bits = prbs(order, n_bits or 2 * period)
    nl = Netlist(f"eye: {ch.describe}, k={k:.2f}, {rate_gbps:.3g} Gb/s, PRBS{order}", tech, "TT")
    nl.sub(unit_inverter(tech))
    nl.add(VSrc("dut", "vdd_dut", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd))
    t0 = 2.0 * ui
    pts = [(0.0, 0.0)]
    level = 0
    for i, b in enumerate(bits):
        t = t0 + i * ui
        if b != level:
            pts += [(t - EDGE_PS / 2, level * vdd), (t + EDGE_PS / 2, b * vdd)]
            level = b
    stop = t0 + len(bits) * ui + 4.0 * ui
    pwl = " ".join(f"{t:.3f}p {v:.4f}" for t, v in pts)
    nl.add(_inv("s1", "d_raw", "d_b", "vdd_aux", 1.0), _inv("s2", "d_b", "v_src", "vdd_aux", 1.0))
    v = "v_src"
    tp = taper(k, tech.units.gamma)
    for i, s in enumerate(tp):
        nl.add(_inv(f"t{i}", v, f"vt{i}", "vdd_dut", s))
        v = f"vt{i}"
    nl.add(_inv("drv", v, "line0", "vdd_dut", k))
    far, _ = rc_ladder(nl, ch, "line0", "w_", N_PI)
    nl.add(Cap("sa_in", far, "0", c_load_ff))
    nl.notes.append(f"PRBS{order} {len(bits)} bits at UI {ui:.3f} ps; inversions after the source: {2 + len(tp) + 1}")
    netlist = _finish(nl, stop, [f"Vdata d_raw 0 PWL({pwl})"], [f"v({far})", "v(d_raw)", "i(Vdut)"])
    return netlist, bits, ui


def measure_eye(wave: np.ndarray, bits: Sequence[int], ui: float, inversions: int, skip: int, n: int,
                jitter_pk_ui: float = 0.0, n_phase: int = 80) -> Dict[str, Any]:
    """Eye height (V) of the simulated far-end waveform over bits [skip, skip + n), strobe swept over two UIs."""
    t, v = wave[:, 0], wave[:, 1]
    t0 = 2.0 * ui
    pol = 1 if inversions % 2 == 0 else -1
    bits = np.array(bits)
    best = {"eye_v": -1e9}
    phases = np.linspace(0.0, 2.0, 2 * n_phase, endpoint=False)
    eyes = []
    for ph in phases:
        idx = np.arange(skip, skip + n)
        ts = t0 + (idx + ph) * ui
        vs = np.interp(ts, t, v)
        b = bits[idx] if pol > 0 else 1 - bits[idx]
        eyes.append(vs[b == 1].min() - vs[b == 0].max())
    eyes = np.array(eyes)
    w = int(math.ceil(jitter_pk_ui * n_phase))
    for i in range(len(phases)):
        lo, hi = max(0, i - w), min(len(phases), i + w + 1)
        e = eyes[lo:hi].min()
        if e > best["eye_v"]:
            best = {"eye_v": float(e), "phase_ui": float(phases[i])}
    best["eye_by_phase_v"] = eyes.tolist()
    return best


def simulate_eye(tech: TechSpec, ch: Channel, vdd: float, k: float, c_load_ff: float, rate_gbps: float,
                 order: int = 7, skip: int = 30, n: Optional[int] = None, jitter_pk_ui: float = 0.0) -> Dict[str, Any]:
    netlist, bits, ui = eye_bench(tech, ch, vdd, k, c_load_ff, rate_gbps, order)
    wave = _run(netlist, ["far", "src", "i"])
    inv = 2 + len(taper(k, tech.units.gamma)) + 1
    n = n or ((1 << order) - 1)
    r = measure_eye(wave, bits, ui, inv, skip, n, jitter_pk_ui)
    # energy: supply charge of the link's own rail over the window's bits (source and shaping inverters are on
    # vdd_aux), per data toggle of those bits
    t0 = 2.0 * ui
    a, b = t0 + skip * ui, t0 + (skip + n) * ui
    t, i = wave[:, 0], wave[:, 3]
    sel = (t >= a) & (t <= b)
    q = np.trapezoid(-i[sel], t[sel] * 1e-12)
    toggles = sum(1 for j in range(skip, skip + n) if bits[j] != bits[j - 1])
    r.update(stimulus=f"PRBS{order}", window_bits=[skip, skip + n], ui_ps=ui, toggles=toggles,
             e_per_toggle_pj=q * vdd / toggles * 1e12)
    return r


# ----------------------------------------------------------------------------------------------------------
# Ring oscillator
# ----------------------------------------------------------------------------------------------------------

START_EDGES = 10
WINDOW_EDGES = 10


def ring_bench(tech: TechSpec, vdd: float, n_stages: int, size: float, kick_node: int = 0,
               stop_ps: float = 0.0) -> str:
    from silicon.serdes import ring_stage_delay_ps

    td = ring_stage_delay_ps(tech, vdd)
    stop = stop_ps or 2.0 * n_stages * td * (START_EDGES + WINDOW_EDGES + 6) * 1.6
    nl = Netlist(f"ring: {n_stages} x {size:g}x inverters, {vdd} V", tech, "TT")
    nl.sub(unit_inverter(tech))
    nl.add(VSrc("dut", "vdd_dut", "0", vdd))
    for i in range(n_stages):
        nl.add(_inv(f"r{i}", f"n{i}", f"n{(i + 1) % n_stages}", "vdd_dut", size))
    ic = f".ic v(n{kick_node})=0 v(n{(kick_node + 1) % n_stages})={vdd}"
    return _finish(nl, stop, [ic], ["v(n0)", "i(Vdut)"])


def simulate_ring(tech: TechSpec, vdd: float, n_stages: int, size: float, kick_node: int = 0,
                  start: int = START_EDGES, window: int = WINDOW_EDGES) -> Dict[str, Any]:
    wave = _run(ring_bench(tech, vdd, n_stages, size, kick_node), ["n0", "i"])
    t, v, i = wave[:, 0], wave[:, 1], wave[:, 2]
    h = 0.5 * vdd
    up = np.where((v[:-1] < h) & (v[1:] >= h))[0]
    tc = t[up] + (h - v[up]) * (t[up + 1] - t[up]) / (v[up + 1] - v[up])
    if len(tc) < start + window + 1:
        raise RuntimeError(f"ring oscillated only {len(tc)} periods in the window")
    a, b = tc[start], tc[start + window]
    period = (b - a) / window
    sel = (t >= a) & (t <= b)
    q = np.trapezoid(-i[sel], t[sel] * 1e-12)          # charge drawn from the supply (C)
    return {"period_ps": period, "f_ghz": 1000.0 / period, "e_period_j": q * vdd / window,
            "window_edges": [start, start + window], "kick_node": kick_node}


def provenance() -> Dict[str, str]:
    return {"simulator": ngspice_version()}
