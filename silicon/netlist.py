"""Simulator-neutral netlist IR with ngspice and Spectre emitters.

Every testbench in ``silicon/spice_gen.py`` is built once as a :class:`Netlist` and then
written either for ngspice (``to_ngspice``) or for Cadence Spectre (``to_spectre``), so the
two decks always have the same transistors, parasitics, stimuli and measurements.

The technology (model card, model names, unit inverter, corner) comes from a ``TechSpec``.
Corners are applied structurally: every MOSFET instance gets BSIM4 ``delvto``/``mulu0`` and the
deck gets ``.temp``. The card text is included unmodified.

Units in the IR: widths/lengths um, R ohm, C fF, time ps, V volts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from silicon.tech import Corner, TechSpec


# --------------------------------------------------------------------------------------
# Elements
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Mos:
    name: str
    d: str
    g: str
    s: str
    b: str
    pol: str                 # "n" or "p"
    w_um: float
    l_um: float
    mult_param: bool = False  # inside a subckt: w scales with the subckt parameter `mult`


@dataclass(frozen=True)
class Inst:
    name: str
    nodes: Tuple[str, ...]
    sub: str
    params: Tuple[Tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Res:
    name: str
    a: str
    b: str
    ohm: float


@dataclass(frozen=True)
class Cap:
    name: str
    a: str
    b: str
    ff: float


@dataclass(frozen=True)
class Pulse:
    v0: float
    v1: float
    delay_ps: float
    rise_ps: float
    fall_ps: float
    width_ps: float
    period_ps: float


@dataclass(frozen=True)
class VSrc:
    name: str
    p: str
    n: str
    dc: float = 0.0
    pulse: Optional[Pulse] = None


Element = Union[Mos, Inst, Res, Cap, VSrc]


@dataclass(frozen=True)
class Subckt:
    name: str
    ports: Tuple[str, ...]
    elements: Tuple[Element, ...]
    params: Tuple[Tuple[str, float], ...] = ()


# --------------------------------------------------------------------------------------
# Measurements (primitive only; derived quantities are computed in Python)
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Delay:
    """Time from a trigger crossing (or absolute time `trig_at_ps`) to a target crossing."""
    name: str
    targ: str
    targ_val: float
    targ_edge: str               # "rise" | "fall"
    targ_n: int = 1
    trig: Optional[str] = None
    trig_val: float = 0.0
    trig_edge: str = "rise"
    trig_n: int = 1
    trig_at_ps: Optional[float] = None
    targ_td_ps: float = 0.0      # only count target crossings after this time


@dataclass(frozen=True)
class Integ:
    """Integral of a voltage source's current (charge, coulombs) over [from, to]."""
    name: str
    vsrc: str
    from_ps: float
    to_ps: float


@dataclass(frozen=True)
class Avg:
    """Average current of a voltage source over [from, to] (amps)."""
    name: str
    vsrc: str
    from_ps: float
    to_ps: float


@dataclass(frozen=True)
class Extreme:
    """MAX or MIN of a node voltage over [from, to]."""
    name: str
    node: str
    kind: str                    # "max" | "min"
    from_ps: float
    to_ps: float


Measure = Union[Delay, Integ, Avg, Extreme]


# --------------------------------------------------------------------------------------
# Netlist
# --------------------------------------------------------------------------------------

def unit_inverter(tech: TechSpec, name: str = "inv1x") -> Subckt:
    u = tech.unit_inv
    return Subckt(name, ("in", "out", "vdd", "vss"), (
        Mos("Mp", "out", "in", "vdd", "vdd", "p", u.wp_um, u.l_um, mult_param=True),
        Mos("Mn", "out", "in", "vss", "vss", "n", u.wn_um, u.l_um, mult_param=True),
    ), params=(("mult", 1.0),))


def transmission_gate(tech: TechSpec, name: str = "tg_sw") -> Subckt:
    u = tech.unit_inv
    return Subckt(name, ("a", "b", "en", "enb", "vdd", "vss"), (
        Mos("Mn", "a", "en", "b", "vss", "n", u.wn_um, u.l_um, mult_param=True),
        Mos("Mp", "a", "enb", "b", "vdd", "p", u.wp_um, u.l_um, mult_param=True),
    ), params=(("mult", 1.0),))


@dataclass
class Netlist:
    title: str
    tech: TechSpec
    corner: str = "TT"
    elements: List[Element] = field(default_factory=list)
    subckts: List[Subckt] = field(default_factory=list)
    measures: List[Measure] = field(default_factory=list)
    tran_step_ps: float = 1.0
    tran_stop_ps: float = 1000.0
    notes: List[str] = field(default_factory=list)
    # supplies whose charge is energy drawn by the DUT: name -> voltage of the rail the charge is paid at
    supplies: Dict[str, float] = field(default_factory=dict)
    includes: List[str] = field(default_factory=list)       # extra subcircuit files (e.g. library cells)

    def add(self, *els: Element) -> None:
        self.elements.extend(els)

    def sub(self, s: Subckt) -> None:
        if all(x.name != s.name for x in self.subckts):
            self.subckts.append(s)

    def meas(self, *ms: Measure) -> None:
        self.measures.extend(ms)

    # ---------------- emitters ----------------
    def to_ngspice(self) -> str:
        return _NgspiceWriter(self).write()

    def to_spectre(self, model_include: Optional[str] = None, deck_dir: Optional[Path] = None) -> str:
        return _SpectreWriter(self, model_include, deck_dir).write()


def _fingers(tech: TechSpec, m: Mos, spectre: bool) -> str:
    """BSIM4 `nf`: one finger per unit-device width of that polarity, so a wide device is drawn as parallel fingers
    as in a standard-cell row (layout fidelity: per-finger gate resistance under rgatemod=1 and finger diffusion
    sharing)."""
    if tech.card.instance_prefix != "M":
        return ""
    unit = tech.unit_inv.wn_um if m.pol == "n" else tech.unit_inv.wp_um
    if m.mult_param:
        frac = m.w_um / unit
        expr = f"max(1,ceil(mult*{_fmt(frac)}))"
        return f"nf={expr}" if spectre else f"nf='{expr}'"
    import math as _m
    return f"nf={max(1, _m.ceil(m.w_um / unit - 1e-9))}"


def model_files(n: "Netlist") -> Tuple[str, ...]:
    """The card files to include: the corner's own PDK models if it names them, else the tech's card."""
    c = n.tech.corner(n.corner)
    return tuple(c.card_paths) if c.card_paths else n.tech.card.files


def _fmt(x: float) -> str:
    return f"{x:.6g}"


def _mos_corner_params(c: Corner, pol: str) -> List[str]:
    out = []
    if pol == "n":
        if c.dvth_n_v:
            out.append(f"delvto={_fmt(c.dvth_n_v)}")
        if c.mulu0_n != 1.0:
            out.append(f"mulu0={_fmt(c.mulu0_n)}")
    else:
        if c.dvth_p_v:
            out.append(f"delvto={_fmt(-c.dvth_p_v)}")    # PMOS: more negative vth0 = larger |Vth|
        if c.mulu0_p != 1.0:
            out.append(f"mulu0={_fmt(c.mulu0_p)}")
    return out


class _NgspiceWriter:
    def __init__(self, n: Netlist):
        self.n = n
        self.corner = n.tech.corner(n.corner)

    def mos(self, m: Mos) -> str:
        t = self.n.tech
        card = t.card
        model = card.nmos if m.pol == "n" else card.pmos
        de = t.unit_inv.diff_ext_um
        if m.mult_param:
            w = f"'mult*{_fmt(m.w_um)}u'"
            geo = (f"ad='mult*{_fmt(m.w_um * de)}p' as='mult*{_fmt(m.w_um * de)}p' "
                   f"pd='2*(mult*{_fmt(m.w_um)}u+{_fmt(de)}u)' ps='2*(mult*{_fmt(m.w_um)}u+{_fmt(de)}u)'")
        else:
            w = f"{_fmt(m.w_um)}u"
            geo = (f"ad={_fmt(m.w_um * de)}p as={_fmt(m.w_um * de)}p "
                   f"pd={_fmt(2 * (m.w_um + de))}u ps={_fmt(2 * (m.w_um + de))}u")
        if card.geometry == "none":
            geo = ""
        extra = " ".join([_fingers(t, m, False)] + _mos_corner_params(self.corner, m.pol)
                         + [f"{k}={_fmt(v)}" for k, v in card.instance_params.items()])
        name = m.name if card.instance_prefix == "M" else card.instance_prefix + m.name
        return f"{name} {m.d} {m.g} {m.s} {m.b} {model} l={_fmt(m.l_um)}u w={w} {geo} {extra}".replace("  ", " ").rstrip()

    def el(self, e: Element) -> str:
        if isinstance(e, Mos):
            return self.mos(e)
        if isinstance(e, Inst):
            ps = " ".join(f"{k}={_fmt(v)}" for k, v in e.params)
            return f"X{e.name} {' '.join(e.nodes)} {e.sub} {ps}".rstrip()
        if isinstance(e, Res):
            return f"R{e.name} {e.a} {e.b} {_fmt(max(e.ohm, 1e-3))}"
        if isinstance(e, Cap):
            return f"C{e.name} {e.a} {e.b} {_fmt(e.ff)}f"
        if isinstance(e, VSrc):
            if e.pulse:
                p = e.pulse
                return (f"V{e.name} {e.p} {e.n} PULSE({_fmt(p.v0)} {_fmt(p.v1)} {_fmt(p.delay_ps)}p {_fmt(p.rise_ps)}p "
                        f"{_fmt(p.fall_ps)}p {_fmt(p.width_ps)}p {_fmt(p.period_ps)}p)")
            return f"V{e.name} {e.p} {e.n} DC {_fmt(e.dc)}"
        raise TypeError(e)

    def meas(self, m: Measure) -> str:
        if isinstance(m, Delay):
            trig = (f"TRIG AT={_fmt(m.trig_at_ps)}p" if m.trig_at_ps is not None
                    else f"TRIG v({m.trig}) VAL={_fmt(m.trig_val)} {m.trig_edge.upper()}={m.trig_n}")
            td = f" TD={_fmt(m.targ_td_ps)}p" if m.targ_td_ps else ""
            return f".meas tran {m.name} {trig} TARG v({m.targ}) VAL={_fmt(m.targ_val)}{td} {m.targ_edge.upper()}={m.targ_n}"
        if isinstance(m, Integ):
            return f".meas tran {m.name} INTEG i(V{m.vsrc}) FROM={_fmt(m.from_ps)}p TO={_fmt(m.to_ps)}p"
        if isinstance(m, Avg):
            return f".meas tran {m.name} AVG i(V{m.vsrc}) FROM={_fmt(m.from_ps)}p TO={_fmt(m.to_ps)}p"
        if isinstance(m, Extreme):
            return f".meas tran {m.name} {m.kind.upper()} v({m.node}) FROM={_fmt(m.from_ps)}p TO={_fmt(m.to_ps)}p"
        raise TypeError(m)

    def write(self) -> str:
        n = self.n
        out = [f"* {n.title}",
               f"* tech={n.tech.name} card={n.tech.card.label} corner={self.corner.name} (generated by silicon/spice_gen.py)"]
        out += [f"* {x}" for x in n.notes]
        if n.tech.card.osdi:
            out += [".control"] + [f"pre_osdi {o}" for o in n.tech.card.osdi] + [".endc"]
        out += [f".include {f}" for f in model_files(n)] + [f".include {f}" for f in n.includes]
        out.append(f".temp {_fmt(self.corner.temp_c)}")
        for s in n.subckts:
            ps = " ".join(f"{k}={_fmt(v)}" for k, v in s.params)
            out.append(f".subckt {s.name} {' '.join(s.ports)} {ps}".rstrip())
            out += [self.el(e) for e in s.elements]
            out.append(f".ends {s.name}")
        out += [self.el(e) for e in n.elements]
        out.append(f".tran {_fmt(max(n.tran_step_ps, n.tran_stop_ps / 4000.0))}p {_fmt(n.tran_stop_ps)}p")
        out += [self.meas(m) for m in n.measures]
        out.append(".end")
        return "\n".join(out) + "\n"


class _SpectreWriter:
    """Spectre-native netlist. Measurements use Spectre's SPICE-mode `.measure` (HSPICE syntax)."""

    def __init__(self, n: Netlist, model_include: Optional[str], deck_dir: Optional[Path]):
        self.n = n
        self.corner = n.tech.corner(n.corner)
        self.model_include = model_include
        self.deck_dir = deck_dir

    def mos(self, m: Mos) -> str:
        t = self.n.tech
        card = t.card
        model = card.nmos if m.pol == "n" else card.pmos
        de = t.unit_inv.diff_ext_um
        if m.mult_param:
            w = f"mult*{_fmt(m.w_um)}u"
            geo = (f"ad=mult*{_fmt(m.w_um * de)}p as=mult*{_fmt(m.w_um * de)}p "
                   f"pd=2*(mult*{_fmt(m.w_um)}u+{_fmt(de)}u) ps=2*(mult*{_fmt(m.w_um)}u+{_fmt(de)}u)")
        else:
            w = f"{_fmt(m.w_um)}u"
            geo = (f"ad={_fmt(m.w_um * de)}p as={_fmt(m.w_um * de)}p "
                   f"pd={_fmt(2 * (m.w_um + de))}u ps={_fmt(2 * (m.w_um + de))}u")
        if card.geometry == "none":
            geo = ""
        extra = " ".join([_fingers(t, m, True)] + _mos_corner_params(self.corner, m.pol)
                         + [f"{k}={_fmt(v)}" for k, v in card.instance_params.items()])
        return f"{m.name} ({m.d} {m.g} {m.s} {m.b}) {model} l={_fmt(m.l_um)}u w={w} {geo} {extra}".replace("  ", " ").rstrip()

    def el(self, e: Element) -> str:
        if isinstance(e, Mos):
            return self.mos(e)
        if isinstance(e, Inst):
            ps = " ".join(f"{k}={_fmt(v)}" for k, v in e.params)
            return f"X{e.name} ({' '.join(e.nodes)}) {e.sub} {ps}".rstrip()
        if isinstance(e, Res):
            return f"R{e.name} ({e.a} {e.b}) resistor r={_fmt(max(e.ohm, 1e-3))}"
        if isinstance(e, Cap):
            return f"C{e.name} ({e.a} {e.b}) capacitor c={_fmt(e.ff)}f"
        if isinstance(e, VSrc):
            if e.pulse:
                p = e.pulse
                return (f"V{e.name} ({e.p} {e.n}) vsource type=pulse val0={_fmt(p.v0)} val1={_fmt(p.v1)} "
                        f"delay={_fmt(p.delay_ps)}p rise={_fmt(p.rise_ps)}p fall={_fmt(p.fall_ps)}p "
                        f"width={_fmt(p.width_ps)}p period={_fmt(p.period_ps)}p")
            return f"V{e.name} ({e.p} {e.n}) vsource dc={_fmt(e.dc)}"
        raise TypeError(e)

    def meas(self, m: Measure) -> str:
        if isinstance(m, Delay):
            trig = (f"trig at={_fmt(m.trig_at_ps)}p" if m.trig_at_ps is not None
                    else f"trig v({m.trig}) val={_fmt(m.trig_val)} {m.trig_edge}={m.trig_n}")
            td = f" td={_fmt(m.targ_td_ps)}p" if m.targ_td_ps else ""
            return f".measure tran {m.name} {trig} targ v({m.targ}) val={_fmt(m.targ_val)}{td} {m.targ_edge}={m.targ_n}"
        if isinstance(m, Integ):
            return f".measure tran {m.name} integ i(V{m.vsrc}) from={_fmt(m.from_ps)}p to={_fmt(m.to_ps)}p"
        if isinstance(m, Avg):
            return f".measure tran {m.name} avg i(V{m.vsrc}) from={_fmt(m.from_ps)}p to={_fmt(m.to_ps)}p"
        if isinstance(m, Extreme):
            return f".measure tran {m.name} {m.kind} v({m.node}) from={_fmt(m.from_ps)}p to={_fmt(m.to_ps)}p"
        raise TypeError(m)

    def write(self) -> str:
        n = self.n
        refs = [os.path.relpath(f, self.deck_dir) if self.deck_dir is not None else str(f)
                for f in list(model_files(n)) + list(n.includes)]
        out = [
            f"// {n.title}",
            f"// Generated by silicon/spice_gen.py from the same Netlist object as the ngspice bench.",
            f"// tech={n.tech.name} card={n.tech.card.label} corner={self.corner.name}",
            "// UNVERIFIED: never run with Spectre (no licence here) and not runnable as is without the course PDK:",
            "// replace the MODEL INCLUDE block below with the PDK's Spectre models. The model card below is read in",
            "// SPICE mode (case-insensitive) while the instances name its models in case-sensitive Spectre mode; if",
            "// Spectre reports an unknown model, rename them to the PDK's (or lower-case) names. The ngspice twin of",
            "// this deck (same Netlist object) is the one that is simulated and validated.",
        ]
        out += [f"// {x}" for x in n.notes]
        out += ["simulator lang=spectre", "global 0"]
        out.append("// ===== MODEL INCLUDE: for the course PDK replace the next block with e.g.")
        out.append(f'// =====   include "<PDK>/models/spectre/models.scs" section={self.corner.spectre_section}')
        out.append(f"// ===== and rename the device models {n.tech.card.nmos}/{n.tech.card.pmos} to the PDK's nmos/pmos names.")
        if self.model_include:
            out.append(self.model_include)
        else:
            out += ["simulator lang=spice"] + [f'.include "{r}"' for r in refs] + ["simulator lang=spectre"]
        out.append(f"options1 options temp={_fmt(self.corner.temp_c)} tnom=27")
        for s in n.subckts:
            out.append(f"subckt {s.name} ({' '.join(s.ports)})")
            if s.params:
                out.append("parameters " + " ".join(f"{k}={_fmt(v)}" for k, v in s.params))
            out += ["  " + self.el(e) for e in s.elements]
            out.append(f"ends {s.name}")
        out += [self.el(e) for e in n.elements]
        out.append(f"tran1 tran step={_fmt(max(n.tran_step_ps, n.tran_stop_ps / 4000.0))}p stop={_fmt(n.tran_stop_ps)}p")
        out.append("simulator lang=spice")
        out += [self.meas(m) for m in n.measures]
        out.append("simulator lang=spectre")
        return "\n".join(out) + "\n"
