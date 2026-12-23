"""From what a circuit designer has to a Part: measured points, a Liberty file, or a SPICE deck.

    from_points("FMA", [dict(volts=1.05, ghz=1.45, watts=0.056, leak_w=0.00044), ...], node=32, library="silicon:...", source="...")
    from_liberty("DFF_X1", {"typical": "typ.lib", "slow": "slow.lib"}, load_ff=4, slew_ns=0.02, node=45, library="nangate45")
    from_spice("my latch", deck, reads={"period_ns": lambda m: 1e9 * (m["tcq"] + m["tsu"]), "energy_pj": lambda m: 1e12 * m["e"]}, corners={...}, ...)
    spread(deck, metric, corner)                 # sigma of a measure under threshold mismatch
    failure(deck, metric, corner, limit=0.0)     # how often it falls below a limit, down to 1e-9, by importance sampling

A deck is ordinary ngspice with {volts}, {celsius}, {process}, {load_ff}, {slew_ps} and names of your own in braces, and .meas lines. Nothing is run through a shell.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from vlsr.ideas.circuits import Law, Part, fit_law, tail


# Measured points ------------------------------------------------------------------------------------------------------------------------------------------

def from_points(name: str, points: Sequence[Mapping[str, float]], *, node: float, library: str, source: str, at: Optional[float] = None, ops_per_clock: float = 1.0,
                area_um2: Optional[float] = None, celsius: float = 25.0, error: Optional[Mapping[str, float]] = None, slow: Optional[float] = None, law: Optional[Law] = None) -> Part:
    """Rows of measured silicon at different supplies: ``volts``, one of ``ghz`` or ``ns``, and ``pj`` an operation or ``watts`` (at that clock, fully busy), optionally ``leak_w``.

    The Part stands at ``at`` volts, which must be one of the rows. With two or more rows it has a supply law fitted to their delays, so ``supply`` can move it. Clock power cannot be told from data
    power in a total, so all of it is in ``energy_pj`` and ``idle_pj`` is not stated. ``slow``: slow over typical delay, if the source gives a spread."""
    rows = []
    for p in points:
        if extra := set(p) - {"volts", "ghz", "ns", "pj", "watts", "leak_w"}:
            raise ValueError(f"{name}: a point has volts, ghz or ns, pj or watts, and leak_w, not {sorted(extra)[0]!r}")
        if ("ghz" in p) == ("ns" in p):
            raise ValueError(f"{name}: each point needs ghz or ns, and not both")
        ns = p["ns"] if "ns" in p else 1 / p["ghz"]
        leak = p.get("leak_w", 0.0)
        pj = p.get("pj") if "pj" in p else (p["watts"] - leak) * ns * 1e3 / ops_per_clock if "watts" in p else None
        rows.append({"volts": p["volts"], "ns": ns, "pj": pj, "leak_w": p.get("leak_w")})
    here = next((r for r in rows if r["volts"] == (at if at is not None else rows[0]["volts"])), None)
    if here is None:
        raise ValueError(f"{name}: no point at {at} V")
    if law is None and len({r["volts"] for r in rows}) > 1:
        law = fit_law([(r["volts"], r["ns"]) for r in rows], celsius=celsius, source=f"fitted to the {len(rows)} measured points of {name}")
    values: Dict[str, Any] = {"period_ns": {"typical": here["ns"], **({"slow": here["ns"] * slow} if slow else {})}}
    for key, value in (("energy_pj", here["pj"]), ("leakage_w", here["leak_w"]), ("area_um2", area_um2)):
        if value is not None:
            values[key] = value
    return Part(name, node, library, source, values, dict(error or {}), (), here["volts"], celsius, law)


# Liberty -----------------------------------------------------------------------------------------------------------------------------------------------------

def _groups(text: str):
    """A Liberty file as nested (name, argument, attributes, groups)."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S).replace("\\\n", " ").replace("\\\r\n", " ")
    token = re.compile(r'\s*(?:([\w.\[\]]+)\s*\(([^()]*)\)\s*(\{|;|(?=\s*[\w}]))|([\w.\[\]]+)\s*:\s*("[^"]*"|[^;}\n]+)\s*;?|(\})|(;))')
    root: Tuple = ("file", "", {}, [])
    stack, at = [root], 0
    while at < len(text):
        m = token.match(text, at)
        if not m:
            if not text[at:].strip():
                break
            raise ValueError(f"Liberty: cannot read {text[at:at + 60].strip()!r}")
        at = m.end()
        if m[1] and m[3] == "{":
            group = (m[1], m[2].strip().strip('"'), {}, [])
            stack[-1][3].append(group)
            stack.append(group)
        elif m[1]:
            stack[-1][2].setdefault(m[1], m[2])
        elif m[4]:
            stack[-1][2][m[4]] = m[5].strip().strip('"')
        elif m[6]:
            stack.pop()
            if not stack:
                raise ValueError("Liberty: a brace too many")
    return root


_num = lambda s: [float(x) for x in re.findall(r"[-+0-9.eE]+", s)]


@dataclass(frozen=True)
class Table:
    x: Tuple[float, ...]
    y: Tuple[float, ...]
    z: Tuple[Tuple[float, ...], ...]

    def __call__(self, x: float, y: float) -> float:
        """Bilinear. Outside the table is refused: that is where a library is wrong and does not say so."""
        def place(v, axis, what):
            if len(axis) == 1:
                return 0, 0, 0.0
            if not axis[0] * (1 - 1e-9) - 1e-12 <= v <= axis[-1] * (1 + 1e-9):
                raise ValueError(f"Liberty: {what} {v:g} is outside the table, {axis[0]:g} to {axis[-1]:g}")
            k = min(max(sum(a <= v for a in axis) - 1, 0), len(axis) - 2)
            return k, k + 1, (v - axis[k]) / (axis[k + 1] - axis[k])
        i, i2, f = place(x, self.x, "slew")
        j, j2, g = place(y, self.y, "load")
        a = self.z[i][j] * (1 - g) + self.z[i][j2] * g
        return a * (1 - f) + (self.z[i2][j] * (1 - g) + self.z[i2][j2] * g) * f


class Liberty:
    """The parts of a .lib that price a cell: ``Liberty(path).cell("FA_X1")``. Units come out as ns, fF, fJ, W, um2."""

    def __init__(self, path):
        self.path = str(path)
        root = _groups(Path(path).read_text(errors="replace"))
        lib = next((g for g in root[3] if g[0] == "library"), None)
        if lib is None:
            raise ValueError(f"{path}: no library group")
        self.name, self.attributes, self._lib = lib[1], lib[2], lib
        scale = lambda key, default: self._unit(self.attributes.get(key, default))
        self.ns = scale("time_unit", "1ns") / 1e-9
        self.leak_w = scale("leakage_power_unit", "1nW")
        amount, unit = (self.attributes.get("capacitive_load_unit") or "1,ff").replace('"', "").split(",")
        self.ff = float(amount) * {"ff": 1.0, "pf": 1e3, "nf": 1e6}[unit.strip().lower()]
        self.volts = float(self.attributes.get("nom_voltage", "nan"))
        self.celsius = float(self.attributes.get("nom_temperature", "nan"))
        self.fj = self.ff                                          # a power table is in load unit x V^2
        self.templates = {g[1]: g[2] for g in lib[3] if g[0].endswith("template")}
        self.cells = {g[1]: g for g in lib[3] if g[0] == "cell"}

    @staticmethod
    def _unit(text):
        m = re.fullmatch(r'"?\s*([0-9.]*)\s*([fpnumk]?)[sSWVAF]\s*"?', text.strip())
        if not m:
            raise ValueError(f"Liberty: unit {text!r}")
        return float(m[1] or 1) * {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3}[m[2]]

    def _table(self, group, scale):
        attributes = {**{k: v for k, v in self.templates.get(group[1], {}).items() if k.startswith("index")}, **group[2]}
        values = _num(attributes["values"])
        x = _num(attributes.get("index_1", "0")) or [0.0]
        y = _num(attributes.get("index_2", "0")) or [0.0]
        # Which axis is the load is in the template; the common order is slew, load.
        named = self.templates.get(group[1], {})
        if len(values) != len(x) * len(y):
            raise ValueError(f"Liberty: table of {len(values)} values for {len(x)} x {len(y)}")
        z = [values[i * len(y):(i + 1) * len(y)] for i in range(len(x))]
        first, second = named.get("variable_1", "input"), named.get("variable_2", "output_net")
        if "capacitance" in first or ("load" in first):
            x, y, z = y, x, [list(r) for r in zip(*z)]
            first, second = second, first
        sx = self.ns
        sy = self.ff if "cap" in second or "load" in second or "output_net" in second else self.ns
        return Table(tuple(v * sx for v in x), tuple(v * sy for v in y), tuple(tuple(v * scale for v in r) for r in z))

    def cell(self, name: str) -> "Cell":
        if name not in self.cells:
            import difflib
            near = difflib.get_close_matches(name, self.cells, 3)
            raise KeyError(f"{self.path}: no cell {name!r}" + (f"; near: {', '.join(near)}" if near else ""))
        return Cell(self, self.cells[name])


class Cell:
    def __init__(self, lib: Liberty, group):
        self.lib, self.name, self._g = lib, group[1], group
        self.area_um2 = float(group[2].get("area", 0.0))
        states = [float(g[2]["value"]) for g in group[3] if g[0] == "leakage_power" and "value" in g[2]]
        self.leakage_w = (float(group[2]["cell_leakage_power"]) if "cell_leakage_power" in group[2] else sum(states) / len(states) if states else 0.0) * lib.leak_w
        self.pins = {g[1]: g for g in group[3] if g[0] in ("pin", "bus")}
        self.clock = next((p for p, g in self.pins.items() if g[2].get("clock") == "true"), None)

    def cap_ff(self, pin: str) -> float:
        return float(self.pins[pin][2].get("capacitance", 0.0)) * self.lib.ff

    def delay_ns(self, start: str, end: str, slew_ns: float, load_ff: float) -> Dict[str, float]:
        """{'rise': ..., 'fall': ...} of the output, the slowest of the arcs between the pins (conditions differ by the other inputs)."""
        out: Dict[str, float] = {}
        for g in self.pins[end][3]:
            if g[0] == "timing" and start in g[2].get("related_pin", "").split() and not re.search("setup|hold|recovery|removal|width", g[2].get("timing_type", "")):
                for t in g[3]:
                    if t[0] in ("cell_rise", "cell_fall"):
                        edge = t[0][5:]
                        out[edge] = max(out.get(edge, -math.inf), self.lib._table(t, self.lib.ns)(slew_ns, load_ff))
        if not out:
            raise KeyError(f"{self.name}: no timing arc from {start} to {end}")
        return out

    def setup_ns(self, data: str, slew_ns: float) -> float:
        worst = [self.lib._table(t, self.lib.ns)(slew_ns, slew_ns) for g in self.pins[data][3] if g[0] == "timing" and "setup" in g[2].get("timing_type", "")
                 for t in g[3] if t[0].endswith("constraint")]
        if not worst:
            raise KeyError(f"{self.name}: no setup time on {data}")
        return max(worst)

    def internal_fj(self, pin: str, slew_ns: float, load_ff: float = 0.0, related: Optional[str] = None) -> float:
        """Energy inside the cell for one transition of ``pin``, the mean of rise and fall and of the conditions."""
        seen: Dict[str, List[float]] = {}
        for g in self.pins[pin][3]:
            if g[0] == "internal_power" and (related is None or related in g[2].get("related_pin", "").split()):
                for t in g[3]:
                    if t[0] in ("rise_power", "fall_power", "power"):
                        seen.setdefault(t[0], []).append(self.lib._table(t, self.lib.fj)(slew_ns, load_ff))
        return sum(sum(v) / len(v) for v in seen.values()) / len(seen) if seen else 0.0


@lru_cache(maxsize=8)
def _liberty(path, stamp):
    return Liberty(path)


def liberty(path) -> Liberty:
    return _liberty(str(path), os.stat(path).st_mtime_ns)


def from_liberty(cell: str, libs: Mapping[str, Any], *, load_ff: float, slew_ns: float, node: float, library: str, start: Optional[str] = None, end: Optional[str] = None,
                 activity: float = 0.5, name: Optional[str] = None, error: Optional[Mapping[str, float]] = None) -> Part:
    """A library cell at one slew and load. ``libs``: {"typical": path, "slow": path}. A flip-flop's ``period_ns`` is clock to output plus setup and its ``idle_pj`` what a clock costs with still data;
    any other cell's is the slower edge from ``start`` to ``end``. ``energy_pj`` is for one clock or evaluation with the output toggling with probability ``activity``, its load included."""
    periods, base = {}, None
    for corner, path in libs.items():
        lib = liberty(path)
        c = lib.cell(cell)
        outs = [p for p, g in c.pins.items() if g[2].get("direction") == "output"]
        out = end or outs[0]
        if c.clock:
            data = start or next(p for p, g in c.pins.items() if any(t[0] == "timing" and "setup" in t[2].get("timing_type", "") for t in g[3]))
            periods[corner] = max(c.delay_ns(c.clock, out, slew_ns, load_ff).values()) + c.setup_ns(data, slew_ns)
        else:
            begin = start or next(p for p, g in c.pins.items() if g[2].get("direction") == "input")
            periods[corner] = max(c.delay_ns(begin, out, slew_ns, load_ff).values())
        if corner == "typical" or base is None:
            base = lib, c, out
    lib, c, out = base
    volts = lib.volts
    toggle = c.internal_fj(out, slew_ns, load_ff) + 0.5 * load_ff * volts ** 2
    values = {"period_ns": periods, "energy_pj": activity * toggle * 1e-3, "leakage_w": c.leakage_w, "area_um2": c.area_um2}
    if c.clock:
        values["idle_pj"] = 2 * (c.internal_fj(c.clock, slew_ns) + 0.5 * c.cap_ff(c.clock) * volts ** 2) * 1e-3
    return Part(name or f"{cell} ({lib.name})", node, library, f"Liberty {', '.join(f'{k}: {Path(str(p)).name}' for k, p in libs.items())}, slew {slew_ns:g} ns, load {load_ff:g} fF", values,
                dict(error or {}), (), volts, lib.celsius)


# SPICE --------------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Corner:
    volts: float
    celsius: float
    process: str = "nom"                       # what {process} becomes in the deck
    more: Mapping[str, Any] = field(default_factory=dict)

    def names(self) -> Dict[str, Any]:
        return {"volts": self.volts, "celsius": self.celsius, "process": self.process, **self.more}


CARDS = Path(__file__).resolve().parents[2] / "silicon" / "cards" / "freepdk45"      # {cards} in a deck
SIGMA_MV_UM = 3.5                                # threshold mismatch, mV um: sigma = A / sqrt(W L). What the SRAM of this repository was checked with


def fill(deck: str, names: Mapping[str, Any]) -> str:
    names = {"cards": CARDS, **names}
    def one(m):
        if m[1] not in names:
            raise KeyError(f"the deck has {{{m[1]}}} and no value for it")
        return str(names[m[1]])
    return re.sub(r"\{(\w+)\}", one, deck)


def simulate(deck: str, names: Mapping[str, Any], *, timeout: float = 60.0) -> Dict[str, float]:
    """Run a deck and return its .meas results. A measure that fails is an error that names it."""
    text = fill(deck, names)
    asked = [m.lower() for m in re.findall(r"(?im)^\s*\.meas(?:ure)?\s+\w+\s+(\w+)", text)]
    if not asked:
        raise ValueError("the deck has no .meas line")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "deck.cir"
        path.write_text(text)
        Path(folder, ".spiceinit").write_text("set num_threads=1\n")       # many decks at once beat many threads on one
        try:
            run = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True, timeout=timeout, cwd=folder)
        except FileNotFoundError:
            raise RuntimeError("ngspice is not installed (apt install ngspice)") from None
    out = {m[1].lower(): float(m[2]) for m in re.finditer(r"(?m)^\s*(\w+)\s*=\s*([-+0-9.eE]+)", run.stdout) if m[1].lower() in asked}
    if missing := [a for a in asked if a not in out]:
        tail_ = " / ".join(l.strip() for l in (run.stdout + run.stderr).splitlines() if re.search("error|fail|unknown|not find|exists|undefined|no such", l, re.I))[:300]
        raise RuntimeError(f"ngspice did not measure {missing[0]}: {tail_ or 'no message'}")
    return out


def from_spice(name: str, deck: str, *, reads: Mapping[str, Callable[[Mapping[str, float]], float]], corners: Mapping[str, Corner], node: float, library: str, source: str,
               area_um2: Optional[float] = None, error: Optional[Mapping[str, float]] = None, law: Optional[Law] = None, **names: Any) -> Part:
    """A deck run at each corner. ``reads`` turns its measures into quantities. ``period_ns`` and ``gbps`` are taken at every corner, energies and leakage at the typical one.
    Other keywords fill the deck's braces."""
    if "typical" not in corners:
        raise ValueError("corners needs typical")
    with ThreadPoolExecutor(min(len(corners), os.cpu_count() or 1)) as pool:
        seen = dict(zip(corners, pool.map(lambda c: simulate(deck, {**names, **c.names()}), corners.values())))
    values: Dict[str, Any] = {}
    for quantity, read in reads.items():
        if quantity in ("period_ns", "gbps"):
            values[quantity] = {c: float(read(m)) for c, m in seen.items()}
        else:
            values[quantity] = float(read(seen["typical"]))
    if area_um2 is not None:
        values["area_um2"] = area_um2
    at = "; ".join(f"{k}: {c.process}, {c.volts:g} V, {c.celsius:g} C" for k, c in corners.items())
    return Part(name, node, library, f"{source} (ngspice; {at})", values, dict(error or {}), (), corners["typical"].volts, corners["typical"].celsius, law)


# Mismatch ---------------------------------------------------------------------------------------------------------------------------------------------------

def _value(text: str) -> float:
    m = re.fullmatch(r"([-+0-9.eE]+)(meg|[tgkmunpfa])?\w*", text.strip().lower())
    if not m:
        raise ValueError(f"{text!r} is not a plain number: give each transistor its W and L")
    return float(m[1]) * {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18, None: 1.0}[m[2]]


def transistors(deck: str) -> Tuple[str, List[Tuple[str, float, float]]]:
    """The deck with its subcircuits written out, so that every transistor has a name of its own, and the list of (name, W, L)."""
    text = re.sub(r"\n\s*\+", " ", deck)
    subs: Dict[str, Tuple[List[str], List[str]]] = {}
    top: List[str] = []
    inside: Optional[str] = None
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        line = lines[k]
        k += 1
        include = re.match(r"(?i)\s*\.include\s+[\"']?([^\"']+)", line)
        if include and Path(include[1].strip()).suffix in (".sp", ".cdl", ".spi", ".cir"):
            lines[k:k] = re.sub(r"\n\s*\+", " ", Path(include[1].strip()).read_text()).splitlines()
            continue
        if m := re.match(r"(?i)\s*\.subckt\s+(\S+)\s+(.*)", line):
            inside = m[1].lower()
            subs[inside] = ([p for p in m[2].split() if "=" not in p], [])
        elif re.match(r"(?i)\s*\.ends", line):
            inside = None
        elif inside:
            subs[inside][1].append(line)
        else:
            top.append(line)
    out: List[str] = []

    def expand(line, prefix, nets):
        fields = line.split()
        if not fields or fields[0][0] in "*$":
            return
        net = lambda n: nets.get(n.lower(), n if n == "0" or not prefix else f"{prefix}.{n}")
        kind = fields[0][0].lower()
        if kind == "x":
            plain = [f for f in fields[1:] if "=" not in f]
            name = plain[-1].lower()
            if name not in subs:
                raise ValueError(f"subcircuit {plain[-1]} is not in the deck")
            if len(plain) != len(fields) - 1 and any(f.lower().startswith("m=") for f in fields[1:]):
                raise ValueError(f"{fields[0]}: m= on a subcircuit hides how many transistors there are; write them out")
            ports, body = subs[name]
            if len(ports) != len(plain) - 1:
                raise ValueError(f"{fields[0]}: {len(plain) - 1} nets for the {len(ports)} ports of {plain[-1]}")
            inner = {p.lower(): net(n) for p, n in zip(ports, plain)}
            for b in body:
                expand(b, f"{prefix}{'_' if prefix else ''}{fields[0]}", inner)
        elif not prefix:
            out.append(line)
        elif kind == "m":
            out.append(" ".join([f"m{prefix}_{fields[0]}", *(net(n) for n in fields[1:5]), *fields[5:]]))
        elif kind in "rclvi":
            out.append(" ".join([f"{kind}{prefix}_{fields[0]}", *(net(n) for n in fields[1:3]), *fields[3:]]))
        elif kind != ".":
            raise ValueError(f"cannot write out {fields[0]!r} inside a subcircuit")
    for line in top:
        s = line.lstrip()
        if s[:1] in "xX" and s:
            expand(line, "", {})
        else:
            out.append(line)
    found = []
    for line in out:
        if re.match(r"\s*[mM]\S", line):
            size = {k.lower(): v for k, v in re.findall(r"(\w+)\s*=\s*(\S+)", line)}
            if "w" not in size or "l" not in size:
                raise ValueError(f"transistor {line.split()[0]} has no W or L")
            found.append((line.split()[0], _value(size["w"]), _value(size["l"])))
    return "\n".join(out) + "\n", found


def _shifted(flat, shifts, as_gate=False):
    """Threshold shifts written into the transistors (delvto, in volts: positive makes an NMOS weaker and a PMOS stronger), or as a source in front of each gate."""
    out = []
    for line in flat.splitlines():
        name = line.split()[0] if line.strip() else ""
        if name not in shifts:
            out.append(line)
        elif as_gate:
            fields = line.split()
            out += [f"vshift_{name} {fields[2]} shift_{name} {shifts[name]:.6g}", " ".join([*fields[:2], f"shift_{name}", *fields[3:]])]
        else:
            out.append(f"{line} delvto={shifts[name]:.6g}")
    # The first line of a deck is its title, and .end must stay last.
    return "\n".join(out) + "\n"


class Mismatch:
    """A deck, one measure of it, and the thresholds of its transistors as independent normal numbers. ``u`` counts sigmas.

    ``sigma_mv_um``: of one transistor. A published A_VT is mostly that of the difference of a matched pair, which is the square root of two larger.
    ``shift``: ``threshold`` moves the model's threshold (delvto), which also moves the field in the channel and so the mobility, as dopants do; ``gate`` puts the same volts in front of the gate,
    as a work function or a charge in the oxide does. A number between 0 and 1 is the dopants' share of the variance: each transistor then has both, independent of each other. In our 45 nm cards
    50 mV of the first takes 1.6 times the current of 50 mV of the second at full gate drive; near threshold, where A_VT is measured, they are the same (docs/studies/circuits.md)."""

    def __init__(self, deck: str, metric: Callable[[Mapping[str, float]], float], corner: Corner, *, sigma_mv_um: float = SIGMA_MV_UM, only: Optional[str] = None, shift: Union[str, float] = "threshold",
                 **names: Any):
        share = {"threshold": 1.0, "gate": 0.0}.get(shift, shift)
        if isinstance(share, (str, bool)) or not 0 <= share <= 1:
            raise ValueError("shift: threshold, gate, or the dopants' share of the variance between 0 and 1")
        self.flat, found = transistors(fill(deck, {**names, **corner.names()}))
        found = [t for t in found if only is None or re.search(only, t[0])]
        if not found:
            raise ValueError("no transistor to vary")
        self.names, self.sigma_v, self.gates = [], [], []                   # a transistor is there once, or twice where it has both kinds of shift
        for as_gate, part in ((False, share), (True, 1 - share)):
            if part:
                self.names += [t[0] + (" gate" if as_gate and share else "") for t in found]
                self.sigma_v += [math.sqrt(part) * sigma_mv_um * 1e-3 / math.sqrt(w * l * 1e12) for _, w, l in found]
                self.gates += [as_gate] * len(found)
        self.metric, self.workers = metric, os.cpu_count() or 1

    def at(self, u: Sequence[float]) -> float:
        flat = self.flat
        for as_gate in sorted(set(self.gates)):
            flat = _shifted(flat, {n.split()[0]: x * s for n, x, s, g in zip(self.names, u, self.sigma_v, self.gates) if g == as_gate}, as_gate)
        return float(self.metric(simulate(flat, {})))

    def many(self, points) -> List[float]:
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self.at, points))

    def slopes(self, around: Optional[Sequence[float]] = None, step: float = 0.5, middle: Optional[float] = None) -> List[float]:
        """Change of the measure for one sigma of each transistor. With the measure in the ``middle`` given, one that moves only one way, and far, is refused: it has found another edge."""
        n, base = len(self.names), list(around or [0.0] * len(self.names))
        points = [[b + (s * step if i == j else 0.0) for j, b in enumerate(base)] for i in range(n) for s in (1, -1)]
        seen = self.many(points)
        usual = max(min(abs(seen[2 * i] - (middle or 0)), abs(seen[2 * i + 1] - (middle or 0))) for i in range(n))
        for i in range(n) if middle is not None else ():
            up, down = seen[2 * i] - middle, seen[2 * i + 1] - middle
            if abs(up + down) > 0.8 * abs(up - down) and max(abs(up), abs(down)) > 0.5 * max(abs(middle), usual):
                raise ValueError(f"the measure goes from {middle:.3g} to {seen[2 * i]:.3g} and {seen[2 * i + 1]:.3g} when {self.names[i]} moves half a sigma up and down: it has probably found "
                                 "another edge. Give .meas a td= after start-up")
        return [(seen[2 * i] - seen[2 * i + 1]) / (2 * step) for i in range(n)]


@dataclass(frozen=True)
class Spread:
    mean: float
    sigma: float                                 # from the slopes
    sampled: Optional[float]                     # the same from random samples, where asked for
    by_transistor: Tuple[Tuple[str, float], ...]  # share of the variance, largest first


def spread(deck: str, metric: Callable[[Mapping[str, float]], float], corner: Corner, *, samples: int = 0, seed: int = 1, **how: Any) -> Spread:
    """Sigma of a measure under threshold mismatch: one simulation up and down for each transistor, and ``samples`` random ones to check that it is linear."""
    import numpy as np
    m = Mismatch(deck, metric, corner, **how)
    mean = m.at([0.0] * len(m.names))
    slopes = m.slopes(middle=mean)
    var = sum(s * s for s in slopes)
    drawn = float(np.std(m.many(np.random.default_rng(seed).standard_normal((samples, len(m.names)))), ddof=1)) if samples else None
    return Spread(mean, math.sqrt(var), drawn, tuple(sorted(((n, s * s / var if var else 0.0) for n, s in zip(m.names, slopes)), key=lambda t: -t[1])))


@dataclass(frozen=True)
class Failure:
    probability: float
    error: float                                 # relative, one sigma of the sampling
    sigmas: float                                # distance of the nearest failure
    simulations: int
    nearest: Tuple[Tuple[str, float], ...] = ()  # and where it is: sigmas of each transistor's threshold, largest first

    def chips_without(self, copies: float) -> float:
        """Share of chips in which none of ``copies`` fails."""
        return math.exp(copies * math.log1p(-self.probability)) if self.probability < 1 else 0.0

    def expected(self, copies: float) -> float:
        return copies * self.probability


def failure(deck: str, metric: Callable[[Mapping[str, float]], float], corner: Corner, *, limit: float = 0.0, samples: int = 400, seed: int = 1, **how: Any) -> Failure:
    """How often the measure falls below ``limit``. The nearest failure point is found by walking to the boundary and turning until the slopes there point back to the origin, and samples are drawn around it and weighted back
    (importance sampling, shifted mean). Good for one connected failure region: if two different transistors can each cause it, look at both signs."""
    import numpy as np
    m = Mismatch(deck, metric, corner, **how)
    n = len(m.names)
    value, count = m.at([0.0] * n), 1
    if value < limit:
        raise ValueError(f"it fails with no mismatch at all: {value:g} against {limit:g}")
    g, u = np.array(m.slopes()), np.zeros(n)
    count += 2 * n
    for _ in range(6):
        if not np.any(g):
            raise ValueError("the measure does not move with any threshold")
        way = -g / np.linalg.norm(g)
        near, far = 0.0, 2.0                                              # along this direction, where does it fail? A measure that saturates is flat on both sides, so step and halve
        while m.at(far * way) >= limit:
            near, far, count = far, far * 1.5, count + 1
            if far > 40:
                raise ValueError("no failure within 40 sigma")
        while far - near > 0.02:
            mid, count = (near + far) / 2, count + 1
            near, far = (near, mid) if m.at(mid * way) < limit else (mid, far)
        last, u = u, far * way
        if np.linalg.norm(u - last) < 0.1:
            break
        g, count = np.array(m.slopes(list(u), 0.1)), count + 2 * n         # there, on the boundary, the slopes mean something
    beta = float(np.linalg.norm(u))
    draws = np.random.default_rng(seed).standard_normal((samples, n)) + u
    fails = np.array(m.many(draws)) < limit
    weight = np.exp(0.5 * beta ** 2 - draws @ u)
    hit = fails * weight
    p = float(hit.mean())
    return Failure(p, float(hit.std(ddof=1) / math.sqrt(samples) / p) if p else math.inf, beta, count + samples, tuple(sorted(zip(m.names, map(float, u)), key=lambda t: -abs(t[1]))))
