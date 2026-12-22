"""Technology description as data: device card, unit-inverter abstraction, metal stack,
vertical (hybrid bond / microbump) and interposer parasitics, corners and timing.

A ``TechSpec`` is loaded from YAML (``silicon/presets/<name>.yaml`` or any path) and is the
only place technology numbers live. Every analytical model and every SPICE netlist in
``silicon/`` reads it; nothing below hard-codes a 45 nm number.

Units: lengths um, capacitance fF, resistance ohm, time ps, current nA, energy pJ.

One source for FO4: ``DeviceUnits.fo4_ps`` is either typed into the YAML (``source: given ...``)
or produced by :func:`silicon.calibrate.calibrate_units`, which measures it with ngspice and
records ``source: spice ...``. The unit-inverter resistance is derived from it
(``r_unit_ohm = fo4 / (ELMORE * (gamma + 4) * c_in)``) so the two can never disagree.

Corners are structural: a corner is a Vth shift and mobility multiplier applied to every MOSFET
instance (BSIM4 ``delvto`` / ``mulu0``), a temperature, and wire R/C scale factors. The model
card text is never edited.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

SILICON_DIR = Path(__file__).resolve().parent
PRESETS_DIR = SILICON_DIR / "presets"
CARDS_DIR = SILICON_DIR / "cards"


def fetched_cards_dir() -> Path:
    """Second place a card that is not redistributed is looked for (``python -m silicon.fetch_cards --cache``):
    ``$VLSR_CACHE_DIR/cards`` or ``~/.cache/vlsr/cards``."""
    import os

    return Path(os.environ.get("VLSR_CACHE_DIR", Path.home() / ".cache" / "vlsr")) / "cards"


def resolve_card_file(path: Union[str, Path]) -> str:
    """A card file as the preset names it, or the same file name in fetched_cards_dir() when only that exists."""
    p = Path(path)
    if not p.is_file():
        alt = fetched_cards_dir() / p.name
        if alt.is_file():
            return str(alt)
    return str(p)

# 50% point of a single-pole step response: t = ln(2) * tau. Used for every Elmore delay in silicon/.
ELMORE = math.log(2.0)


# --------------------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DeviceCard:
    """A SPICE model file plus the model names inside it.

    Any BSIM4 (level 54) card works as is. For compact models that ngspice loads through OSDI
    (e.g. BSIM-CMG FinFET cards such as ASAP7 compiled with OpenVAF), list the compiled ``.osdi``
    files in ``osdi``, set ``instance_prefix: N`` (ngspice's OSDI device letter),
    ``geometry: none`` (no BSIM4 AD/AS/PD/PS) and put per-instance parameters such as
    ``{nfin: 2}`` in ``instance_params``. The unit inverter's ``wn_um``/``wp_um`` then act as the
    width multiplier basis. Corners on such cards should use the card's own corner models
    (``delvto``/``mulu0`` are BSIM4 instance parameters). This path is emitted but not exercised in
    the test suite (no OSDI model is shipped).
    """
    path: str                      # resolved absolute path after loading
    nmos: str
    pmos: str
    label: str
    source: str
    sha256: str = ""               # if given, checked when the card text is read
    extra_paths: tuple = ()        # further model files (e.g. a separate PMOS card), included after `path`
    extra_sha256: tuple = ()
    osdi: tuple = ()               # compiled OSDI model libraries to pre-load (ngspice >= 39)
    instance_prefix: str = "M"     # "M" for built-in MOS models, "N" for OSDI devices
    geometry: str = "bsim4"        # "bsim4": emit AD/AS/PD/PS from the unit inverter; "none": omit
    instance_params: Dict[str, float] = field(default_factory=dict)
    comparison_only: bool = False

    @property
    def files(self) -> tuple:
        return (self.path,) + tuple(self.extra_paths)

    def text(self) -> str:
        """All model files, each checked against its sha256 when the preset gives one."""
        out = []
        sums = (self.sha256,) + tuple(self.extra_sha256) + ("",) * len(self.extra_paths)
        for f, want in zip(self.files, sums):
            p = Path(f)
            if not p.is_file():
                raise FileNotFoundError(f"model card {f!r} not found{_fetch_hint(p)}")
            data = p.read_bytes()
            if want and hashlib.sha256(data).hexdigest() != want:
                raise ValueError(f"model card {p.name}: sha256 {hashlib.sha256(data).hexdigest()} does not match "
                                 f"the preset's {want}")
            out.append(data.decode())
        return "\n".join(out)


def _fetch_hint(p: Path) -> str:
    if p.suffix == ".pm" and p.parent in (CARDS_DIR, fetched_cards_dir()):
        return ("; the PTM cards are not redistributed with this repository: fetch them with "
                "`python -m silicon.fetch_cards` (downloads from the VTR mirror and checks their sha256)")
    return ""


def card_available(paths) -> bool:
    """True when every model file of a card is present (the PTM cards must be fetched first)."""
    return all(Path(f).is_file() for f in paths)


def card_digest(paths) -> str:
    """sha256 over the bytes of every model file of a card, in order."""
    h = hashlib.sha256()
    for f in paths:
        p = Path(f)
        if not p.is_file():
            raise FileNotFoundError(f"model card {f!r} not found{_fetch_hint(p)}")
        h.update(p.read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class UnitInverter:
    """Geometry of the 1x inverter every netlist is built from. This *defines* the unit; all
    analytical units (R, C, leakage) are then measured for it by silicon.calibrate."""
    wn_um: float
    wp_um: float
    l_um: float
    diff_ext_um: float              # source/drain diffusion length (for AD/AS/PD/PS)
    source: str = ""


@dataclass(frozen=True)
class DeviceUnits:
    """Analytical abstraction of the unit inverter (Elmore + alpha-power law), fitted to SPICE by
    silicon.calibrate over [fit_vdd_min, fit_vdd_max]; the models refuse to extrapolate outside it."""
    fo4_ps: float                   # FO4 delay at vdd_nom, TT
    c_in_ff: float                  # unit inverter input capacitance (Miller included)
    gamma: float                    # C_diffusion / C_gate (from the FO2/FO4 delay slope)
    i_leak_na: float                # unit-inverter leakage at vdd_nom (average of input low/high)
    alpha: float                    # alpha-power-law exponent (fit)
    vth_n: float                    # alpha-power-law threshold (fit parameter, not the card's vth0)
    vth_p: float
    leak_dibl_per_v: float          # leakage ~ (V/Vnom) * exp(-k (Vnom - V)) (fit)
    short_circuit_frac: float       # measured switching energy / (C_out V^2) - 1 of the FO4 stage (fast edges)
    crowbar_fj_per_ps: float        # short-circuit energy scale k: per unit inverter per ps of input-edge time constant
    crowbar_load_c: float           # output-load constant c of the short-circuit term (see TechSpec.crowbar_fj)
    fit_vdd_min: float
    fit_vdd_max: float
    fit_rms_rel: Dict[str, float] = field(default_factory=dict)   # residuals of each fit
    source: str = ""

    @property
    def r_unit_ohm(self) -> float:
        return 1e3 * self.fo4_ps / (ELMORE * (self.gamma + 4.0) * self.c_in_ff)


@dataclass(frozen=True)
class MetalLayer:
    """On-chip routing layer geometry and per-um parasitics. Geometry may be unknown (None) when the
    source gives only R and C; then lane density per mm of edge cannot be derived for that layer.

    With a ``fastercap`` block ({layer: <metal name in the extraction>, environment: between | below |
    substrate}) the loader reads c_gnd and c_coup_each from vlsr.backends.fastercap.wire_capacitance_per_mm
    at this layer's own width and spacing (pitch - width): ground = everything but the two adjacent lines,
    coupling = to one adjacent line (Miller-scaled by the link model)."""
    name: str
    r_ohm_per_um: float
    c_gnd_ff_per_um: float
    c_coup_each_ff_per_um: float    # coupling to ONE neighbour
    tcr_per_k: float                # resistance temperature coefficient
    pitch_um: Optional[float] = None
    width_um: Optional[float] = None
    thickness_um: Optional[float] = None
    fastercap: Dict[str, Any] = field(default_factory=dict)   # extraction the C values came from (+ its source)
    source: str = ""

    @property
    def c_total_ff_per_um(self) -> float:
        """Total capacitance with two quiet neighbours."""
        return self.c_gnd_ff_per_um + 2.0 * self.c_coup_each_ff_per_um

    def c_eff_ff_per_um(self, miller: float) -> float:
        """Switched capacitance with Miller factor `miller` on both neighbours (0 same, 1 quiet, 2 opposite)."""
        return self.c_gnd_ff_per_um + 2.0 * miller * self.c_coup_each_ff_per_um


@dataclass(frozen=True)
class BondParasitics:
    """Lumped parasitics of one vertical die-to-die connection at a given pitch."""
    pitch_um: float
    kind: str                       # "hybrid_bond" or "microbump"
    r_bond_ohm: float
    c_self_ff: float                # pad + vertical stub (+ ESD) to ground
    c_coup_axial_ff: float          # to each of 4 axial neighbours
    c_coup_diag_ff: float           # to each of 4 diagonal neighbours
    stub_len_um: float              # landing-metal stub length

    @property
    def c_total_quiet_ff(self) -> float:
        return self.c_self_ff + 4.0 * self.c_coup_axial_ff + 4.0 * self.c_coup_diag_ff


@dataclass(frozen=True)
class BondModel:
    """Parametric vertical-link parasitics, all coefficients from YAML.

    R = r_ref_ohm * (r_ref_pitch_um / max(p, pitch_floor_um)) ** r_exponent
    C_self = c_self_a_ff + c_self_b_ff_per_um * p
    C_axial = c_axial_a_ff + c_axial_b_ff_um / max(p, pitch_floor_um)
    C_diag = c_diag_over_axial * C_axial
    stub = stub_len_over_pitch * p  (on `landing_layer`)
    """
    kind: str
    r_ref_ohm: float
    pitch_min_um: float
    pitch_max_um: float
    stub_len_over_pitch: float
    landing_layer: str
    r_ref_pitch_um: float = 1.0            # (defaults below are identities: no pitch dependence)
    r_exponent: float = 0.0
    c_self_a_ff: float = 0.0
    c_self_b_ff_per_um: float = 0.0
    c_axial_a_ff: float = 0.0
    c_axial_b_ff_um: float = 0.0
    c_diag_over_axial: Optional[float] = None
    c_diag_ff: Optional[float] = None      # one of c_diag_ff / c_diag_over_axial is required
    pitch_floor_um: Optional[float] = None  # clamp used by the 1/p terms (required if they are used)
    # Tabulated capacitances (e.g. a field solution): when given they replace the C formula above and are
    # interpolated linearly in log(pitch) inside the table only.
    table_pitch_um: tuple = ()
    table_c_self_ff: tuple = ()             # to ground + every neighbour beyond the 8 nearest
    table_c_axial_ff: tuple = ()            # each of the 4 edge neighbours
    table_c_diag_ff: tuple = ()             # each of the 4 diagonal neighbours
    # A table solved in vacuum is scaled by the relative permittivity of the dielectric it is embedded in
    # (exact for a homogeneous dielectric); `dielectric` names it.
    table_eps_r: Optional[float] = None     # required with a table (1 for a table already in its dielectric)
    dielectric: str = ""
    # Field-solved capacitance read from vlsr.backends.fastercap at the requested pitch instead of a
    # table: {structure: microbump | hybrid_bond, family, dielectric, and bump_ratio + bump_height_um
    # (microbump) or pad_ratio + pad_thickness_um (hybrid_bond)}. Its source string is added to `source`.
    fastercap: Optional[Dict[str, Any]] = None
    source: str = ""

    def _table(self, pitch_um: float) -> Tuple[float, float, float]:
        ps = self.table_pitch_um
        if not (ps[0] <= pitch_um <= ps[-1]):
            raise ValueError(f"{self.kind} pitch {pitch_um} um outside the tabulated range [{ps[0]}, {ps[-1]}] um")
        i = max(j for j in range(len(ps)) if ps[j] <= pitch_um)
        if i == len(ps) - 1:
            return self.table_c_self_ff[i], self.table_c_axial_ff[i], self.table_c_diag_ff[i]
        w = (math.log(pitch_um) - math.log(ps[i])) / (math.log(ps[i + 1]) - math.log(ps[i]))
        lin = lambda col: col[i] + w * (col[i + 1] - col[i])
        return lin(self.table_c_self_ff), lin(self.table_c_axial_ff), lin(self.table_c_diag_ff)

    def parasitics(self, pitch_um: float, scale: float = 1.0) -> BondParasitics:
        if not (self.pitch_min_um <= pitch_um <= self.pitch_max_um):
            raise ValueError(
                f"{self.kind} pitch {pitch_um} um outside the model's range "
                f"[{self.pitch_min_um}, {self.pitch_max_um}] um"
            )
        if self.table_pitch_um or self.fastercap:
            if (self.r_exponent) and self.pitch_floor_um is None:
                raise ValueError(f"{self.kind} model uses a 1/pitch R term but has no pitch_floor_um")
            pf = max(pitch_um, self.pitch_floor_um or 0.0)
            r = self.r_ref_ohm * (self.r_ref_pitch_um / pf) ** self.r_exponent
            if self.fastercap:
                c_self, c_ax, c_dg, _ = fastercap_vertical(tuple(sorted(self.fastercap.items())), float(pitch_um))
            else:
                if self.table_eps_r is None:
                    raise ValueError(f"{self.kind} table needs table_eps_r (the dielectric it is scaled to)")
                c_self, c_ax, c_dg = (self.table_eps_r * c for c in self._table(pitch_um))
            return BondParasitics(pitch_um=pitch_um, kind=self.kind, r_bond_ohm=r * scale, c_self_ff=c_self * scale,
                                  c_coup_axial_ff=c_ax * scale, c_coup_diag_ff=c_dg * scale,
                                  stub_len_um=self.stub_len_over_pitch * pitch_um)
        if (self.r_exponent or self.c_axial_b_ff_um) and self.pitch_floor_um is None:
            raise ValueError(f"{self.kind} model uses 1/pitch terms but has no pitch_floor_um")
        pf = max(pitch_um, self.pitch_floor_um or 0.0)
        r = self.r_ref_ohm * (self.r_ref_pitch_um / pf) ** self.r_exponent
        c_self = self.c_self_a_ff + self.c_self_b_ff_per_um * pitch_um
        c_ax = self.c_axial_a_ff + self.c_axial_b_ff_um / pf
        if self.c_diag_ff is None and self.c_diag_over_axial is None:
            raise ValueError(f"{self.kind} model needs c_diag_ff or c_diag_over_axial")
        c_dg = self.c_diag_ff if self.c_diag_ff is not None else self.c_diag_over_axial * c_ax
        return BondParasitics(
            pitch_um=pitch_um, kind=self.kind, r_bond_ohm=r * scale, c_self_ff=c_self * scale,
            c_coup_axial_ff=c_ax * scale, c_coup_diag_ff=c_dg * scale,
            stub_len_um=self.stub_len_over_pitch * pitch_um,
        )


@functools.lru_cache(maxsize=None)
def fastercap_vertical(spec: tuple, pitch_um: float) -> Tuple[float, float, float, str]:
    """(c_self, c_axial, c_diag, source) of the centre link of a field-solved 5x5 array at `pitch_um`, from
    vlsr.backends.fastercap (tables; interpolation only inside the solved grid, else it raises).
    c_self = everything but the 4 edge and 4 diagonal neighbours (ground, far field, second ring)."""
    from vlsr.backends import fastercap as fc

    s = dict(spec)
    if s["structure"] == "microbump":
        o = fc.microbump_capacitance(pitch_um, s["bump_ratio"] * pitch_um, dielectric=s["dielectric"],
                                     bump_height_um=s["bump_height_um"], family=s["family"])
    elif s["structure"] == "hybrid_bond":
        o = fc.bond_capacitance(pitch_um, s["pad_ratio"] * pitch_um, dielectric=s["dielectric"],
                                pad_thickness_um=s["pad_thickness_um"], family=s["family"])
    else:
        raise ValueError(f"fastercap structure {s['structure']!r}: use 'microbump' or 'hybrid_bond'")
    each, ring = o["c_neighbors_fF"], o["c_neighbors_sum_fF"]
    return o["c_total_fF"] - ring["edge"] - ring["diagonal"], each["edge"], each["diagonal"], o["source"]


@functools.lru_cache(maxsize=None)
def fastercap_rdl(spec: tuple) -> Dict[str, Any]:
    """Per-mm capacitance of the centre line of a field-solved RDL cross-section (vlsr.backends.fastercap)."""
    from vlsr.backends import fastercap as fc

    s = dict(spec)
    return fc.rdl_capacitance_per_mm(s["width_um"], thickness_um=s["thickness_um"], height_um=s["height_um"],
                                     dielectric=s["dielectric"], family=s["family"])


@dataclass(frozen=True)
class InterposerSpec:
    """Passive silicon interposer RDL plus the microbumps at each end.

    With an ``rdl`` block (FasterCap geometry + sheet resistance) the loader derives c_ff_per_um,
    coupling_fraction, trace_pitch_um and r_ohm_per_um from it. Without bump_c_ff / bump_r_ohm the bumps at
    each end are the tech's microbump model at the link's bump pitch."""
    r_ohm_per_um: float
    c_ff_per_um: float
    coupling_fraction: float        # share of c_ff_per_um that couples to neighbours (Miller-scaled)
    trace_pitch_um: float
    rdl_layers: int
    bump_pitch_um: float
    shoreline_depth_um: float       # depth of the bump field used for die-to-die signals
    tcr_per_k: float                # RDL resistance temperature coefficient
    bump_c_ff: Optional[float] = None   # one microbump (+ pad + ESD); None = the tech's microbump model
    bump_r_ohm: Optional[float] = None
    rdl: Dict[str, Any] = field(default_factory=dict)   # FasterCap geometry the RDL numbers were derived from
    source: str = ""

    def c_eff_ff_per_um(self, miller: float) -> float:
        return self.c_ff_per_um * ((1.0 - self.coupling_fraction) + self.coupling_fraction * miller)


@dataclass(frozen=True)
class Corner:
    """Process/temperature corner applied structurally to every netlist and analytical model.
    Defaults are identities (no shift); temperature is required."""
    name: str
    temp_c: float
    dvth_n_v: float = 0.0           # |Vth| increase, NMOS (+ = slower)
    dvth_p_v: float = 0.0           # |Vth| increase, PMOS (+ = slower)
    mulu0_n: float = 1.0            # mobility multiplier
    mulu0_p: float = 1.0
    wire_c_scale: float = 1.0
    spectre_section: str = "tt"     # corner section name in a foundry/course PDK model file
    card_paths: tuple = ()          # corner model files from the PDK, included instead of the nominal card
    source: str = ""


@dataclass(frozen=True)
class TimingSpec:
    """How a synchronous link is clocked; sets lane-rate limits and every SPICE window.

    Give the core clock either directly (``f_clk_ghz``) or as a cycle in FO4 (``cycle_fo4``).
    t_cq and t_setup are measured on the tech's flop by silicon.calibrate. The clock itself is
    ideal (no skew/jitter); a design margin is the ``clock_margin_ps`` input of characterize_link.

    ``delay_guard`` is the timing guard band of the *analytical* model, per receiver family
    (``full_swing`` also covers SerDes): an analytical link delay is multiplied by (1 + guard) before it is
    checked against the clock or turned into a lane rate. Characterize the margin
    with transistor-level simulation for the selected device and receiver. Measured
    delays do not receive this multiplier. The margin is specific to the technology and
    never inherited from a ``base:`` tech (None = not validated: analytical timing closure raises).
    """
    t_cq_fo4: float                 # launch flop clock-to-Q (measured)
    t_setup_fo4: float              # capture flop setup (measured: D -> master-latch node delay)
    clock_margin_ps: float          # skew + jitter budget of the design (0 = ideal clock)
    f_clk_ghz: Optional[float] = None
    cycle_fo4: Optional[float] = None
    fo4_ps: float = 0.0             # filled at load time from units.fo4_ps when cycle_fo4 is used
    delay_guard: Optional[Dict[str, float]] = None   # receiver family -> fractional analytical-delay guard band
    source: str = ""

    @property
    def clock_ghz(self) -> float:
        if self.f_clk_ghz:
            return self.f_clk_ghz
        if self.cycle_fo4 and self.fo4_ps:
            return 1000.0 / (self.cycle_fo4 * self.fo4_ps)
        raise ValueError("timing needs f_clk_ghz or cycle_fo4")

    @property
    def t_clk_ps(self) -> float:
        return 1000.0 / self.clock_ghz

    def guard_frac(self, receiver: str) -> float:
        """Analytical-delay guard band for a receiver family ("serdes" uses "full_swing")."""
        fam = "full_swing" if receiver == "serdes" else receiver
        if not self.delay_guard or fam not in self.delay_guard:
            raise ValueError(f"no validated timing guard band (timing.delay_guard.{fam}) for this tech: run "
                             "`python -m silicon.validation` on it and set the guard to at least the largest "
                             "SPICE-over-analytical delay excess it reports (or use calibrate='spice')")
        return float(self.delay_guard[fam])


@dataclass(frozen=True)
class TechSpec:
    name: str
    node_nm: float
    vdd_nom: float
    card: DeviceCard
    unit_inv: UnitInverter
    units: DeviceUnits
    metal: Dict[str, MetalLayer]
    roles: Dict[str, str]
    hybrid_bond: BondModel
    microbump: BondModel
    interposer: InterposerSpec
    corners: Dict[str, Corner]
    timing: TimingSpec
    circuits: Dict[str, Dict[str, Any]]
    link_defaults: Dict[str, Any] = field(default_factory=dict)   # default activity / miller for derived links
    calibration_vdds: tuple = ()      # supply points silicon.calibrate fits the alpha-power law over (descending)
    assumptions: Dict[str, Dict[str, str]] = field(default_factory=dict)   # record path -> {field: justification}
    legacy: Dict[str, Any] = field(default_factory=dict)
    calibration: Dict[str, Any] = field(default_factory=dict)   # fit report of the measured values
    label: str = ""
    source: str = ""
    path: str = ""

    # ---------------- lookups ----------------
    def layer(self, name: str) -> MetalLayer:
        try:
            return self.metal[name]
        except KeyError as e:
            raise KeyError(f"tech {self.name!r} has no metal layer {name!r}; have {sorted(self.metal)}") from e

    def corner(self, name: str) -> Corner:
        name = {"TT_27C": "TT"}.get(name, name)
        try:
            return self.corners[name]
        except KeyError as e:
            raise KeyError(f"tech {self.name!r} has no corner {name!r}; have {sorted(self.corners)}") from e

    def circuit(self, name: str) -> Dict[str, Any]:
        try:
            return self.circuits[name]
        except KeyError as e:
            raise KeyError(f"tech {self.name!r} has no circuit block {name!r}; have {sorted(self.circuits)}") from e

    def bond_model(self, kind: str) -> BondModel:
        if kind in ("hybrid_bond", "hybrid_bond_3d"):
            return self.hybrid_bond
        if kind in ("microbump", "microbump_3d"):
            return self.microbump
        raise ValueError(f"unknown vertical link kind {kind!r}")

    # ---------------- device physics (alpha-power law) ----------------
    def check_vdd(self, vdd: float) -> None:
        u = self.units
        tol = 1e-9
        if not (u.fit_vdd_min - tol <= vdd <= u.fit_vdd_max + tol):
            raise ValueError(f"vdd={vdd} V is outside the range the {self.name} device fit covers "
                             f"[{u.fit_vdd_min}, {u.fit_vdd_max}] V; re-run silicon.calibrate over a wider range")

    def r_unit_at(self, vdd: float) -> float:
        """Effective unit-inverter resistance at `vdd` (alpha-power law around vdd_nom)."""
        self.check_vdd(vdd)
        u = self.units
        return u.r_unit_ohm * (vdd / self.vdd_nom) * ((self.vdd_nom - u.vth_n) / (vdd - u.vth_n)) ** u.alpha

    def fo4_at(self, vdd: float) -> float:
        return self.units.fo4_ps * self.r_unit_at(vdd) / self.units.r_unit_ohm

    def leak_scale(self, vdd: float) -> float:
        self.check_vdd(vdd)
        return (vdd / self.vdd_nom) * math.exp(-self.units.leak_dibl_per_v * (self.vdd_nom - vdd))

    def crowbar_fj(self, unit_size: float, tau_in_ps: float, vdd: float, tau_out_ps: Optional[float] = None) -> float:
        """Short-circuit energy of one single-pole input edge (time constant tau_in) into a stage of `unit_size` whose
        own output node has time constant tau_out, in excess of what short_circuit_frac already holds.

        Per edge and unit size the short-circuit energy is E(tau_in, tau_out) = k * tau_in * x / (x + c),
        x = tau_in / tau_out: proportional to the input edge time when the output follows the input (x large;
        Veendrick, JSSC 1984) and suppressed when the output lags it (a heavily loaded stage, x small: the device
        that turns off sees little drain voltage). k = units.crowbar_fj_per_ps and c = units.crowbar_load_c are
        fitted by silicon.calibrate on a unit inverter with fanout 4, 16 and 64 over tau_ref..16 tau_ref.
        short_circuit_frac was measured on the FO4 stage (tau_in = tau_out = tau_ref = FO4 / ln 2), so the excess
        is size * (E(tau_in, tau_out) - E(tau_ref, tau_ref)), floored at zero per stage: a faster or more heavily
        loaded stage keeps the FO4 fraction (an over-estimate the calibration report bounds) instead of going
        negative. tau_out None = the FO4 load (tau_ref). Scaled with supply as (V - Vtn - |Vtp|)^n (n from the
        tech's `crowbar` block); zero when the supply is below the two thresholds (no conduction overlap)."""
        u = self.units
        ov, ov0 = vdd - u.vth_n - u.vth_p, self.vdd_nom - u.vth_n - u.vth_p
        if ov <= 0.0 or tau_in_ps <= 0.0:
            return 0.0
        tau_ref = self.fo4_at(vdd) / ELMORE
        t_out = tau_ref if (tau_out_ps is None or tau_out_ps <= 0.0) else tau_out_ps
        n = self.circuit("crowbar")["voltage_exponent"]
        c = u.crowbar_load_c
        x = tau_in_ps / t_out
        e = tau_in_ps * x / (x + c) - tau_ref / (1.0 + c)            # x = 1 at the FO4 reference edge and load
        return max(0.0, u.crowbar_fj_per_ps * unit_size * e * (ov / ov0) ** n)

    def leak_power_uw(self, unit_sizes: float, vdd: float) -> float:
        """Static power of `unit_sizes` worth of unit inverters, in uW."""
        return unit_sizes * self.units.i_leak_na * 1e-3 * vdd * self.leak_scale(vdd)

    def with_units(self, units: DeviceUnits) -> "TechSpec":
        return dataclasses.replace(self, units=units)


# --------------------------------------------------------------------------------------
# YAML loading
# --------------------------------------------------------------------------------------

def _build(cls, data: Mapping[str, Any], where: str):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{where}: unknown fields {sorted(unknown)} (allowed: {sorted(names)})")
    return cls(**data)


_NAN = float("nan")
_UNCALIBRATED_UNITS = dict(fo4_ps=_NAN, c_in_ff=_NAN, gamma=_NAN, i_leak_na=_NAN, alpha=_NAN, vth_n=_NAN, vth_p=_NAN,
                           leak_dibl_per_v=_NAN, short_circuit_frac=_NAN, crowbar_fj_per_ps=_NAN, crowbar_load_c=_NAN,
                           fit_vdd_min=_NAN, fit_vdd_max=_NAN,
                           source="UNCALIBRATED")


def _strip_assumptions(node: Any, path: str, out: Dict[str, Dict[str, str]]) -> Any:
    """Remove `assumptions:` keys (declared, justified unsourced fields) from every record, collecting them."""
    if isinstance(node, Mapping):
        res = {}
        for k, v in node.items():
            if k == "assumptions":
                out[path or "."] = dict(v or {})
            else:
                res[k] = _strip_assumptions(v, f"{path}.{k}" if path else str(k), out)
        return res
    return node


_RDL_DERIVED = ("c_ff_per_um", "coupling_fraction", "trace_pitch_um", "r_ohm_per_um")
_WIRE_C_DERIVED = ("c_gnd_ff_per_um", "c_coup_each_ff_per_um")


@functools.lru_cache(maxsize=None)
def fastercap_wire(layer: str, width_um: float, spacing_um: float, environment: str) -> Dict[str, Any]:
    """Per-um capacitance of the centre of three parallel lines (vlsr.backends.fastercap)."""
    from vlsr.backends import fastercap as fc

    return fc.wire_capacitance_per_mm(layer, width_um, spacing_um, environment=environment)


def _metal_fields(name: str, m: Mapping[str, Any]) -> Dict[str, Any]:
    """Fill a metal layer's ground / per-neighbour capacitance from its `fastercap` block at the layer's own geometry."""
    m = dict(m)
    spec = m.get("fastercap")
    if not spec:
        return m
    clash = [k for k in _WIRE_C_DERIVED if k in m]
    if clash:
        raise ValueError(f"metal.{name}: {clash} are read from its `fastercap` block; do not also give them")
    if m.get("width_um") is None or m.get("pitch_um") is None:
        raise ValueError(f"metal.{name}: a `fastercap` block needs the layer's width_um and pitch_um")
    o = fastercap_wire(spec["layer"], float(m["width_um"]), float(m["pitch_um"]) - float(m["width_um"]),
                       spec["environment"])
    m["c_gnd_ff_per_um"] = o["c_ground_fF_per_um"]
    m["c_coup_each_ff_per_um"] = o["c_coupling_each_fF_per_um"]
    m["fastercap"] = {**dict(spec), "c_total_ff_per_um": o["c_total_fF_per_um"], "source": o["source"]}
    return m


def _interposer_fields(ip: Mapping[str, Any]) -> Dict[str, Any]:
    """Fill the RDL numbers of an interposer block from its `rdl` geometry (FasterCap table + sheet resistance):
    c = C_total per um, coupling_fraction = 1 - C_ground / C_total (all line-to-line capacitance is Miller-scaled),
    trace pitch = width + space, R = sheet resistance / width."""
    ip = dict(ip)
    rdl = ip.get("rdl")
    if not rdl:
        return ip
    clash = [k for k in _RDL_DERIVED if k in ip]
    if clash:
        raise ValueError(f"interposer: {clash} are derived from its `rdl` block; do not also give them")
    # similarity_scale lambda: the cross-section is solved at 1/lambda size (per-length capacitance of a 2D
    # cross-section is scale invariant), so substrate-sized lines use the same field-solved table.
    lam = float(rdl.get("similarity_scale", 1.0))
    if not lam >= 1.0:
        raise ValueError("interposer.rdl.similarity_scale: give a factor of at least one")
    geo = {k: (v / lam if k in ("width_um", "thickness_um", "height_um") else v)
           for k, v in rdl.items() if k in ("width_um", "thickness_um", "height_um", "dielectric", "family")}
    o = fastercap_rdl(tuple(sorted(geo.items())))
    space = (o["query"].get("space_um", geo["width_um"]) if isinstance(o.get("query"), Mapping) else geo["width_um"]) * lam
    ip["c_ff_per_um"] = o["c_total_fF_per_mm"] / 1000.0
    ip["coupling_fraction"] = 1.0 - o["c_ground_fF_per_mm"] / o["c_total_fF_per_mm"]
    ip["trace_pitch_um"] = rdl["width_um"] + space
    ip["r_ohm_per_um"] = rdl["sheet_resistance_ohm"] / rdl["width_um"]
    ip["rdl"] = {**dict(rdl), "fastercap_source": o["source"]}
    return ip


def tech_from_dict(d: Mapping[str, Any], base_dir: Union[str, Path] = PRESETS_DIR, path: str = "",
                   allow_uncalibrated: bool = False) -> TechSpec:
    assumptions: Dict[str, Dict[str, str]] = {}
    d = _strip_assumptions(dict(d), "", assumptions)
    if "units" not in d or "t_cq_fo4" not in d.get("timing", {}):
        if not allow_uncalibrated:
            raise ValueError(f"tech {d.get('name')!r} has no measured device units/timing: run "
                             f"`python -m silicon.calibrate {d.get('name')}` (writes <preset>.calibration.yaml)")
        d["units"] = dict(_UNCALIBRATED_UNITS)
        d["timing"] = {"t_cq_fo4": _NAN, "t_setup_fo4": _NAN, **d.get("timing", {})}
    d["timing"] = {k: v for k, v in d["timing"].items()}
    base = Path(base_dir)
    card = dict(d["card"])
    cpath = Path(card["path"])
    if not cpath.is_absolute():
        cpath = (base / cpath).resolve()
    card["path"] = str(cpath)
    for key in ("osdi", "extra_paths"):
        if key in card:
            card[key] = tuple(str((base / o).resolve()) if not Path(o).is_absolute() else o for o in card[key])
    for key in ("extra_sha256",):
        if key in card:
            card[key] = tuple(card[key])
    metal = {k: _build(MetalLayer, {"name": k, **_metal_fields(k, v)}, f"metal.{k}") for k, v in d["metal"].items()}
    corners = {}
    for k, v in d["corners"].items():
        v = dict(v or {})
        if "card_paths" in v:
            v["card_paths"] = tuple(str((base / o).resolve()) if not Path(o).is_absolute() else o for o in v["card_paths"])
        corners[k] = _build(Corner, {"name": k, **v}, f"corners.{k}")
    vert = {k: {kk: (tuple(vv) if kk.startswith("table_") and isinstance(vv, (list, tuple)) else vv)
                for kk, vv in v.items()}
            for k, v in d["vertical"].items()}
    spec = TechSpec(
        name=d["name"],
        node_nm=float(d["node_nm"]),
        vdd_nom=float(d["vdd_nom"]),
        card=_build(DeviceCard, card, "card"),
        unit_inv=_build(UnitInverter, d.get("unit_inverter", {}), "unit_inverter"),
        units=_build(DeviceUnits, d["units"], "units"),
        metal=metal,
        roles=dict(d.get("roles", {})),
        hybrid_bond=_build(BondModel, {"kind": "hybrid_bond", **vert["hybrid_bond"]}, "vertical.hybrid_bond"),
        microbump=_build(BondModel, {"kind": "microbump", **vert["microbump"]}, "vertical.microbump"),
        interposer=_build(InterposerSpec, _interposer_fields(d["interposer"]), "interposer"),
        corners=corners,
        timing=_build(TimingSpec, {**d["timing"], "fo4_ps": float(d["units"]["fo4_ps"])}, "timing"),
        circuits={k: dict(v) for k, v in d["circuits"].items()},
        link_defaults=dict(d["link_defaults"]),
        calibration_vdds=tuple(float(v) for v in (d.get("calibration") or {}).get("vdd_points", ())),
        assumptions=assumptions,
        legacy=dict(d.get("legacy", {})),
        calibration=dict(d.get("calibration_report", {})),
        label=d.get("label", ""),
        source=d.get("source", ""),
        path=path,
    )
    for role, layer in spec.roles.items():
        spec.layer(layer)
    spec.layer(spec.hybrid_bond.landing_layer)
    spec.layer(spec.microbump.landing_layer)
    if "TT" not in spec.corners:
        raise ValueError(f"tech {spec.name!r} must define a 'TT' corner")
    if not allow_uncalibrated or not math.isnan(spec.units.fo4_ps):
        spec.timing.clock_ghz               # raises if neither f_clk_ghz nor cycle_fo4 is given
    return spec


_CACHE: Dict[str, TechSpec] = {}


def preset_names(include_aliases: bool = True) -> list[str]:
    import yaml

    out = []
    for p in sorted(PRESETS_DIR.glob("*.yaml")):
        if p.stem.endswith(".calibration"):
            continue
        if not include_aliases and "alias" in (yaml.safe_load(p.read_text()) or {}):
            continue
        out.append(p.stem)
    return out


def _resolve_preset_path(key: str) -> Path:
    p = Path(key)
    if p.suffix not in (".yaml", ".yml"):
        p = PRESETS_DIR / f"{key}.yaml"
        if not p.is_file():
            raise FileNotFoundError(f"unknown tech preset {key!r}; presets: {preset_names()} (or give a YAML path)")
    elif not p.is_file():
        raise FileNotFoundError(f"tech YAML {key!r} not found")
    return p.resolve()


# Blocks a derived tech replaces wholesale instead of merging key by key (a new node has its own layers,
# corners, roles, card and device units; inheriting stray entries from the base would be silent mixing).
_REPLACE_BLOCKS = {"metal", "corners", "roles", "card", "units"}
# A parasitic model that defines its own capacitance replaces the base's model wholesale (no stray formula
# coefficients or numbers inherited next to a table); one that only changes e.g. landing_layer merges into it.
_MODEL_KEYS = {"hybrid_bond": ("table_pitch_um", "fastercap", "c_self_a_ff"),
               "microbump": ("table_pitch_um", "fastercap", "c_self_a_ff"),
               "interposer": ("rdl", "c_ff_per_um")}


def _deep_merge(base: Dict[str, Any], over: Mapping[str, Any], top: bool = True) -> Dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if (top and k in _REPLACE_BLOCKS) or k == "assumptions":   # a record's assumptions are its own
            out[k] = v
        elif isinstance(v, Mapping) and k in _MODEL_KEYS and any(m in v for m in _MODEL_KEYS[k]):
            out[k] = v
        elif isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(dict(out[k]), v, top=False)
        else:
            out[k] = v
    return out


def calibration_path(p: Union[str, Path]) -> Path:
    p = Path(p)
    return p.with_name(p.stem + ".calibration.yaml")


def raw_tech_dict(key: Union[str, Path], _seen: tuple = (), with_calibration: bool = True) -> Dict[str, Any]:
    """The YAML of a tech with `base:` inheritance resolved (card path made absolute) and, for the requested
    tech only (never its bases), its generated ``<name>.calibration.yaml`` merged in."""
    import yaml

    p = _resolve_preset_path(str(key))
    if p in _seen:
        raise ValueError(f"circular `base:` chain through {p}")
    d = yaml.safe_load(p.read_text()) or {}
    if "alias" in d:                      # `alias: <preset>`: this name is another preset (e.g. 45nm -> a default)
        return raw_tech_dict(d["alias"], _seen + (p,), with_calibration)

    def absolute(x: str) -> str:
        return x if Path(x).is_absolute() else str((p.parent / x).resolve())

    if "card" in d:
        c = dict(d["card"])
        if "path" in c:
            c["path"] = resolve_card_file(absolute(c["path"]))
        if "extra_paths" in c:
            c["extra_paths"] = [resolve_card_file(absolute(x)) for x in c["extra_paths"]]
        d["card"] = c
    for cname, cv in (d.get("corners") or {}).items():
        if cv and "card_paths" in cv:
            d["corners"][cname] = dict(cv, card_paths=[absolute(x) for x in cv["card_paths"]])
    for bname, bv in (d.get("circuits") or {}).items():
        if isinstance(bv, dict) and "cell_netlist" in bv:
            d["circuits"][bname] = dict(bv, cell_netlist=absolute(bv["cell_netlist"]))
    base = d.pop("base", None)
    if base:
        own_guard = "delay_guard" in (d.get("timing") or {})
        bkey = base if Path(str(base)).suffix not in (".yaml", ".yml") or Path(str(base)).is_absolute() \
            else str((p.parent / str(base)).resolve())
        base_d = raw_tech_dict(bkey, _seen + (p,), with_calibration=False)
        d = _deep_merge(base_d, d)
        if not own_guard and "timing" in d:
            # the analytical timing guard band is validated per tech (card, metal, circuits): never inherited
            d["timing"] = {k: v for k, v in d["timing"].items() if k != "delay_guard"}
    fs = (d.get("circuits") or {}).get("full_swing")
    if isinstance(fs, Mapping) and fs.get("rx_load") == "capture_flop_d_pin":
        # measured by silicon.calibrate (calibration file); never a typed-in or inherited number
        d["circuits"]["full_swing"] = {k: v for k, v in fs.items() if k != "rx_load_ff"}
    cal = calibration_path(p)
    if with_calibration and cal.is_file():
        c = yaml.safe_load(cal.read_text()) or {}
        files = [d["card"]["path"]] + list(d["card"].get("extra_paths", []))
        # A card that is not redistributed (PTM) may be absent: the analytical model then uses the stored
        # calibration, which the preset's per-file card.sha256 pins; SPICE paths raise until it is fetched.
        if c.get("card_sha256") and card_available(files) and c["card_sha256"] != card_digest(files):
            raise ValueError(f"{cal.name} was measured on a different card than {p.name} uses; re-run silicon.calibrate")
        for k in ("units", "timing", "circuits", "calibration_report"):
            if k not in c:
                continue
            if k == "units":
                d[k] = c[k]
            elif k == "circuits":
                for blk, vals in c[k].items():
                    old = dict(d.setdefault("circuits", {}).get(blk, {}))
                    src = " | ".join(x for x in (old.get("source"), vals.get("source")) if x)
                    d["circuits"][blk] = {**old, **vals, "source": src}
            else:
                old = dict(d.get(k, {}))
                src = " | ".join(x for x in (old.get("source"), c[k].get("source")) if x)
                d[k] = {**old, **c[k], "source": src}
    return d


def load_tech(tech: Union[str, Path, TechSpec], allow_uncalibrated: bool = False) -> TechSpec:
    """Load a TechSpec from a preset name (``"45nm"``), a YAML path, or pass one through.

    A tech YAML may start with ``base: <preset or path>`` and override only what differs
    (e.g. a new card and metal stack on top of the 45nm circuit constants).
    """
    if isinstance(tech, TechSpec):
        return tech
    if hasattr(tech, "to_spec"):           # legacy Tech45nm wrapper
        return tech.to_spec()               # type: ignore[union-attr]
    key = str(tech)
    if not key:
        raise ValueError("no technology given: set `tech:` in the hardware YAML (a preset name such as "
                         f"{preset_names()} or a path to a tech YAML)")
    package = _active_package_technology()
    ck = f"{key}|{allow_uncalibrated}" + (f"|package={package}" if package else "")
    if ck in _CACHE:
        return _CACHE[ck]
    p = _resolve_preset_path(key)
    # allow_uncalibrated is for (re)calibration: it loads the definitions without the measured calibration file
    raw = raw_tech_dict(key, with_calibration=not allow_uncalibrated)
    if package:
        # A design that names hardware.package.technology prices its package wiring, bump field and bond on that
        # technology's geometry (vlsr.package_technology), with the process's devices unchanged.
        from vlsr.package_technology import tech_overlay

        raw = tech_overlay(raw, package)
    spec = tech_from_dict(raw, base_dir=p.parent, path=str(p), allow_uncalibrated=allow_uncalibrated)
    _CACHE[ck] = spec
    return spec


def _active_package_technology():
    try:
        from vlsr.package_technology import current
    except ImportError:          # silicon used without the vlsr package
        return None
    return current()


def clear_cache() -> None:
    _CACHE.clear()
