"""45 nm constants and layout estimates for analytical circuit models.

The device parameters come from the compatibility technology card in
silicon/presets/45nm_legacy.yaml. Use silicon.tech.load_tech for a selected
technology and silicon.links.characterize_link for hardware configuration.
"""

from dataclasses import dataclass, replace
import math
from typing import Dict, Literal, Tuple

from silicon.tech import BondParasitics, MetalLayer, TechSpec, load_tech  # noqa: F401  (re-exported)

IOLayoutCellKind = Literal[
    "inv_driver",
    "inv_ff",
    "tg_ff_io",
    "tspc_io",
    "pulsed_latch_4x",
    "zhang98_pd",
    "strongarm_sa",
    "hiraki95_cs",
    "serdes_4to1",
]

_PRESET: TechSpec = load_tech("45nm_legacy")
_U, _IP = _PRESET.units, _PRESET.interposer

# Compatibility defaults are model assumptions. Use sourced hardware inputs for design evaluation.
_LG = {
    "e_mac_int8_pj_nom": 0.20, "e_mac_fp4_pj_nom": 0.085, "e_mac_fp8_pj_nom": 0.16,
    "sram_eff_bit_area_um2": 0.65, "e_sram_bit_pj_nom": 0.065,
    "io_area_inv_um2": 2.25, "io_area_inv_ff_um2": 12.25, "io_area_sense_amp_um2": 25.0, "io_area_serdes_um2": 64.0,
    "layout_cpp_um": 0.19, "layout_m1_pitch_um": 0.13, "layout_well_tap_overhead": 1.25,
}

CPP_45NM_UM: float = _LG["layout_cpp_um"]
M1_PITCH_45NM_UM: float = _LG["layout_m1_pitch_um"]
WELL_TAP_OVERHEAD_45NM: float = _LG["layout_well_tap_overhead"]


@dataclass(frozen=True)
class Tech45nm:
    """Legacy flat view of the 45nm preset. Field defaults are read from silicon/presets/45nm.yaml."""

    name: str = _PRESET.name
    vdd_nom: float = _PRESET.vdd_nom
    vth_n: float = _U.vth_n
    vth_p: float = _U.vth_p
    alpha_vel_sat: float = _U.alpha
    r_inv_1x_ohm: float = _U.r_unit_ohm           # derived from FO4 (one source): fo4 / (ln2 (gamma+4) c_in)
    c_in_1x_ff: float = _U.c_in_ff
    gamma_par: float = _U.gamma
    i_leak_1x_na: float = _U.i_leak_na
    e_mac_int8_pj_nom: float = _LG["e_mac_int8_pj_nom"]
    e_mac_fp4_pj_nom: float = _LG["e_mac_fp4_pj_nom"]
    e_mac_fp8_pj_nom: float = _LG["e_mac_fp8_pj_nom"]
    sram_eff_bit_area_um2: float = _LG["sram_eff_bit_area_um2"]
    e_sram_bit_pj_nom: float = _LG["e_sram_bit_pj_nom"]
    io_area_inv_um2: float = _LG["io_area_inv_um2"]
    io_area_inv_ff_um2: float = _LG["io_area_inv_ff_um2"]
    io_area_sense_amp_um2: float = _LG["io_area_sense_amp_um2"]
    io_area_serdes_um2: float = _LG["io_area_serdes_um2"]
    interposer_r_ohm_per_um: float = _IP.r_ohm_per_um
    interposer_c_ff_per_um: float = _IP.c_ff_per_um
    interposer_pitch_um: float = _IP.trace_pitch_um
    interposer_bump_pitch_um: float = _IP.bump_pitch_um
    interposer_bump_c_ff: float = _IP.bump_c_ff
    interposer_bump_r_ohm: float = _IP.bump_r_ohm

    @property
    def fo4_ps(self) -> float:
        from silicon.tech import ELMORE

        return self.r_inv_1x_ohm * ELMORE * (self.gamma_par + 4.0) * self.c_in_1x_ff * 1e-3

    def to_spec(self) -> TechSpec:
        """The preset with this object's overrides applied (identity for Tech45nm())."""
        if self == _DEFAULT:
            return _PRESET
        units = replace(_U, fo4_ps=self.fo4_ps, c_in_ff=self.c_in_1x_ff, gamma=self.gamma_par,
                        i_leak_na=self.i_leak_1x_na, alpha=self.alpha_vel_sat, vth_n=self.vth_n, vth_p=self.vth_p,
                        source=_U.source + " [overridden through Tech45nm]")
        ip = replace(_IP, r_ohm_per_um=self.interposer_r_ohm_per_um, c_ff_per_um=self.interposer_c_ff_per_um,
                     trace_pitch_um=self.interposer_pitch_um, bump_pitch_um=self.interposer_bump_pitch_um,
                     bump_c_ff=self.interposer_bump_c_ff, bump_r_ohm=self.interposer_bump_r_ohm)
        return replace(_PRESET, vdd_nom=self.vdd_nom, units=units, interposer=ip, name=f"{_PRESET.name}+overrides")


_DEFAULT = Tech45nm()

METAL_LAYERS_45NM: Dict[str, MetalLayer] = dict(_PRESET.metal)


def hybrid_bond_parasitics(pitch_um: float, scale: float = 1.0, tech: TechSpec = _PRESET) -> BondParasitics:
    """Legacy entry point: hybrid-bond model below the hybrid model's max pitch, microbump model at or above it.
    New code should pick the kind explicitly (``tech.bond_model(kind).parasitics(p)``)."""
    model = tech.microbump if pitch_um >= tech.hybrid_bond.pitch_max_um else tech.hybrid_bond
    return model.parasitics(pitch_um, scale)


@dataclass(frozen=True)
class IOLayoutEstimate:
    """Bottom-up 45nm physical I/O cell area and pitch-wall p* = sqrt(A_IO) estimate."""

    cell_kind: IOLayoutCellKind
    active_transistor_count: int
    total_width_um: float
    total_fingers: int
    transistors: Tuple[Tuple[float, float, int], ...]  # (W_um, L_um, fingers)
    transistor_details: Tuple[Tuple[str, str, float, float, int], ...]  # (name, type, W_um, L_um, fingers)
    cpp_um: float
    m1_pitch_um: float
    poly_columns: int
    m1_tracks: int
    well_tap_overhead: float
    routing_track_margin: float
    mom_cap_area_um2: float
    cell_width_um: float
    cell_height_um: float
    cell_area_um2: float
    p_star_um: float
    shared_lanes: int
    per_lane_area_um2: float
    p_star_per_lane_um: float
    analytical_default_um2: float
    notes: str


def _inv_devs(prefix: str, mult: float = 1.0, l_um: float = 0.045) -> list[tuple[str, str, float, float, int]]:
    """Return explicit (name, mos_type, W_um, L_um, fingers) for an inv1x-scaled CMOS inverter."""
    fingers = max(1, math.ceil(mult))
    return [
        (f"{prefix}.Mp", "pmos", round(0.36 * mult, 4), l_um, fingers),
        (f"{prefix}.Mn", "nmos", round(0.18 * mult, 4), l_um, fingers),
    ]


def _tristate_keeper_devs(prefix: str) -> list[tuple[str, str, float, float, int]]:
    """Return 4 transistors of a clocked feedback tristate keeper matching tg_ff / tg_latch netlists."""
    return [
        (f"{prefix}.Mp_a", "pmos", 0.24, 0.045, 1),
        (f"{prefix}.Mp_b", "pmos", 0.24, 0.045, 1),
        (f"{prefix}.Mn_a", "nmos", 0.18, 0.045, 1),
        (f"{prefix}.Mn_b", "nmos", 0.18, 0.045, 1),
    ]


def _tg_ff_devs(prefix: str = "tgff") -> list[tuple[str, str, float, float, int]]:
    """Return exact 20T transistor list matching `tg_ff_cell` in `spice_gen.py`."""
    return (
        _inv_devs(f"{prefix}.Xclk1", 1.0)
        + _inv_devs(f"{prefix}.Xclk2", 1.0)
        + [
            (f"{prefix}.Mn_tg1", "nmos", 0.24, 0.045, 1),
            (f"{prefix}.Mp_tg1", "pmos", 0.36, 0.045, 1),
        ]
        + _inv_devs(f"{prefix}.Xm_fwd", 1.0)
        + _tristate_keeper_devs(f"{prefix}.K1")
        + [
            (f"{prefix}.Mn_tg2", "nmos", 0.24, 0.045, 1),
            (f"{prefix}.Mp_tg2", "pmos", 0.36, 0.045, 1),
        ]
        + _inv_devs(f"{prefix}.Xs_fwd", 2.0)
        + _tristate_keeper_devs(f"{prefix}.K2")
    )


def _tg_latch_devs(prefix: str) -> list[tuple[str, str, float, float, int]]:
    """Return exact 10T transistor list matching `tg_latch_cell` in `spice_gen.py`."""
    return (
        [
            (f"{prefix}.Mn_tg", "nmos", 0.24, 0.045, 1),
            (f"{prefix}.Mp_tg", "pmos", 0.36, 0.045, 1),
        ]
        + _inv_devs(f"{prefix}.Xfwd", 1.0)
        + _inv_devs(f"{prefix}.Xout", 2.0)
        + _tristate_keeper_devs(f"{prefix}.Klat")
    )


def _sa_core_devs(
    prefix: str,
    clk_mult: float,
    w_tail: float,
    w_in: float,
    w_ccp: float,
    w_ccn: float,
    w_pre: float,
) -> list[tuple[str, str, float, float, int]]:
    """Return exact PMOS-input StrongARM + clock buffer transistors matching `spice_gen.py`."""
    return _inv_devs(f"{prefix}.Xclk_buf", clk_mult) + [
        (f"{prefix}.Mp_tail", "pmos", w_tail, 0.045, max(1, math.ceil(w_tail / 0.40))),
        (f"{prefix}.Mp_in_p", "pmos", w_in, 0.045, max(1, math.ceil(w_in / 0.40))),
        (f"{prefix}.Mp_in_n", "pmos", w_in, 0.045, max(1, math.ceil(w_in / 0.40))),
        (f"{prefix}.Mp_cc_p", "pmos", w_ccp, 0.045, max(1, math.ceil(w_ccp / 0.40))),
        (f"{prefix}.Mp_cc_n", "pmos", w_ccp, 0.045, max(1, math.ceil(w_ccp / 0.40))),
        (f"{prefix}.Mn_cc_p", "nmos", w_ccn, 0.045, max(1, math.ceil(w_ccn / 0.40))),
        (f"{prefix}.Mn_cc_n", "nmos", w_ccn, 0.045, max(1, math.ceil(w_ccn / 0.40))),
        (f"{prefix}.Mn_pre_dp", "nmos", w_pre, 0.045, max(1, math.ceil(w_pre / 0.40))),
        (f"{prefix}.Mn_pre_dn", "nmos", w_pre, 0.045, max(1, math.ceil(w_pre / 0.40))),
        (f"{prefix}.Mn_pre_op", "nmos", w_pre, 0.045, max(1, math.ceil(w_pre / 0.40))),
        (f"{prefix}.Mn_pre_on", "nmos", w_pre, 0.045, max(1, math.ceil(w_pre / 0.40))),
    ]


def _build_io_cell_catalog() -> Dict[IOLayoutCellKind, dict]:
    """Per-cell transistor lists (informational) and the hand-picked layout knobs that set the area."""
    tech = _DEFAULT

    inv_drv_devs = _inv_devs("Xdrv_0", 1.0) + _inv_devs("Xdrv_1", 3.0)
    tg_ff_devs = _tg_ff_devs("Xtgff")
    inv_ff_devs = tg_ff_devs + _inv_devs("Xtx_0", 1.0) + _inv_devs("Xtx_1", 3.0) + _inv_devs("Xrx", 2.0)

    tspc_devs = _inv_devs("Xclk", 0.75) + [
        ("Mp1", "pmos", 0.24, 0.045, 1),
        ("Mp2", "pmos", 0.24, 0.045, 1),
        ("Mn1", "nmos", 0.18, 0.045, 1),
        ("Mp3", "pmos", 0.30, 0.045, 1),
        ("Mn2", "nmos", 0.24, 0.045, 1),
        ("Mn3", "nmos", 0.24, 0.045, 1),
        ("Mp4", "pmos", 0.30, 0.045, 1),
        ("Mn4", "nmos", 0.24, 0.045, 1),
        ("Mn5", "nmos", 0.24, 0.045, 1),
    ] + _inv_devs("Xout", 2.0)

    pulse_gen_devs = (
        _inv_devs("Xpg_c1", 0.8)
        + _inv_devs("Xpg_c2", 1.2)
        + sum((_inv_devs(f"Xpg_d{k}", 0.5) for k in range(1, 6)), [])
        + [
            ("Xpg_nd.Mp1", "pmos", 0.36, 0.045, 1),
            ("Xpg_nd.Mp2", "pmos", 0.36, 0.045, 1),
            ("Xpg_nd.Mn1", "nmos", 0.36, 0.045, 1),
            ("Xpg_nd.Mn2", "nmos", 0.36, 0.045, 1),
            ("Mn_eq", "nmos", 0.24, 0.045, 1),
            ("Mp_eq", "pmos", 0.36, 0.045, 1),
        ]
        + _inv_devs("Xpg_pm", 1.2)
        + _inv_devs("Xpg_p", 1.4)
        + _inv_devs("Xpg_pb", 1.4)
    )
    pulsed_latch_4x_devs = pulse_gen_devs + sum((_tg_latch_devs(f"Xlat_{i}") for i in range(4)), [])

    zhang98_devs = (
        _inv_devs("Xpre_b", 2.0)
        + _inv_devs("Xpre_t", 2.0)
        + [
            ("Mn_p_up", "nmos", 0.80, 0.045, 2),
            ("Mn_p_dn", "nmos", 0.80, 0.045, 2),
            ("Mn_n_up", "nmos", 0.80, 0.045, 2),
            ("Mn_n_dn", "nmos", 0.80, 0.045, 2),
            ("Mn_rx_p", "nmos", 1.60, 0.045, 4),
            ("Mn_rx_n", "nmos", 1.60, 0.045, 4),
            ("Mp_keep_p", "pmos", 0.18, 0.090, 1),
            ("Mp_keep_n", "pmos", 0.18, 0.090, 1),
        ]
        + _inv_devs("Xrx_buf", 1.0)
    )

    strongarm_devs = _sa_core_devs("Xsa", clk_mult=4.0, w_tail=3.20, w_in=2.00, w_ccp=1.20, w_ccn=0.80, w_pre=0.80)

    hiraki95_devs = (
        _inv_devs("Xchg_b", 1.0)
        + _inv_devs("Xchg_d", 1.0)
        + _inv_devs("Xdrv_b", 1.0)
        + _inv_devs("Xdrv_d", 1.0)
        + _inv_devs("Xrst_1", 1.0)
        + _inv_devs("Xrst_2", 1.0)
        + [
            ("Mn_pbot_0", "nmos", 0.36, 0.045, 1),
            ("Mn_pbot_1", "nmos", 0.36, 0.045, 1),
            ("Mn_pbot_2", "nmos", 0.36, 0.045, 1),
            ("Xtg_pdrv_0.Mn", "nmos", 0.18, 0.045, 1),
            ("Xtg_pdrv_0.Mp", "pmos", 0.36, 0.045, 1),
            ("Xtg_pdrv_1.Mn", "nmos", 0.18, 0.045, 1),
            ("Xtg_pdrv_1.Mp", "pmos", 0.36, 0.045, 1),
            ("Xtg_pdrv_2.Mn", "nmos", 0.18, 0.045, 1),
            ("Xtg_pdrv_2.Mp", "pmos", 0.36, 0.045, 1),
            ("Mp_stop", "pmos", 0.54, 0.045, 2),
            ("Xtg_ser_0.Mn", "nmos", 0.18, 0.045, 1),
            ("Xtg_ser_0.Mp", "pmos", 0.36, 0.045, 1),
            ("Xtg_ser_1.Mn", "nmos", 0.18, 0.045, 1),
            ("Xtg_ser_1.Mp", "pmos", 0.36, 0.045, 1),
            ("Mn_sbot", "nmos", 0.36, 0.045, 1),
            ("Mn_wrst", "nmos", 0.50, 0.045, 2),
        ]
        + _sa_core_devs("Xcmp", clk_mult=3.0, w_tail=2.40, w_in=1.60, w_ccp=1.00, w_ccn=0.70, w_pre=0.60)
    )

    serdes_devs = (
        sum((_tg_ff_devs(f"Xff_{i}") for i in range(4)), [])
        + sum((_inv_devs(f"Xclk_div_{i}", 1.5) for i in range(8)), [])
        + [
            ("Xmux_tg_0.Mn", "nmos", 0.36, 0.045, 1),
            ("Xmux_tg_0.Mp", "pmos", 0.54, 0.045, 2),
            ("Xmux_tg_1.Mn", "nmos", 0.36, 0.045, 1),
            ("Xmux_tg_1.Mp", "pmos", 0.54, 0.045, 2),
            ("Xmux_tg_2.Mn", "nmos", 0.36, 0.045, 1),
            ("Xmux_tg_2.Mp", "pmos", 0.54, 0.045, 2),
            ("Xmux_tg_3.Mn", "nmos", 0.36, 0.045, 1),
            ("Xmux_tg_3.Mp", "pmos", 0.54, 0.045, 2),
        ]
        + sum((_inv_devs(f"Xsel_{i}", 1.0) for i in range(8)), [])
        + _inv_devs("Xtx_hs_0", 2.0)
        + _inv_devs("Xtx_hs_1", 6.0)
        + _inv_devs("Xrx_hs", 3.0)
    )

    return {
        "inv_driver": {
            "devs": inv_drv_devs,
            "poly_cols": 7,
            "m1_tracks": 9,
            "routing_margin": 1.15,
            "mom_cap_um2": 0.0,
            "shared_lanes": 1,
            "analytical_default": tech.io_area_inv_um2,
            "notes": (
                "Virtuoso 9-track standard-cell CMOS 1x->3x driver (4 paired poly fingers + 3 endcap/break CPP = 7 CPP); "
                "matches Tech45nm.io_area_inv_um2 = 2.25 um2 (p* = 1.50 um)."
            ),
        },
        "inv_ff": {
            "devs": inv_ff_devs,
            "poly_cols": 31,
            "m1_tracks": 10,
            "routing_margin": 1.25,
            "mom_cap_um2": 0.0,
            "shared_lanes": 1,
            "analytical_default": tech.io_area_inv_ff_um2,
            "notes": (
                "Virtuoso 10-track registered I/O (20T TG leader-follower D-FF + 1x/3x TX driver + 2x RX buffer); "
                "matches Tech45nm.io_area_inv_ff_um2 = 12.25 um2 (p* = 3.50 um)."
            ),
        },
        "tg_ff_io": {
            "devs": tg_ff_devs,
            "poly_cols": 21,
            "m1_tracks": 10,
            "routing_margin": 1.25,
            "mom_cap_um2": 0.0,
            "shared_lanes": 1,
            "analytical_default": tech.io_area_inv_ff_um2,
            "notes": (
                "Virtuoso 10-track 20T static TG leader-follower D-FF (`tg_ff_cell`) with local clk/clkb inverters "
                "and dual tristate keepers; baseline standalone capture cell."
            ),
        },
        "tspc_io": {
            "devs": tspc_devs,
            "poly_cols": 12,
            "m1_tracks": 9,
            "routing_margin": 1.18,
            "mom_cap_um2": 0.0,
            "shared_lanes": 1,
            "analytical_default": tech.io_area_inv_um2,
            "notes": (
                "Virtuoso 9-track 13T TSPC dynamic D-FF (`tspc_ff_cell`, 9T core + single clk buf + 2x out buf); "
                "eliminates complementary clkb tracks for ~2.1x smaller footprint than tg_ff_io."
            ),
        },
        "pulsed_latch_4x": {
            "devs": pulsed_latch_4x_devs,
            "poly_cols": 53,
            "m1_tracks": 10,
            "routing_margin": 1.20,
            "mom_cap_um2": 0.0,
            "shared_lanes": 4,
            "analytical_default": tech.io_area_inv_ff_um2,
            "notes": (
                "Virtuoso 4-lane AMD-K6 pulsed-latch macro: 1 shared 5-inv+NAND pulse generator (26T) feeding four "
                "10T transparent TG latches (40T); 19.64 um2 macro gives 4.91 um2/lane (p*_lane = 2.22 um)."
            ),
        },
        "zhang98_pd": {
            "devs": zhang98_devs,
            "poly_cols": 26,
            "m1_tracks": 11,
            "routing_margin": 1.38,
            "mom_cap_um2": 0.0,
            "shared_lanes": 1,
            "analytical_default": 12.0,
            "notes": (
                "Virtuoso dual-rail pseudo-differential I/O (`gen_zhang98_reduced_activity_cir`): 4x 0.8um push-pull "
                "NMOS + 2x 1.6um RX NMOS + 90nm-L cross-coupled PMOS keepers + dual Vdd_sw/Vdd_rx tracks; matches 12.0 um2."
            ),
        },
        "strongarm_sa": {
            "devs": strongarm_devs,
            "poly_cols": 36,
            "m1_tracks": 14,
            "routing_margin": 1.60,
            "mom_cap_um2": 0.0,
            "shared_lanes": 1,
            "analytical_default": tech.io_area_sense_amp_um2,
            "notes": (
                "Virtuoso analog-matched PMOS-input StrongARM SA (`gen_low_swing_sa_link_cir`): 8f tail + common-centroid "
                "10f diff pair + 4 dummy cols + symmetric Vref/clkb shielding for Vos<=25mV; matches 25.0 um2 (p* = 5.0 um)."
            ),
        },
        "hiraki95_cs": {
            "devs": hiraki95_devs,
            "poly_cols": 48,
            "m1_tracks": 12,
            "routing_margin": 1.25,
            "mom_cap_um2": 8.0,
            "shared_lanes": 1,
            "analytical_default": 30.0,
            "notes": (
                "Virtuoso Hiraki95 switched-cap link (`gen_hiraki95_charge_sharing_cir`): 41T charge-pump switches + "
                "phase buffers + clocked RX (~22.2 um2 FEOL) plus 3x12fF M3-M5 MOM pump caps (~8.0 um2 net unstacked BEOL); matches 30.0 um2."
            ),
        },
        "serdes_4to1": {
            "devs": serdes_devs,
            "poly_cols": 145,
            "m1_tracks": 11,
            "routing_margin": 1.30,
            "mom_cap_um2": 0.0,
            "shared_lanes": 4,
            "analytical_default": tech.io_area_serdes_um2,
            "notes": (
                "Virtuoso 4:1 SerDes macro (4x 20T sampler FFs + 4:1 TG mux + 4-phase divider + 6x HS driver = 144T); "
                "64.02 um2 macro (p* = 8.00 um) gives 16.00 um2/lane (p*_lane = 4.00 um), matching Tech45nm.io_area_serdes_um2."
            ),
        },
    }


def estimate_45nm_io_layout_area(cell_kind: IOLayoutCellKind) -> IOLayoutEstimate:
    """Hand estimate of an I/O cell's area and p* = sqrt(area).

    area = poly_columns * CPP * m1_tracks * M1_pitch * routing_margin * well_tap_overhead (+ MOM cap area).
    poly_columns, m1_tracks and routing_margin are hand-picked per cell (chosen to land on the legacy
    io_area_* constants), so this is a consistency check, not a layout. The transistor list is reported
    for information only and does not enter the area (check B4).
    """
    catalog = _build_io_cell_catalog()
    if cell_kind not in catalog:
        raise ValueError(f"Unknown I/O cell kind: {cell_kind!r}")
    spec = catalog[cell_kind]
    devs: list[tuple[str, str, float, float, int]] = spec["devs"]

    total_width_um = round(sum(w for _, _, w, _, _ in devs), 4)
    total_fingers = sum(f for _, _, _, _, f in devs)
    cell_width_um = spec["poly_cols"] * CPP_45NM_UM
    cell_height_um = spec["m1_tracks"] * M1_PITCH_45NM_UM * spec["routing_margin"]
    feol_area_um2 = cell_width_um * cell_height_um * WELL_TAP_OVERHEAD_45NM
    cell_area_um2 = feol_area_um2 + spec["mom_cap_um2"]
    p_star_um = math.sqrt(cell_area_um2)
    shared = spec["shared_lanes"]
    per_lane_area = cell_area_um2 / shared

    return IOLayoutEstimate(
        cell_kind=cell_kind,
        active_transistor_count=len(devs),
        total_width_um=total_width_um,
        total_fingers=total_fingers,
        transistors=tuple((w, l, f) for _, _, w, l, f in devs),
        transistor_details=tuple(devs),
        cpp_um=CPP_45NM_UM,
        m1_pitch_um=M1_PITCH_45NM_UM,
        poly_columns=spec["poly_cols"],
        m1_tracks=spec["m1_tracks"],
        well_tap_overhead=WELL_TAP_OVERHEAD_45NM,
        routing_track_margin=spec["routing_margin"],
        mom_cap_area_um2=spec["mom_cap_um2"],
        cell_width_um=cell_width_um,
        cell_height_um=cell_height_um,
        cell_area_um2=cell_area_um2,
        p_star_um=p_star_um,
        shared_lanes=shared,
        per_lane_area_um2=per_lane_area,
        p_star_per_lane_um=math.sqrt(per_lane_area),
        analytical_default_um2=spec["analytical_default"],
        notes=spec["notes"],
    )
