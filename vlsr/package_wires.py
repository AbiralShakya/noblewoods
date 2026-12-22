"""Resolve package wire and contact budgets before the link circuit is sized."""

from dataclasses import replace
from functools import lru_cache
from math import ceil, isfinite, pi

from vlsr.default_assumptions import use_default
from vlsr.presets import HW_DIR
from vlsr.spec import load_yaml


# CODATA 2022 vacuum permittivity, converted from F/m to fF/µm.
VACUUM_FF_PER_UM = 0.0088541878188
# Nominal bulk copper near 20 °C. Values in technology metal layers use the same material basis.
COPPER_OHM_UM = 0.01678
COPPER_TCR_PER_K = 0.00393


@lru_cache
def budgets():
    return load_yaml(HW_DIR.parent / "fabric" / "package_wires.yaml")


def _budget(group, field, unit, *, bounds=None):
    row = budgets()[group]
    return use_default(f"fabric.package_wires.{group}.{field}", row[field], unit, row["source"],
                       bounds=bounds, relative_sensitivity=True, conditional=True)


def _positive_pitch(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"links.{name}.derive: a positive finite physical pitch is required")
    return float(value)


def _bond(tech, group, pitch):
    from silicon.tech import BondModel

    fill = _budget(group, "pad_to_pitch", "fraction", bounds=(0, 1))
    height = _budget(group, "conductor_height_um", "µm")
    width = fill * pitch
    footprint = pi * (width / 2) ** 2 if group == "microbump" else width ** 2
    resistance = COPPER_OHM_UM * height / footprint + _budget(group, "contact_ohm", "Ω")
    return BondModel(
        kind=group, r_ref_ohm=resistance, pitch_min_um=pitch, pitch_max_um=pitch,
        stub_len_over_pitch=float(), landing_layer=tech.roles["bond_landing"],
        c_self_a_ff=_budget(group, "ground_ff", "fF"), c_axial_a_ff=_budget(group, "adjacent_ff", "fF"),
        c_diag_ff=_budget(group, "diagonal_ff", "fF"), source=budgets()[group]["source"],
    )


def _interposer(pitch):
    from silicon.tech import InterposerSpec

    key = "interposer"
    width = _budget(key, "width_um", "µm")
    thick = _budget(key, "thickness_um", "µm")
    return_gap = _budget(key, "return_gap_um", "µm")
    neighbor_gap = _budget(key, "neighbor_gap_um", "µm")
    epsilon = VACUUM_FF_PER_UM * _budget(key, "dielectric_relative", "dimensionless", bounds=(1, float("inf")))
    c_ground = epsilon * width / return_gap
    c_neighbors = 2 * epsilon * thick / neighbor_gap
    capacitance = c_ground + c_neighbors
    return InterposerSpec(
        r_ohm_per_um=COPPER_OHM_UM / (width * thick), c_ff_per_um=capacitance,
        coupling_fraction=c_neighbors / capacitance, trace_pitch_um=width + neighbor_gap,
        rdl_layers=ceil(_budget(key, "routing_layers", "layers")), bump_pitch_um=pitch,
        shoreline_depth_um=_budget(key, "shoreline_depth_um", "µm"), tcr_per_k=COPPER_TCR_PER_K,
        source=budgets()[key]["source"],
    )


def design_microbump(tech, pitch):
    """Resolve the conditional package contact at the requested physical pitch."""
    from silicon.tech import load_tech

    return _bond(load_tech(tech), "microbump", pitch)


def design_link_technology(name, tech, kind, parameters):
    """Use the technology's devices and resolve the design's package geometry independently."""
    from silicon.tech import load_tech

    original = load_tech(tech)
    if original.card.comparison_only:
        raise ValueError(f"links.{name}.derive: choose a device card with characterized provenance")
    model = original
    if kind in {"hybrid_bond_3d", "microbump_3d"}:
        pitch = _positive_pitch(parameters.get("pitch_um"), name)
        group = kind.removesuffix("_3d")
        model = replace(original, **{group: _bond(original, group, pitch)})
    elif kind == "interposer_25d" or (kind == "serdes" and parameters.get("medium") == "interposer"):
        field = "pitch_um" if kind == "serdes" else "bump_pitch_um"
        pitch = parameters.get(field) if field in parameters else _budget(
            "interposer", "bump_pitch_um", "µm")
        pitch = _positive_pitch(pitch, name)
        model = replace(original, interposer=_interposer(pitch), microbump=_bond(original, "microbump", pitch))
    return original, model


def characterize_design_link(name, tech, kind, **parameters):
    from vlsr.process_nodes import process_node, registered_wire_process
    from silicon.links import characterize_link

    if tech == "freepdk45":
        tech = process_node(tech, "hardware.tech").require("wiring_technology", "hardware.tech")
    if isinstance(tech, str) and registered_wire_process(tech):
        return characterize_link(name, tech, kind, **parameters)
    original, model = design_link_technology(name, tech, kind, parameters)
    link = characterize_link(name, model, kind, **parameters)
    derived = {**link.derived_from, "tech": tech if isinstance(tech, str) else original.name}
    return _node_scaled(replace(link, derived_from=derived, package_wire_budget=model is not original), kind)


def _node_scaled(link, kind):
    """Under a predictive process node (vlsr.node_scaling.use), an on-die wire (wire_2d) characterized on
    the 45 nm stack: switching and fixed energy by c ratio x (V_node / V_link)^2, lane leakage by the leakage
    factor. Lane geometry, rate and latency keep the 45 nm sizing (labelled). Off-die kinds are unchanged."""
    from vlsr import node_scaling

    scaling = node_scaling.active()
    if scaling is None or kind != "wire_2d":
        return link
    w = scaling.wire(link.vdd) if link.vdd else scaling.f("wire_energy")
    scale = lambda v, f: None if v is None else v * f
    return replace(link, energy_pj_per_bit=scale(link.energy_pj_per_bit, w),
                   fixed_pj_per_bit=scale(link.fixed_pj_per_bit, w),
                   switching_pj_per_toggle=scale(link.switching_pj_per_toggle, w),
                   coupling_pj_per_toggle=scale(link.coupling_pj_per_toggle, w),
                   leakage_w_per_lane=scale(link.leakage_w_per_lane, scaling.f("leakage")),
                   source=f"{link.source} Scaled to {scaling.node} nm (PREDICTIVE, vlsr.node_scaling): energy "
                          f"x{w:.3g}, leakage x{scaling.f('leakage'):.3g}; lane geometry, rate and latency at 45 nm.")
