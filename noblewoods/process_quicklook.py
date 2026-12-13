"""Optional device and tight-pitch wire estimates for technology exploration."""

from collections.abc import Mapping
from math import hypot, isfinite

from noblewoods.presets import HW_DIR
from noblewoods.process_nodes import process_evidence, process_node
from noblewoods.spec import load_yaml
from silicon.tech import load_tech


LABEL = "scaled, not characterized"
_SCALING = load_yaml(HW_DIR.parent / "fabric" / "process_quicklook.yaml")
_DEVICE = _SCALING["device"]["nodes"]
_WIRE = _SCALING["wire"]["nodes"]
_PERTURBATIONS = _SCALING["lane"]["sensitivity_factors"]


def _polynomial(coefficients, x):
    value = 0.0
    for coefficient in coefficients:
        value = value * x + coefficient
    return value


def _positive(value, field):
    number = float("inf")
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            pass
    if not 0 < number < float("inf"):
        raise ValueError(f"process_quick_look.{field}: expected a finite positive number")
    return number


def _device_factors(node, anchor_nm, anchor_voltage):
    _, ref_delay, ref_energy, ref_area = _DEVICE[anchor_nm]
    voltage, delay, energy, area = _DEVICE[node]
    return (_polynomial(delay, voltage) / _polynomial(ref_delay, anchor_voltage),
            _polynomial(energy, voltage) / _polynomial(ref_energy, anchor_voltage),
            area / ref_area)


def _lane_estimate(delay_ps, resistance, cap_ff, driver_ohm, load_ff, voltage, edge_rate):
    # First moment of the step response for source R, a uniform line and a lumped receiver.
    # Twice the first moment bounds median arrival for a monotone passive RC step.
    wire_ps = 2 * (driver_ohm * (cap_ff + load_ff) + resistance * (cap_ff / 2 + load_ff)) / 1000
    ceiling = 1000 / (delay_ps + wire_ps)
    return {"endpoint_delay_ps": delay_ps, "wire_delay_budget_ps": wire_ps,
            "lane_rate_gbps": ceiling, "within_lane_budget": edge_rate <= ceiling,
            "wire_energy_pj_per_bit": (cap_ff / 1000) * voltage**2 / 2}


def quick_look(config):
    """Estimate a single unbuffered on-die lane at a roadmap tight-metal routing point."""
    required = {"node_nm", "length_mm", "lane_gbps"}
    if not isinstance(config, Mapping) or set(config) != required:
        raise ValueError("process_quick_look: give exactly node_nm, length_mm and lane_gbps")
    node = config["node_nm"]
    if type(node) is not int or node not in _WIRE:
        raise ValueError(f"process_quick_look.node_nm: roadmap coverage is {', '.join(map(str, _WIRE))} nm")
    length = _positive(config["length_mm"], "length_mm") * 1000
    from noblewoods.fabric import catalog
    from noblewoods.floorplan import reticle_dimensions

    max_length_mm = hypot(*reticle_dimensions(catalog()["layout"]))
    if length / 1000 > max_length_mm:
        raise ValueError(f"process_quick_look.length_mm: give a length within the {max_length_mm:g} mm "
                         "reticle diagonal")
    requested = _positive(config["lane_gbps"], "lane_gbps")
    lane_candidates = [process_node(name, "process_quick_look.lane_anchors") for name in _SCALING["lane"]["anchors"]]
    reference = min(lane_candidates, key=lambda entry: (abs(entry.nominal_nm - node), entry.nominal_nm))
    anchor = load_tech(reference.require("wiring_technology", "process_quick_look.anchor"))
    ref_v = _DEVICE[reference.nominal_nm][0]
    voltage = _DEVICE[node][0]
    delay_scale, energy_scale, _ = _device_factors(node, reference.nominal_nm, ref_v)
    candidates = [process_node(name, "process_quick_look.device_anchors") for name in _SCALING["device_anchors"]]
    device_anchor = min(candidates, key=lambda entry: (abs(entry.nominal_nm - node), entry.nominal_nm))
    inverter = process_evidence(device_anchor.name).get("inverter")
    device_voltage = inverter["voltage_v"] if inverter else _DEVICE[device_anchor.nominal_nm][0]
    device_delay, device_energy, device_area = _device_factors(node, device_anchor.nominal_nm, device_voltage)
    # Use E ~ CV² and t ~ RC to derive a consistent electrical scaling for the same endpoint organization.
    cap_scale = energy_scale * (ref_v / voltage)**2
    path = anchor.timing
    delay_ps = (path.t_cq_fo4 + path.t_setup_fo4) * anchor.units.fo4_ps * delay_scale + path.clock_margin_ps
    driver = anchor.units.r_unit_ohm * delay_scale / cap_scale
    load_ff = anchor.circuit("full_swing")["rx_load_ff"] * cap_scale
    r_per_um, c_af_per_um, via_ohm = _WIRE[node]
    resistance = r_per_um * length + 2 * via_ohm
    # The roadmap does not split coupling and ground. Double the total as a full opposite-switch bound.
    cap = 2 * c_af_per_um * length / 1000
    lane = _lane_estimate(delay_ps, resistance, cap, driver, load_ff, voltage, requested)
    sensitivity = {
        "endpoint_delay": [_lane_estimate(delay_ps * scale, resistance, cap, driver, load_ff, voltage, requested)
                           for scale in _PERTURBATIONS],
        "wire_resistance": [_lane_estimate(delay_ps, resistance * scale, cap, driver, load_ff, voltage, requested)
                            for scale in _PERTURBATIONS],
        "wire_capacitance": [_lane_estimate(delay_ps, resistance, cap * scale, driver, load_ff, voltage, requested)
                             for scale in _PERTURBATIONS],
    }
    cases = [lane, *(row for group in sensitivity.values() for row in group)]
    if not all(isfinite(row["lane_rate_gbps"]) and row["lane_rate_gbps"] > 0 for row in cases):
        raise ValueError("process_quick_look.length_mm: route must give finite and positive wire R, C and rate")
    result = {
        "classification": LABEL, "scope": "Conservative modeled budget for an unbuffered single-ended on-die lane. "
        "The actual maximum rate remains unresolved.",
        "wire_energy_scope": "Ideal full-swing source with opposite-switch neighbor loading and equal rise/fall counts.",
        "lane_anchor_scope": _SCALING["lane"]["anchor_scope"],
        "node_nm": node, "anchor": anchor.name, "length_mm": config["length_mm"], "requested_lane_gbps": requested,
        "voltage_v": voltage, "device_anchor": device_anchor.name,
        "device_delay_ratio": device_delay, "device_transition_energy_ratio": device_energy,
        "logic_area_ratio": device_area, "wire_r_ohm_per_um": r_per_um, "wire_c_af_per_um": c_af_per_um,
        "via_resistance_ohm": via_ohm, "lane": lane,
        "sensitivity_factors": list(_PERTURBATIONS), "sensitivity": sensitivity,
        "sources": {"device": _SCALING["device"]["source"], "wire": _SCALING["wire"]["source"],
                    "anchor": anchor.units.source},
    }
    if inverter:
        fo4 = max(inverter["fanout"], key=lambda row: row["loads"])
        result["inverter"] = {"fanout": fo4["loads"], "delay_ps": fo4["delay_ps"] * device_delay,
                              "cycle_energy_fj": fo4["cycle_energy_fj"] * device_energy}
        result["sources"]["device_anchor"] = inverter["source"]
    return result


def print_quick_look(result):
    lane = result["lane"]
    print(f"{result['node_nm']} nm · {result['classification']} · "
          f"device anchor {result['device_anchor']} · lane anchor {result['anchor']}")
    print(f"  {result['scope']}")
    print(f"  {result['lane_anchor_scope']}")
    print(f"  Device delay {result['device_delay_ratio']:.4g}×, transition energy "
          f"{result['device_transition_energy_ratio']:.4g}×, logic area {result['logic_area_ratio']:.4g}×")
    if "inverter" in result:
        device = result["inverter"]
        print(f"  Fanout-{device['fanout']} inverter {device['delay_ps']:.4g} ps, "
              f"{device['cycle_energy_fj']:.4g} fJ/cycle")
    print(f"  Wire {result['length_mm']:.4g} mm, {result['wire_r_ohm_per_um']:.4g} Ω/µm, "
          f"{result['wire_c_af_per_um']:.4g} aF/µm, {result['via_resistance_ohm']:.4g} Ω/via")
    print(f"  Lane request {result['requested_lane_gbps']:.4g} Gb/s, "
          f"estimated budget {lane['lane_rate_gbps']:.4g} Gb/s, "
          f"{'within' if lane['within_lane_budget'] else 'exceeds'} budget")
    print(f"  Endpoint {lane['endpoint_delay_ps']:.4g} ps, wire budget {lane['wire_delay_budget_ps']:.4g} ps, "
          f"wire energy {lane['wire_energy_pj_per_bit']:.4g} pJ/bit. {result['wire_energy_scope']}")
    for name, cases in result["sensitivity"].items():
        for factor, case in zip(result["sensitivity_factors"], cases):
            print(f"  {name.replace('_', ' ').capitalize()} {factor:g}×: "
                  f"{case['lane_rate_gbps']:.4g} Gb/s, {case['wire_energy_pj_per_bit']:.4g} pJ/bit, "
                  f"{'within' if case['within_lane_budget'] else 'exceeds'} budget")
    for source in result["sources"].values():
        print(f"  {source}")
