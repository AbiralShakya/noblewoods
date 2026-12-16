"""IEEE backplane and optical Ethernet link service and latency."""

from math import ceil, isclose


DR4 = "400GBASE-DR4"
KR4 = "40GBASE-KR4"
LR4 = "40GBASE-LR4"
PCS_40G_ALIGNMENT = {
    "blocks_between_markers_per_lane": 16_383,
    "source": "IEEE Std 802.3-2015 §82.2.7. https://www.onetel.de/wp-content/uploads/2016/11/802.3-2015_SECTION6.pdf#page=139",
}
OPTICAL_ATTACHMENTS = {DR4: "scaleup_optical", LR4: "scaleup_optical_40g_lr4"}
CLIENT_TIMING_GAPS = {
    "mac_client_dma_and_intake": "Client-side DMA, buffering and delivery latency are outside the IEEE MAC service boundary.",
    "mac_client_framing_and_tail_completion": "Client packetization and partial-frame release depend on client policy.",
}
KR4_TIMING_SCOPE = (
    "From the transmitting MAC service boundary to the peer receiving MAC service boundary "
    "using matched integrated endpoints without an extender. PCS includes FEC and PMA is budgeted "
    "in aggregate. The design reserves the full backplane flight allowance in the PMD and AN allocation and charges "
    "the modeled flight once. Frame serialization, queuing and client timing are separate."
)
SHARED_PMD_TIMING_SCOPE = (
    "From the transmitting MAC service boundary to the peer receiving MAC service boundary "
    "using matched integrated endpoints without an extender. FEC is disabled and PMA is budgeted "
    "in aggregate. Modeled flight consumes part of the joint PMD, AN and medium allowance. "
    "Frame serialization, queuing and client timing are separate."
)


STANDARD_ALLOWANCE_BASIS = (
    "Standard endpoint allocation plus modeled channel flight. The endpoint delay is charged at the sublayer "
    "delay maximum less the modeled flight, an upper bound for compliant matched endpoints.")


def standard_endpoint_allowance(endpoint_ns, source):
    """Disclose an endpoint delay charged at the standard's sublayer maximum."""
    return {
        "classification": "standard maximum",
        "charged_ns": endpoint_ns,
        "physical_range_ns": [0.0, endpoint_ns],
        "basis": "Charged at the standard's sublayer delay maximum less the modeled channel flight. A compliant "
                 "matched implementation is no slower. Its actual delay is uncharacterized and may be lower.",
        "source": source,
    }


def validate_electrical_process(mode, technologies, path):
    if mode == "400GBASE-KR4" and any(node in ("freepdk45", "45nm") for node in technologies):
        raise ValueError(f"{path}: 400GBASE-KR4 electrical endpoints are unsupported on FreePDK45; "
                         "use scaleup_board_40g_kr4 with four 10 Gb/s MAC lanes")


def peer_bundle_ports(mode, topology, installed_ports, installed_group):
    """Number of dedicated optical ports per peer in an evenly wired fabric."""
    if mode in OPTICAL_ATTACHMENTS and topology == "fully_connected" and installed_group > 1:
        return installed_ports // (installed_group - 1)
    return 1


def profile(mode):
    from noblewoods.link_endpoint import phy_profiles

    if mode in OPTICAL_ATTACHMENTS:
        from noblewoods.fabric import catalog

        optical = catalog()["attachments"][OPTICAL_ATTACHMENTS[mode]]["ethernet"]
        common = phy_profiles()["ethernet"]["400GBASE-KR4"]
        framing = optical["framing_octets"]
        if mode == LR4:
            coding = {field: optical[field] for field in ("fec", "transcode_data_bits", "transcode_block_bits")}
        else:
            coding = {field: common[field] for field in (
                "fec_data_symbols", "fec_codeword_symbols", "transcode_data_bits", "transcode_block_bits")}
        return {
            **coding,
            "min_client_bytes": common["min_client_bytes"],
            "lanes": optical["lanes_per_direction"],
            "symbol_rate_gbaud": optical["signaling_gbaud"],
            "bits_per_symbol": optical["bits_per_symbol"],
            "max_client_bytes": optical["payload_octets"],
            "mac_header_bytes": framing["untagged_header"],
            "fcs_bytes": framing["fcs"],
            "preamble_sfd_bytes": framing["preamble_sfd"],
            "ifg_bytes": framing["average_transmit_gap"],
        }
    return phy_profiles()["ethernet"][mode]


def rates(mode):
    phy = profile(mode)
    raw = phy["lanes"] * phy["symbol_rate_gbaud"] * phy["bits_per_symbol"] * 1e9 / 8
    coded = raw if phy.get("fec") == "disabled" else raw * phy["fec_data_symbols"] / phy["fec_codeword_symbols"]
    mac = coded * phy["transcode_data_bits"] / phy["transcode_block_bits"]
    overhead = phy["mac_header_bytes"] + phy["fcs_bytes"] + phy["preamble_sfd_bytes"] + phy["ifg_bytes"]
    payload = mac * phy["max_client_bytes"] / (phy["max_client_bytes"] + overhead)
    return raw, mac, payload


def endpoint_rate_basis(mode, endpoint):
    """Scale an explicit endpoint intake, or use the MAC ceiling for an unconstrained endpoint.

    A full-frame payload rate already subtracts framing and idle gaps. Applying it as an
    endpoint cap would charge those gaps again on a transfer that ends before the final gap.
    """
    return rates(mode)[1] if endpoint is None else endpoint


def serialization_seconds(payload, payload_rate, mode=None, *, ports=1, drain=False, endpoint_rate=None):
    """Serialize MAC client data, including padding and the sustained interframe gap."""
    if not mode or payload <= 0:
        return payload / payload_rate
    phy = profile(mode)
    full, tail = divmod(ceil(payload / ports), phy["max_client_bytes"])
    frames = full + bool(tail)
    client = full * phy["max_client_bytes"] + (max(tail, phy["min_client_bytes"]) if tail else 0)
    occupied = client + frames * (
        phy["mac_header_bytes"] + phy["fcs_bytes"] + phy["preamble_sfd_bytes"] + phy["ifg_bytes"])
    if not drain:
        occupied -= phy["ifg_bytes"]
    wire = occupied / rates(mode)[1]
    if endpoint_rate is not None:
        from noblewoods.marginal_trace import maximum

        return maximum(wire, payload / endpoint_rate)
    return wire


def _kr4_delay_budget(mode, phy, mac, flight_ns):
    mac_bits_per_ns = mac * 8e-9
    limits_ns = {stage: bits / mac_bits_per_ns for stage, bits in phy["delay_bit_times"].items()}
    flight_allowance = phy.get("channel_flight_max_ns")
    max_flight_ns = limits_ns["pmd_an_and_channel"] if flight_allowance is None else flight_allowance
    if flight_ns > max_flight_ns:
        raise ValueError(f"{mode}: modeled backplane flight {flight_ns:g} ns exceeds "
                         f"{max_flight_ns:g} ns")
    standard_max_ns = sum(limits_ns.values())
    endpoint_budget_ns = standard_max_ns - (flight_ns if flight_allowance is None else flight_allowance)
    return {
        "sublayer_delay_limits_ns": limits_ns,
        "matched_link_standard_max_ns": standard_max_ns,
        "endpoint_budget_ns": endpoint_budget_ns,
        "modeled_channel_flight_ns": flight_ns,
        "fixed_latency_budget_ns": endpoint_budget_ns + flight_ns,
        "timing_scope": SHARED_PMD_TIMING_SCOPE if flight_allowance is None else KR4_TIMING_SCOPE,
    }


def latency_ns(mode, flight_ns):
    return _kr4_delay_budget(mode, profile(mode), rates(mode)[1], flight_ns)["fixed_latency_budget_ns"]


KR4_UNSPECIFIED = "Not specified by IEEE 802.3. "


def _port_field(path, lanes, width):
    """The declaration field a port refusal names: the lane count when it is wrong, otherwise the lane rate."""
    return f"{path}.{'lanes' if lanes != width else 'lane_gbps'}: " if path else ""


def link_model(medium, bandwidth, lanes, length_mm, velocity, path=None):
    mode = medium["ethernet"]
    phy = profile(mode)
    raw, mac, payload = rates(mode)
    if lanes != phy["lanes"] or not isclose(bandwidth, mac, rel_tol=1e-12):
        raise ValueError(f"{_port_field(path, lanes, phy['lanes'])}{mode} requires {phy['lanes']} lanes at "
                         f"{mac * 8e-9 / phy['lanes']:g} Gb/s MAC-equivalent per lane")
    delay = _kr4_delay_budget(mode, phy, mac, length_mm / velocity)
    scrambler = {}
    if mode == KR4:
        import json

        from noblewoods._resources import resource_path

        record_path = ("derivations", "kr4_scrambler_power.json")
        record = json.loads(resource_path("data", *record_path).read_text())
        idle_w = record["modes"]["idle"]["power_w"]
        active_w = record["modes"]["active"]["power_w"]
        scrambler = {"scope": record["scope"], "source": "/".join(("data", *record_path)),
                     "idle_w_per_port": idle_w, "active_w_per_port": active_w,
                     "incremental_pj_per_mac_bit": (active_w - idle_w) / (mac * 8e-12)}
    # The endpoint delay is charged at the standard's allocation, so only the uncharged client stages stay open.
    missing_timing = tuple(CLIENT_TIMING_GAPS)
    unresolved_reasons = {
        **CLIENT_TIMING_GAPS,
        "actual_endpoint_latency_ns": "Actual matched transmitter and peer receiver latency "
                                      "excluding channel flight requires implementation evidence.",
        "energy_pj_per_bit": "Active electrical energy depends on endpoint implementation.",
        "activity": "Electrical activity depends on the coded traffic and operating state used to measure energy.",
        "leakage_w_per_lane": "Idle electrical rail power depends on endpoint implementation and idle state.",
        "on_die_intake_bytes_per_s": "Client DMA and accelerator intake lie outside the IEEE MAC boundary.",
    }
    if mode == KR4:
        unresolved_reasons = {key: KR4_UNSPECIFIED + reason for key, reason in unresolved_reasons.items()}
    return {
        "kind": medium["kind"], "ethernet": mode, "energy_pj_per_bit": None, "leakage_w_per_lane": None,
        "lanes": lanes, "lane_rate_gbps": raw * 8e-9 / lanes, "wires_per_bit": 1,
        "latency_ns": delay["fixed_latency_budget_ns"], "source": phy["source"],
        "timing_unknown": missing_timing,
        "link_circuits": {
            "ethernet": mode, "requirements": phy,
            **({"pcs_alignment": PCS_40G_ALIGNMENT} if mode == KR4 else {}),
            "raw_signaling_bytes_per_s": raw, "mac_bytes_per_s": mac,
            "full_frame_payload_bytes_per_s": payload, **delay,
            **({"analog_idle_pilot": medium["analog_idle_pilot"]} if "analog_idle_pilot" in medium else {}),
            **({"scrambler_power": scrambler} if scrambler else {}),
            "channel_status": "physical compliance unevaluated",
            "unresolved_reasons": unresolved_reasons,
            "timing_estimates": {"actual_endpoint_latency_ns": standard_endpoint_allowance(
                delay["endpoint_budget_ns"], phy["source"])},
            "applied_latency_basis": STANDARD_ALLOWANCE_BASIS,
        },
        "assumptions": {
            "latency_ns": delay["timing_scope"],
            "energy_pj_per_bit": "IEEE 802.3 does not specify active energy for this PHY implementation.",
            "leakage_w_per_lane": "IEEE 802.3 does not specify installed idle power for this PHY implementation.",
        },
    }


def optical_link(medium, bandwidth, length_mm, lanes, path=None):
    from noblewoods.link_endpoint import LIGHT_MM_PER_NS

    mode = medium["ethernet"]
    standard = mode["edition"]
    phy = mode["phy"]
    width = mode["lanes_per_direction"]
    raw, mac, client = rates(phy)
    raw_gbps, mac_gbps, client_gbps = (rate * 8e-9 for rate in (raw, mac, client))
    if lanes != width or not isclose(bandwidth, mac, rel_tol=1e-12):
        raise ValueError(f"{_port_field(path, lanes, width)}{phy} requires {width} lanes at "
                         f"{medium['gbps_per_lane']:g} Gb/s MAC-equivalent per lane. "
                         "Install additional ports for more capacity.")
    minimum = mode["reference_fiber_mm"]
    if not minimum <= length_mm <= medium["reach_mm"]:
        raise ValueError(f"{phy} fiber length must be {minimum:g} to {medium['reach_mm']:g} mm")

    propagation = medium["propagation"]
    velocity = LIGHT_MM_PER_NS / propagation["effective_index"]
    delay_ns = {stage: bits / mac_gbps for stage, bits in mode["delay_bit_times"].items()}
    nominal_flight_ns = length_mm / velocity
    reference_flight_ns = minimum / velocity
    endpoint_budget_ns = sum(delay_ns.values()) - reference_flight_ns
    loss_budget_db = (mode["connection_and_splice_allocation_db"]
                      + mode["channel_attenuation_db_per_km"] * length_mm / 1e6)
    attachment_unit = "XLAUI" if phy == LR4 else "400GAUI"
    scope = (f"Matched integrated full-duplex endpoints, one PMA per end, no {attachment_unit} or extender. "
             "Timing spans the transmitting MAC service boundary to its peer through both MDIs. "
             "Service rate assumes a saturated stream of full untagged MAC client frames with an average transmit gap.")
    unknown = {
        **CLIENT_TIMING_GAPS,
        "energy_pj_per_bit": "Electrical rail energy across the two integrated endpoints varies with their implementation.",
        "leakage_w_per_lane": "Electrical endpoint idle power varies with implementation and the selected idle state.",
        "on_die_intake_bytes_per_s": "Client DMA, buffering and accelerator intake are outside the IEEE MAC service boundary.",
        "endpoint_area_mm2": "The integrated electro-optic implementation determines die area, electrical escape and footprint.",
        "actual_endpoint_latency_ns": "The standard provides sublayer delay limits. Actual delays depend on implementation.",
    }
    detail = {
        "standard": standard, "phy": phy, "source": medium["source"], "scope": scope,
        "lanes_per_direction": width, "strands_per_port": mode.get("strands_per_port", 2 * width),
        "signaling_gbaud_per_lane": mode["signaling_gbaud"],
        "signaling_tolerance_ppm": mode["signaling_tolerance_ppm"],
        "bits_per_symbol": mode["bits_per_symbol"], "optical_line_gbps_per_direction": raw_gbps,
        "mac_gbps_per_direction": mac_gbps, "client_gbps_per_direction": client_gbps,
        "payload_octets": mode["payload_octets"], "minimum_payload_octets": profile(phy)["min_client_bytes"],
        "framing_octets": mode["framing_octets"],
        "normative_wavelength_range_nm": mode["wavelength_range_nm"],
        "normative_channel_insertion_loss_db": mode["channel_insertion_loss_db"],
        "channel_insertion_loss_budget_db": loss_budget_db,
        "channel_attenuation_db_per_km": mode["channel_attenuation_db_per_km"],
        "connection_and_splice_allocation_db": mode["connection_and_splice_allocation_db"],
        "channel_condition": f"Assume both MDIs and the installed channel satisfy Clause {87 if phy == LR4 else 124} optical requirements.",
        "channel_status": "physical compliance unevaluated",
        "fiber_length_mm": length_mm, "fiber_range_mm": [minimum, medium["reach_mm"]],
        "fiber_group_index": propagation["effective_index"], "fiber_source": propagation["source"],
        "normative_delay_limits_bit_times": mode["delay_bit_times"], "normative_delay_limits_ns": delay_ns,
        "pmd_reference_fiber_mm": minimum, "pmd_reference_flight_ns": reference_flight_ns,
        "endpoint_budget_ns": endpoint_budget_ns,
        "nominal_flight_ns": nominal_flight_ns, "one_way_service_budget_ns": endpoint_budget_ns + nominal_flight_ns,
        "timing_status": "Standards-constrained design budget with nominal fiber flight",
        "unresolved": {name: None for name in unknown}, "unresolved_reasons": unknown,
        "timing_estimates": {"actual_endpoint_latency_ns": standard_endpoint_allowance(
            endpoint_budget_ns, medium["source"])},
        "applied_latency_basis": STANDARD_ALLOWANCE_BASIS,
        "references": {
            "width_and_planes": f"{standard} Figure 124-1, §124.2 and Tables 124-6/124-7",
            "fiber_range": f"{standard} Table 124-5, required operating range",
            "optical_channel": f"{standard} Tables 124-6, 124-7 and 124-12, §§124.7.3, 124.10–124.11, 124.11.2.1",
            "coding_and_clock": f"{standard} §117.2, Clause 119 and Tables 124-6/124-7",
            "frame_and_gap": "IEEE Std 802.3-2015 §3.2 and IEEE Std 802.3bs-2017 Table 4-2 and §117.2",
            "delay": f"{standard} §116.4 Table 116-6, §117.1.4, §119.5, §120.5.4 and §124.3.1",
        },
    }
    if phy == LR4:
        unknown.update(
            energy_pj_per_bit=(
                "Not published by the component vendor for the matched integrated optical endpoints. "
                "Requires traffic-incremental rail energy including the source, driver, detector/TIA, clock and digital path."
            ),
            leakage_w_per_lane=(
                "Not published by the component vendor for the installed optical PHY. "
                "Requires electrical rail power in the declared idle state."
            ),
            endpoint_area_mm2=(
                "Not published by the component vendor for the integrated electro-optic endpoint. "
                "Requires the implemented endpoint die area."
            ),
            actual_endpoint_latency_ns=(
                "Actual matched endpoint latency is not specified by IEEE Std 802.3-2015. "
                "Table 80-5 supplies sublayer delay limits."
            ),
            on_die_intake_bytes_per_s=(
                "Accelerator intake is not specified by the Ethernet standard. "
                "Requires a characterized client DMA and buffering path."
            ),
            mac_client_dma_and_intake=(
                "Client DMA, buffering and delivery latency are not specified by the Ethernet standard."
            ),
            mac_client_framing_and_tail_completion=(
                "Client packetization and partial-frame release timing are not specified by the Ethernet standard. "
                "These depend on client policy."
            ),
        )
        detail.update(
            fiber_type=medium["fiber_type"], optical_lane_layout="wavelength-division multiplexing",
            modulation="NRZ", pcs_encoding="64B/66B", fec=mode["fec"],
            pcs_alignment=PCS_40G_ALIGNMENT,
            nominal_wavelengths_nm=[sum(band) / 2 for band in mode["wavelength_range_nm"]],
            references={
                "width_and_planes": f"{standard} Figure 87-1 and §§87.1–87.2",
                "fiber_range": f"{standard} Table 87-6, required operating range",
                "optical_channel": f"{standard} Tables 87-7 to 87-9 and §§87.10–87.11",
                "coding_and_clock": f"{standard} Clause 82, Figure 87-1 and Tables 87-7/87-8",
                "frame_and_gap": f"{standard} §3.2 and Table 4-2",
                "delay": f"{standard} Table 80-5 and §§81.1.4, 82.5, 83.5.4 and 87.3.1",
            },
        )
        for key in ("optical_power_limits", "optical_receive_power_limits", "module_power_budget"):
            if key in mode:
                detail[key] = mode[key]
        if laser := mode.get("laser_component_reference"):
            current_ma = laser["maximum_current_ma"]
            voltage_v = laser["maximum_voltage_v"]
            readings = [
                *laser["values"],
                {"label": "Maximum operating current", "value": current_ma, "unit": "mA"},
                {"label": "Maximum operating voltage", "value": voltage_v, "unit": "V"},
                {"label": "Single laser terminal input power bound (maximum current × maximum voltage)",
                 "value": current_ma * voltage_v, "unit": "mW"},
            ]
            signaling_gbaud = mode["signaling_gbaud"]
            if isclose(signaling_gbaud, laser["response_signaling_gbaud"], rel_tol=1e-12):
                for edge in ("rise", "fall"):
                    for statistic, duration_ps in laser[f"{edge}_ps"].items():
                        label = f"{statistic.title()} optical {edge} time"
                        readings.extend((
                            {"label": f"{label} ({laser['response_pattern']})", "value": duration_ps, "unit": "ps"},
                            {"label": f"{label} as a fraction of a lane symbol",
                             "value": duration_ps * signaling_gbaud / 1000, "unit": "UI"},
                        ))
            detail["laser_component_reference"] = {
                "source": laser["source"], "scope": laser["scope"], "values": readings,
            }
    else:
        detail["wavelength_nm"] = mode["wavelength_nm"]
    return {
        "kind": medium["kind"], "lanes": width, "wires_per_bit": 1, "ethernet": phy,
        "lane_rate_gbps": raw_gbps / width, "latency_ns": detail["one_way_service_budget_ns"],
        "energy_pj_per_bit": None, "leakage_w_per_lane": None, "source": medium["source"],
        "timing_unknown": tuple(CLIENT_TIMING_GAPS),
        "assumptions": {**unknown, "latency_ns": scope, "lane_rate_gbps": scope},
        "link_circuits": {"ethernet": detail},
    }
