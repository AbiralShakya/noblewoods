"""Bind sourced endpoint inputs to the physical link being compiled."""

from collections.abc import Mapping
from math import isclose, isfinite

from noblewoods.ethernet import KR4, KR4_UNSPECIFIED, LR4

READY_CLIENT_BRIDGE = "ready_client_bridge"
XLGMII_TRANSFER_BUDGET = "xlgmii_transfer_budget"

KR4_INPUT_BASES = {
    "actual_endpoint_latency_ns": "registered_design",
    "energy_pj_per_bit": "deenergized_termination",
    "leakage_w_per_lane": "paired_analog_idle",
}
COMPLETE_ETHERNET_BASES = {
    "actual_endpoint_latency_ns": "matched_endpoint_measurement",
    "energy_pj_per_bit": "incremental_traffic_energy",
    "leakage_w_per_lane": "complete_phy_idle",
}


def validate_endpoint_latency(endpoint_ns, detail, field):
    """Check the allocation between the Ethernet endpoints, excluding flight."""
    budget = (detail["endpoint_budget_ns"] if "endpoint_budget_ns" in detail else
              detail["fixed_latency_budget_ns"] - detail["modeled_channel_flight_ns"])
    if endpoint_ns > budget and not isclose(endpoint_ns, budget, rel_tol=1e-12):
        raise ValueError(f"{field}: exceeds the {budget:g} ns endpoint allocation")


# Receive-side alignment a registered PCS pipeline leaves out, in 66-bit block periods: about two for the recovered
# to local clock elastic buffer at its mid fill and one for lane deskew residency on trained, length-matched lanes.
RECEIVE_ALIGNMENT_BLOCKS = 3


def registered_receive_alignment(link, detail, attachment, registered_ns, field):
    """Labeled estimate of clock recovery, elastic buffering and deskew outside a registered endpoint design."""
    from noblewoods.default_assumptions import use_default
    from noblewoods.ethernet import profile

    phy = profile(link["ethernet"])
    block_ns = phy["transcode_block_bits"] / (phy["symbol_rate_gbaud"] * phy["bits_per_symbol"])
    allowance = (detail["endpoint_budget_ns"] if "endpoint_budget_ns" in detail else
                 detail["fixed_latency_budget_ns"] - detail["modeled_channel_flight_ns"])
    nominal = RECEIVE_ALIGNMENT_BLOCKS * block_ns
    basis = (
        f"Engineering estimate of receive clock recovery, elastic buffering and lane deskew outside the registered "
        f"pipeline: {RECEIVE_ALIGNMENT_BLOCKS} 66-bit block periods of {block_ns:g} ns, two for the recovered-to-local "
        "clock elastic buffer at mid fill and one for deskew residency on trained, length-matched lanes. Not "
        "measured. Each installed link checks the registered pipeline plus this allowance against its own standard "
        "endpoint allocation. Evaluated at one block and at twice the estimate.")
    # One attachment-wide default: the record depends only on the PHY. Route-dependent allowances are checked per link.
    value = use_default(f"attachments.{attachment}.registered_endpoint.receive_alignment_ns", nominal, "ns", basis,
                        sensitivity=(block_ns, 2 * nominal), bounds=(0.0, float("inf")), conditional=True)
    validate_endpoint_latency(registered_ns + value, detail, field)
    return {"value_ns": value, "allowance_ns": allowance, "basis": basis}


def apply_endpoint_characterization(link, declaration, path, *, allow_area=False, flight_ns=0, host_node=None):
    """Consume sourced inputs at the reference planes documented for the attachment."""
    field = f"{path}.endpoint_characterization"
    inputs = declaration.get("endpoint_characterization", {})
    if not isinstance(inputs, Mapping):
        raise ValueError(f"{field}: expected a mapping")
    if not inputs:
        return None

    missing = list(link.get("timing_unknown", ()))
    handoff = next((stage for stage in missing if stage in {"phy_clock_handoff", "carrier_link_clock_handoff"}), None)
    ethernet = link.get("ethernet")
    supported = {"leakage_w_per_lane"}
    if ethernet:
        supported.update({"actual_endpoint_latency_ns", "energy_pj_per_bit", "activity", "endpoint_bytes_per_s",
                          "client_dma_latency_ns", "client_tail_latency_ns"})
        if allow_area:
            supported.add("endpoint_area_mm2")
    if handoff:
        supported.add("clock_handoff_latency_ns")
    if "phy_endpoint" in missing:
        supported.add("endpoint_path_latency_ns")

    partial_inputs = set()
    bridge_inputs = set()
    for key, item in inputs.items():
        if key not in supported:
            raise ValueError(f"{field}.{key}: quantity is inapplicable to this link")
        if not isinstance(item, Mapping) or set(item) - {"basis"} != {"value", "source", "scope"}:
            raise ValueError(f"{field}.{key}: expected value, source and scope")
        if ethernet == KR4 and key in KR4_INPUT_BASES:
            basis = item.get("basis")
            if basis not in (KR4_INPUT_BASES[key], COMPLETE_ETHERNET_BASES[key]):
                raise ValueError(f"{field}.{key}.basis: unsupported characterization basis")
            if basis == KR4_INPUT_BASES[key]:
                if basis in ("registered_design", "paired_analog_idle") and host_node != "freepdk45":
                    raise ValueError(f"{field}.{key}.basis: scoped pilot requires a FreePDK45 host")
                partial_inputs.add(key)
        elif ethernet == LR4 and key in COMPLETE_ETHERNET_BASES:
            if item.get("basis") != COMPLETE_ETHERNET_BASES[key]:
                raise ValueError(f"{field}.{key}.basis: 40GBASE-LR4 requires {COMPLETE_ETHERNET_BASES[key]}")
        elif (ethernet == KR4 and key in {"endpoint_bytes_per_s", "client_dma_latency_ns"}
              and item.get("basis") == READY_CLIENT_BRIDGE):
            bridge_inputs.add(key)
        elif (ethernet == KR4 and key == "client_tail_latency_ns"
              and item.get("basis") == XLGMII_TRANSFER_BUDGET):
            partial_inputs.add(key)
        elif "basis" in item:
            raise ValueError(f"{field}.{key}.basis: unsupported characterization basis")
        value = item["value"]
        if (type(value) not in (int, float) or not isfinite(value) or value < 0
                or (key in {"endpoint_bytes_per_s", "endpoint_area_mm2"} and value == 0)):
            raise ValueError(f"{field}.{key}.value: expected a finite "
                             f"{'positive' if key in {'endpoint_bytes_per_s', 'endpoint_area_mm2'} else 'nonnegative'} number")
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ("source", "scope")):
            raise ValueError(f"{field}.{key}: source and scope must be nonempty")
    values = {key: item["value"] for key, item in inputs.items()}
    if ("activity" in values) != ("energy_pj_per_bit" in values):
        raise ValueError(f"{field}: energy_pj_per_bit and its characterized activity must be supplied together")
    if values.get("activity", 0) > 1:
        raise ValueError(f"{field}.activity.value: expected a bit-toggle fraction in [0, 1]")
    circuits = link.setdefault("link_circuits", {})
    optical = circuits.get("ethernet")
    detail = optical if isinstance(optical, dict) else circuits
    detail.setdefault("characterized_inputs", {}).update({key: dict(item) for key, item in inputs.items()})
    if "energy_pj_per_bit" in partial_inputs:
        partial_inputs.add("activity")

    for key in ("leakage_w_per_lane", "energy_pj_per_bit", "endpoint_bytes_per_s"):
        if key in values:
            # A reference energy outside traffic pricing cannot contradict an unpriced link.
            priced_energy = key == "energy_pj_per_bit" and key not in partial_inputs
            if link.get(key) is not None or (priced_energy and not declaration.get("price_energy", True)):
                raise ValueError(f"{field}.{key}: conflicts with the attachment's energy or service inputs")
            if key not in partial_inputs:
                link[key] = values[key]
                link.setdefault("assumptions", {})[key] = inputs[key]["scope"]
    if "leakage_w_per_lane" in partial_inputs:
        detail["known_analog_idle_w_per_lane"] = values["leakage_w_per_lane"]
        detail["unresolved_reasons"]["leakage_w_per_lane"] = (
            KR4_UNSPECIFIED + "Complete installed PHY standby still needs the shared clock, digital, full receiver and routed channel."
        )
    if "energy_pj_per_bit" in partial_inputs:
        detail["unresolved_reasons"]["energy_pj_per_bit"] = (
            KR4_UNSPECIFIED + "Incremental traffic energy above energized idle is uncharacterized. The test-load reference is unpriced."
        )
        detail["unresolved_reasons"]["activity"] = (
            KR4_UNSPECIFIED + "The reference uses an alternating test waveform. Workload electrical activity is uncharacterized."
        )
    if "activity" in values and "activity" not in partial_inputs:
        link["activity"] = values["activity"]
        link["assumptions"]["activity"] = inputs["activity"]["scope"]

    def resolve(stage):
        if stage in missing:
            missing.remove(stage)
        for key in ("unresolved", "unresolved_reasons"):
            detail.get(key, {}).pop(stage, None)

    estimates = detail.setdefault("timing_estimates", {}) if ethernet else {}

    def charge(stage, record):
        """Close a timing stage whose delay is charged, keeping its physical uncertainty disclosed."""
        if stage in missing:
            missing.remove(stage)
        estimates[stage] = record

    latency = link["latency_ns"]
    if ethernet:
        latency_basis = "Modeled endpoint allowance plus modeled channel flight. Matched endpoint latency is uncharacterized."
        if "actual_endpoint_latency_ns" in values:
            flight = detail["nominal_flight_ns"] if isinstance(optical, dict) else detail["modeled_channel_flight_ns"]
            endpoint = values["actual_endpoint_latency_ns"]
            validate_endpoint_latency(endpoint, detail, f"{field}.actual_endpoint_latency_ns")
            latency = endpoint + flight
            latency_basis = "Sourced matched endpoint measurement plus modeled channel flight."
            estimates.pop("actual_endpoint_latency_ns", None)
            if "actual_endpoint_latency_ns" in partial_inputs:
                alignment = registered_receive_alignment(link, detail, declaration.get("attachment", path), endpoint,
                                                         f"{field}.actual_endpoint_latency_ns")
                latency += alignment["value_ns"]
                latency_basis = (
                    "Hypothetical registered endpoint design plus modeled channel flight. Adds an estimated receive "
                    f"clock recovery, elastic buffer and lane deskew allowance of {alignment['value_ns']:g} ns.")
                detail["unresolved_reasons"]["actual_endpoint_latency_ns"] = (
                    KR4_UNSPECIFIED + "Routed digital closure, PMA clock recovery, phase alignment and physical lane deskew are uncharacterized."
                )
                charge("actual_endpoint_latency_ns", {
                    "classification": "registered design plus engineering estimate",
                    "charged_ns": endpoint + alignment["value_ns"],
                    "components_ns": {"registered_pipeline": endpoint, "receive_alignment": alignment["value_ns"]},
                    "physical_range_ns": [endpoint, alignment["allowance_ns"]],
                    "basis": alignment["basis"],
                    "source": inputs["actual_endpoint_latency_ns"]["source"],
                })
        for key, stage in (("client_dma_latency_ns", "DMA startup"), ("client_tail_latency_ns", "tail completion")):
            if key in values:
                latency += values[key]
                latency_basis += f" Client {stage}: {inputs[key]['scope']}"
        if values.keys() & {"actual_endpoint_latency_ns", "client_dma_latency_ns", "client_tail_latency_ns"}:
            detail["applied_latency_basis"] = latency_basis
            link.setdefault("assumptions", {})["latency_ns"] = latency_basis
        for key in values:
            if key not in partial_inputs and key not in bridge_inputs:
                resolve("on_die_intake_bytes_per_s" if key == "endpoint_bytes_per_s" else key)
        if "client_tail_latency_ns" in partial_inputs:
            detail["unresolved_reasons"]["mac_client_framing_and_tail_completion"] = (
                KR4_UNSPECIFIED + "The XLGMII transfer-period budget does not characterize packetization or client frame release."
            )
            charge("mac_client_framing_and_tail_completion", {
                "classification": "design budget",
                "charged_ns": values["client_tail_latency_ns"],
                "basis": ("One media-independent interface transfer period at each end, charged after the last "
                          "serialized frame byte. This assumes cut-through release after the running frame check "
                          "sequence. A client that stores and forwards whole frames adds one frame time per hop."),
                "source": inputs["client_tail_latency_ns"]["source"],
            })
        elif "client_tail_latency_ns" in values:
            resolve("mac_client_framing_and_tail_completion")
        if bridge_inputs:
            detail["unresolved_reasons"]["mac_client_dma_and_intake"] = (
                KR4_UNSPECIFIED + "Ready client bridge service excludes downstream DMA contention, queuing and delivery."
            )
            if "endpoint_bytes_per_s" in bridge_inputs:
                detail["unresolved_reasons"]["on_die_intake_bytes_per_s"] = (
                    KR4_UNSPECIFIED + "Ready client bridge throughput excludes per-rank memory and compute intake service."
                )
            if "client_dma_latency_ns" in values and link.get("endpoint_bytes_per_s") is not None:
                charge("mac_client_dma_and_intake", {
                    "classification": "routed design",
                    "charged_ns": values["client_dma_latency_ns"],
                    "intake_bytes_per_s": link["endpoint_bytes_per_s"],
                    "basis": ("Ready client bridge startup at both ends, with intake capped at the bridge rate. "
                              "Downstream memory and compute service and shared-resource contention are charged by "
                              "their own path stages. Queuing inside a client DMA engine beyond the ready bridge "
                              "is not characterized."),
                    "source": inputs["client_dma_latency_ns"]["source"],
                })
        elif "client_dma_latency_ns" in values and link.get("endpoint_bytes_per_s") is not None:
            resolve("mac_client_dma_and_intake")
    if "endpoint_path_latency_ns" in values:
        latency = values["endpoint_path_latency_ns"]
        if latency < flight_ns:
            raise ValueError(f"{field}.endpoint_path_latency_ns: below the physical flight time")
        resolve("phy_endpoint")
    if "clock_handoff_latency_ns" in values:
        latency += values["clock_handoff_latency_ns"]
        resolve(handoff)
        circuits["clock_boundary"].pop("missing_stage")
        circuits["clock_boundary"].pop("required_inputs")

    change = latency - link["latency_ns"]
    if change:
        link["latency_ns"] = latency
        for key in ("request_latency_ns", "write_latency_ns"):
            if link.get(key) is not None:
                link[key] += change
        if not ethernet:
            link.setdefault("assumptions", {})["latency_ns"] = (
                "Uses the sourced measurement at the declared endpoint reference planes and the remaining modeled stages."
            )
    if "timing_unknown" in link:
        link["timing_unknown"] = tuple(missing)
    return values.get("endpoint_area_mm2")


# Labeled engineering estimate for the parts of a complete 40GBASE-KR4 lane that the
# simulated pilots do not cover. Each value is per one-way lane: one transmitter and its
# peer receiver, the same reference as the paired analog idle pilot.
KR4_LANE_ESTIMATE_W = {
    "receiver_equalization_and_adaptation": (
        0.015, "Continuous-time linear equalizer, five-tap decision-feedback equalizer and Clause 72 "
               "adaptation loops for a 10.3125 GBd backplane receiver."),
    "clock_generation_and_recovery": (
        0.012, "Receiver clock and data recovery with a phase interpolator, plus one quarter of a "
               "transmit PLL shared by the four lanes of a port."),
    "serializer_deserializer_and_gearbox": (
        0.006, "66:1 serializer, 1:66 deserializer and their multiphase clock distribution."),
}
# The scrambler pilot is one of about five comparable PCS and MAC blocks: Clause 82 encode and
# decode, block lock, alignment marking and deskew, and RS/MAC framing with CRC.
KR4_DIGITAL_BLOCKS_PER_SCRAMBLER = 5
KR4_LINE_ACTIVITY = 0.5


def kr4_complete_link_estimate(link):
    """Complete KR4 lane idle power and traffic energy from the pilots plus labeled estimates."""
    detail = link["link_circuits"]
    pilot = detail.get("analog_idle_pilot")
    known = detail.get("known_analog_idle_w_per_lane")
    if known is None and pilot is None:
        return None
    analog_w = known if known is not None else sum(pilot["watts_by_lane"]) / len(pilot["watts_by_lane"])
    analog_source = ("the declared paired analog idle input" if known is not None
                     else f"the mean of the four simulated pilot lanes ({pilot['source']})")
    scrambler = detail["scrambler_power"]
    digital_w = KR4_DIGITAL_BLOCKS_PER_SCRAMBLER * scrambler["idle_w_per_port"] / link["lanes"]
    estimated_w = sum(value for value, _ in KR4_LANE_ESTIMATE_W.values())
    framing = detail["mac_bytes_per_s"] / detail["full_frame_payload_bytes_per_s"]
    traffic_pj = KR4_DIGITAL_BLOCKS_PER_SCRAMBLER * scrambler["incremental_pj_per_mac_bit"] * framing
    components = {
        "paired_analog_front_end": {"value_w": analog_w, "basis": "simulated", "source": analog_source},
        **{name: {"value_w": value, "basis": "engineering estimate", "source": note}
           for name, (value, note) in KR4_LANE_ESTIMATE_W.items()},
        "pcs_and_mac_digital": {
            "value_w": digital_w, "basis": "scaled from routed result",
            "source": (f"{KR4_DIGITAL_BLOCKS_PER_SCRAMBLER} × the routed scrambler and descrambler idle power "
                       f"per port ({scrambler['source']}), divided over {link['lanes']} lanes."),
        },
    }
    idle_basis = (
        "Engineering estimate of complete 40GBASE-KR4 lane standby, per one-way lane (one transmitter and "
        f"its peer receiver) with the link trained and sending scrambled idle. Simulated analog front end "
        f"{analog_w * 1e3:.3f} mW, estimated equalization, clocking and SerDes {estimated_w * 1e3:.0f} mW, and "
        f"PCS/MAC digital {digital_w * 1e3:.3f} mW scaled from the routed scrambler. Estimates are typical for "
        "10 Gb/s backplane SerDes in this technology class and are not measured. The routed channel loss is "
        "carried by the transmitter swing in the analog pilot."
    )
    energy_basis = (
        "Engineering estimate of traffic energy above trained idle per payload bit. The line always carries "
        "scrambled blocks, so analog, clock and SerDes power do not change with traffic. The increment is "
        f"{KR4_DIGITAL_BLOCKS_PER_SCRAMBLER} × the routed scrambler active-minus-idle energy "
        f"({scrambler['incremental_pj_per_mac_bit']:.4f} pJ per MAC bit), scaled by the full-frame MAC to payload "
        f"ratio {framing:.4f}. Not measured."
    )
    return {
        "idle_w_per_lane": analog_w + estimated_w + digital_w,
        "idle_trials_w_per_lane": (analog_w + 0.5 * (estimated_w + digital_w),
                                   analog_w + 1.5 * (estimated_w + digital_w)),
        "energy_pj_per_bit": traffic_pj, "activity": KR4_LINE_ACTIVITY,
        "components": components, "idle_basis": idle_basis, "energy_basis": energy_basis,
        "activity_basis": "Clause 82 self-synchronous scrambling keeps the line toggle fraction near one half "
                          "independent of payload. The traffic energy does not scale with payload toggles.",
    }


def apply_kr4_link_default(link, attachment, *, priced=True, asserted=()):
    """Fill missing KR4 standby and traffic energy with the labeled complete-link estimate.

    Explicit endpoint inputs and assertions win. An unpriced declaration keeps unknown traffic energy.
    """
    if link.get("ethernet") != KR4:
        return
    estimate = kr4_complete_link_estimate(link)
    if estimate is None:
        return
    from noblewoods.default_assumptions import use_default

    detail = link["link_circuits"]
    reasons = detail.get("unresolved_reasons", {})
    key = f"attachments.{attachment}.complete_link"
    applied = {}
    if link.get("leakage_w_per_lane") is None and "leakage_w_per_lane" not in asserted:
        link["leakage_w_per_lane"] = use_default(
            f"{key}.idle_w_per_lane", estimate["idle_w_per_lane"], "W/lane", estimate["idle_basis"],
            sensitivity=estimate["idle_trials_w_per_lane"])
        link.setdefault("assumptions", {})["leakage_w_per_lane"] = estimate["idle_basis"]
        reasons.pop("leakage_w_per_lane", None)
        applied["leakage_w_per_lane"] = link["leakage_w_per_lane"]
    if (priced and link.get("energy_pj_per_bit") is None
            and not {"energy_pj_per_bit", "activity"} & set(asserted)):
        link["energy_pj_per_bit"] = use_default(
            f"{key}.energy_pj_per_bit", estimate["energy_pj_per_bit"], "pJ/bit", estimate["energy_basis"],
            relative_sensitivity=True)
        link["activity"] = estimate["activity"]
        link.setdefault("assumptions", {}).update(
            energy_pj_per_bit=estimate["energy_basis"], activity=estimate["activity_basis"])
        reasons.pop("energy_pj_per_bit", None)
        reasons.pop("activity", None)
        applied["energy_pj_per_bit"] = link["energy_pj_per_bit"]
    if applied:
        detail["complete_link_estimate"] = {
            "classification": "engineering estimate", "applied": applied,
            "components_w_per_lane": estimate["components"],
        }


# Labeled engineering estimates of powered idle per installed DQ lane for parallel DRAM interfaces whose
# attachment prices transfers with an endpoint budget. Keyed by the interface standard of the attached device.
DQ_LANE_IDLE_ESTIMATE_W = {
    "lpddr5": (
        0.0015,
        "Engineering estimate of powered idle per installed LPDDR5 DQ lane, both ends, with the data clock "
        "running and the lane trained but carrying no transfer: host PHY lane clocking, phase alignment and "
        "receiver bias about 1.2 mW and the device DQ receiver and data-clock tree share about 0.3 mW. Typical "
        "of LPDDR5-class interfaces in this process class and not measured. The attachment's endpoint energy "
        "budget is charged as transfer work above this floor. Evaluated at half and twice the value.",
    ),
}


# Nangate45 typical Liberty (SHA-256 8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1), DFF_X1.
# CK internal power with D = Q = 0 at the 17.2 ps transition index: rise 2.419478 fJ plus fall 4.474442 fJ.
DFF_X1_HELD_CLOCK_FJ_PER_CYCLE = 2.419478 + 4.474442
DFF_X1_CK_CAPACITANCE_FF = 0.949653
LANE_FLOPS = 2  # launch and capture, nw_link_lane_nangate45.v
# Clock net per lane: the two CK pins plus local wire and buffer stages estimated at twice the pin capacitance.
CLOCK_NET_PIN_MULTIPLE = 3


def bonded_lane_complete_standby(medium, reference, leakage):
    """Standby of a powered, clocked bonded lane carrying no transfer, at both ends."""
    from noblewoods.default_assumptions import use_default

    clock_ghz = reference["clock_ghz"]
    supply_v = 1.1  # The lane characterization corner.
    flops_fj = LANE_FLOPS * DFF_X1_HELD_CLOCK_FJ_PER_CYCLE
    nominal_net_fj = CLOCK_NET_PIN_MULTIPLE * LANE_FLOPS * DFF_X1_CK_CAPACITANCE_FF * supply_v ** 2
    net_basis = (
        "Engineering estimate of the lane's share of the receiving and launching clock nets per cycle: the two "
        f"DFF_X1 CK pins ({DFF_X1_CK_CAPACITANCE_FF} fF each in Nangate45 typical Liberty) plus local wire and "
        f"buffer stages taken as twice that capacitance, switched at {supply_v} V. Not extracted.")
    net_fj = use_default(f"{medium['catalog_key']}.lumped_endpoint.clock_net_fj_per_lane_cycle", nominal_net_fj,
                         "fJ/cycle", net_basis, relative_sensitivity=True, conditional=True)
    components = {
        "lane_cell_leakage": {"value_w": leakage, "basis": "Liberty nominal leakage"},
        "held_lane_flop_clocking": {
            "value_w": flops_fj * 1e-15 * clock_ghz * 1e9, "basis": "Liberty internal power",
            "source": f"Nangate45 typical Liberty DFF_X1 CK internal power with held data, {LANE_FLOPS} flops "
                      f"at {clock_ghz:g} GHz."},
        "clock_net_share": {"value_w": net_fj * 1e-15 * clock_ghz * 1e9, "basis": "engineering estimate",
                            "source": net_basis},
    }
    value = sum(row["value_w"] for row in components.values())
    basis = (
        f"Engineering estimate of complete bonded-lane standby, both ends, with the lane clock running and no "
        f"transfer: Liberty cell leakage {leakage * 1e6:.3f} µW, held-data clocking of the launch and capture flops "
        f"{components['held_lane_flop_clocking']['value_w'] * 1e6:.3f} µW and the lane's clock-net share "
        f"{components['clock_net_share']['value_w'] * 1e6:.3f} µW. Not measured. Pad, ESD and auxiliary "
        "signaling outside the characterized lane cells are not included.")
    return {"classification": "engineering estimate", "value": value, "basis": basis, "components": components,
            # Lane rail work in the reference UI already contains the leakage and flop clocking.
            "in_reference_pj_per_ui": (leakage * 1e3 / clock_ghz) + flops_fj * 1e-3}


def apply_lane_standby_default(link, medium, *, technology=None, explicit=False):
    """Charge installed-lane standby once from the attachment's own lane model when nothing explicit priced it.

    Assertions, endpoint characterizations and rated declarations are explicit and win. A characterized
    lumped lane that the catalog selects as a priced default takes its complete standby estimate at both
    ends; the leakage and flop clocking already in the reference UI's gross rail work are deducted once from the
    transfer price. An endpoint-budget
    attachment to a parallel DRAM interface takes that interface's labeled idle estimate. Returns the
    applied record, or None.
    """
    if explicit or link.get("leakage_w_per_lane") is not None:
        return None
    reference = link.get("link_circuits", {}).get("single_lane_reference")
    lumped = medium.get("lumped_endpoint", {})
    if reference and (lumped.get("nominal_lane_standby") or lumped.get("apply_rail_default")):
        from noblewoods.link_endpoint import bonded_lane_standby

        standby = bonded_lane_standby(medium)
        complete = bonded_lane_complete_standby(medium, reference, standby["value"])
        link["leakage_w_per_lane"] = complete["value"]
        link.setdefault("assumptions", {})["leakage_w_per_lane"] = complete["basis"]
        reference["standby_default"] = standby
        reference["complete_standby_estimate"] = complete
        reference["idle_power_status"] = complete["basis"]
        if link.get("energy_pj_per_bit") is not None:
            link["energy_pj_per_bit"] -= complete["in_reference_pj_per_ui"]
            link["assumptions"]["energy_pj_per_bit"] = (
                f"{link['assumptions'].get('energy_pj_per_bit') or ''} Lane-cell leakage and held-data flop "
                "clocking over one reference UI are deducted from gross rail work and charged as standby.").strip()
        return {"leakage_w_per_lane": complete["value"], "basis": complete["basis"]}
    idle_design = DQ_LANE_IDLE_ESTIMATE_W.get(technology)
    if technology == "ddr5" and link.get("lane_rate_gbps"):
        # One clock cycle per two transfers. This equivalent clock load includes both ends.
        clock_ghz = link["lane_rate_gbps"] / 2
        capacitance_pf, supply_v = 0.5, 1.1
        idle_design = (
            capacitance_pf * supply_v ** 2 * clock_ghz * 1e-3,
            f"Engineering estimate for a trained DDR5 lane with the clock running and DQ parked high. "
            f"Host and device PHY clocking share an assumed {capacitance_pf:g} pF effective switched load "
            f"per data lane at {supply_v:g} V and {clock_ghz:g} GHz. Idle power is C V² f. "
            "The device core standby is separate. Transfer work is incremental above idle. "
            "Evaluated at half and twice the nominal load.")
    if "endpoint_budget" in medium and idle_design:
        from noblewoods.default_assumptions import use_default

        nominal, basis = idle_design
        value = use_default(f"{medium['catalog_key']}.endpoint_budget.{technology}_idle_w_per_lane", nominal,
                            "W/lane", basis, sensitivity=(nominal / 2, 2 * nominal), conditional=True)
        link["leakage_w_per_lane"] = value
        link.setdefault("assumptions", {})["leakage_w_per_lane"] = basis
        link.setdefault("link_circuits", {})["endpoint_idle_estimate"] = {
            "classification": "engineering estimate", "interface": technology, "w_per_lane": value, "basis": basis}
        return {"leakage_w_per_lane": value, "basis": basis}
    return None


# Device side of an HBM DQ lane that a routed host lane estimate leaves out: the base-die PHY and the
# through-silicon path from the addressed core die. Labeled engineering estimates, not measurements.
HBM_DEVICE_SUPPLY_V = 1.1  # JESD238A core and TSV supply.
HBM_TSV_CROSSING_FF = 40.0
HBM_BASE_DIE_PHY_PJ_PER_BIT = 0.35
HBM_BASE_DIE_PHY_IDLE_W_PER_LANE = 1e-4
# HBM-Power (CMU-SAFARI) HBM3E 6400 MT/s data-pattern coefficients, pJ per bit, as bundled in
# physical/ramulator/devices/ayna_hbm3e_6400_h200_validated.json. A consistency bracket only: they cover the
# whole device data path, of which the array column path is priced separately.
AYNA_HBM3E_DATAPATTERN = {"floor_pJbit": 2.759, "c_dq": 1.192, "c_t2bit": 1.331, "c_busflip": 0.72}


def hbm_device_dq_estimate(technology, organization, activity):
    """Device-side DQ energy and PHY idle per lane for a routed HBM attachment, from the stack height."""
    from noblewoods.default_assumptions import use_default

    height = (organization or {}).get("components_per_instance")
    if not height:
        return None
    key = f"memory.{technology}.device_dq"
    crossings = (height + 1) / 2
    tsv_basis = (
        f"Engineering estimate of {HBM_TSV_CROSSING_FF:g} fF per die crossing for one TSV data path, including "
        "landing pads and the per-die receiver and repeater load. Not extracted.")
    tsv_ff = use_default(f"{key}.tsv_crossing_ff", HBM_TSV_CROSSING_FF, "fF", tsv_basis,
                         relative_sensitivity=True, conditional=True)
    phy_basis = (
        "Engineering estimate of the HBM base-die DQ transmitter, receiver, serializer and data-clock work per "
        f"transferred bit, {HBM_BASE_DIE_PHY_PJ_PER_BIT:g} pJ, typical of unterminated HBM3-class interfaces and "
        "not measured. The host PHY and interposer route are priced by the routed lane.")
    phy_pj = use_default(f"{key}.base_die_phy_pj_per_bit", HBM_BASE_DIE_PHY_PJ_PER_BIT, "pJ/bit", phy_basis,
                         sensitivity=(HBM_BASE_DIE_PHY_PJ_PER_BIT / 2, 2 * HBM_BASE_DIE_PHY_PJ_PER_BIT),
                         conditional=True)
    idle_basis = (
        f"Engineering estimate of {HBM_BASE_DIE_PHY_IDLE_W_PER_LANE * 1e3:g} mW per installed DQ lane of base-die "
        "PHY idle with the data clock running: receiver bias and clock distribution share. The array standby "
        "currents exclude the DQ supply. Not measured.")
    idle_w = use_default(f"{key}.base_die_phy_idle_w_per_lane", HBM_BASE_DIE_PHY_IDLE_W_PER_LANE, "W/lane",
                         idle_basis, sensitivity=(HBM_BASE_DIE_PHY_IDLE_W_PER_LANE / 2,
                                                  2 * HBM_BASE_DIE_PHY_IDLE_W_PER_LANE), conditional=True)
    # A rising transition draws C V^2 from the supply; a steady trace rises on half its toggles.
    tsv_pj = activity / 2 * crossings * tsv_ff * HBM_DEVICE_SUPPLY_V ** 2 * 1e-3
    pattern = AYNA_HBM3E_DATAPATTERN
    return {
        "classification": "engineering estimate", "pj_per_bit": phy_pj + tsv_pj, "idle_w_per_lane": idle_w,
        "components": {
            "base_die_phy_pj_per_bit": {"value": phy_pj, "basis": phy_basis},
            "tsv_pj_per_bit": {"value": tsv_pj, "basis": (
                f"{tsv_basis} Mean {crossings:g} crossings from a uniformly addressed die of a {height}-high stack, "
                f"activity {activity:g}, {HBM_DEVICE_SUPPLY_V:g} V.")},
        },
        "idle_basis": idle_basis,
        "datapattern_bracket_pj_per_bit": pattern["c_dq"] / 2 + pattern["c_t2bit"] * activity,
        "datapattern_source": ("HBM-Power HBM3E 6400 MT/s data-pattern coefficients c_dq and c_t2bit at half ones "
                               "and the lane activity, physical/ramulator/devices/"
                               "ayna_hbm3e_6400_h200_validated.json. Whole device data path, for comparison."),
    }
