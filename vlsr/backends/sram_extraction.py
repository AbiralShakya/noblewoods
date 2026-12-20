"""Verify routed SRAM extraction identity and connectivity at characterization."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re



# FreePDK45 nominal model fingerprints are pinned by the OpenRAM installer.
NOMINAL_MODELS_SHA256 = {
    "NMOS_VTG.inc": "62b301162a0889e52fd0ce590b9e5b6393a507c96b7a4825e4721143bd9a8197",
    "PMOS_VTG.inc": "c72fa9eff863aa40260e68c3226324e24ee9bbb4825c9ccfd63ee2c76aae44b1",
}
# ngspice 42+ds-3build1 and the launcher that selects its packaged loader and libraries.
NGSPICE_SHA256 = "820658317b0b54035208da41936fd6871ce924036e5ea4113a4168b821b7fc45"
NGSPICE_LIBRARIES_SHA256 = "773bea1c4cd00036ca4cda7b3e623f83df1b0984228be6cc69c2413c861a2662"
NGSPICE_LOADER_SHA256 = "1d7133d7b9f94465978b2ae8d21ca3751c8dfaaecaa2d462aeaf1ec50e5c3a90"
NGSPICE_LAUNCHER_SHA256 = "c74a924a6d0797c0a6892a0fef9a90b144bc81e9831ac24a358ff99225fe4315"
NGSPICE_STARTUP_SHA256 = {
    "spinit": "6ce47fdb8ed6d10e5d3235f9444e58b10cecb8551d8ad249de1b887775a1cd08",
    "analog.cm": "98c7c296dfd04e81f568db91c8261a07f00d8d63e63e5cc1d331451ccda30941",
    "digital.cm": "ade9c24b40ccf5f70c569207323c8ba601094546fcf33f643b28d372c41ad08e",
    "spice2poly.cm": "e7a72c943766dd728c043190cc3312362c03fee01603e9e2d5a8e157ba6bed7a",
    "table.cm": "e8af3dd72e3241fb65755681ab2b6beb99713d22d4debecf5ab0b78e48158a3f",
    "xtradev.cm": "6b68777e3c841550547605daa57e672a257301a0f7883270a0e60447e4e3421e",
    "xtraevt.cm": "f9825bc2adec32a28ef24ffa3d137937020c45052c89f858d18340a14aeba965",
}


def validate_solver_identity(hashes):
    if hashes != [NGSPICE_LAUNCHER_SHA256, NGSPICE_SHA256]:
        raise ValueError("routed RC characterization requires the pinned ngspice 42 runtime")


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def extraction_identity(manifest, manifest_sha256):
    """Bind a physical verification receipt to this geometry and simulator deck."""
    extract = manifest["extraction"]
    wired = extract["artifacts"]
    kinds = {"spice", "drc", "lvs", "log", "recipe"}
    if extract["engine"] != "Magic" or not re.fullmatch(r"8\.\d+\.\d+", extract["version"]) or set(wired) != kinds:
        raise ValueError("expected a versioned open-source Magic routed RC extraction")
    technology = extract["technology"]
    dependencies = extract["dependencies"]
    if (not technology or not dependencies or len({item["file"] for item in technology}) != len(technology)
            or not all(is_digest(item["sha256"]) and item["source"].startswith("https://")
                       and item["revision"].strip() and item["license"].strip()
                       for item in (*technology, *dependencies))):
        raise ValueError("missing pinned extraction technology inputs")
    geometry = manifest["artifacts"]
    checksums = {key: wired[key]["sha256"] for key in sorted(kinds)}
    inputs = {"gds": geometry["gds"]["sha256"], "schematic": geometry["spice"]["sha256"]}
    outputs = {**inputs, "spice": checksums["spice"]}
    if (extract["inputs_sha256"] != inputs or extract["verification"] != {
            "drc": {"status": "pass", "gds": inputs["gds"]},
            "lvs": {"status": "pass", **outputs},
    } or not all(map(is_digest, (*checksums.values(), *inputs.values(), extract["executable_sha256"])))
            or len(set((*checksums.values(), *inputs.values()))) != len(kinds) + len(inputs)):
        raise ValueError("extraction, DRC and LVS must bind the same routed GDS, schematic and simulator SPICE")
    binding = extract.get("simulator_bindings")
    witnesses = {}
    if binding is not None:
        for key in ("simulator_bindings", "terminal_identity", "terminal_roles"):
            witnesses[f"{key}_sha256"] = extract[key]["sha256"]
        hashes = [*witnesses.values(), *checksums.values(), *inputs.values()]
        if not all(map(is_digest, hashes)) or len(set(hashes)) != len(hashes):
            raise ValueError("expected distinct simulator binding and physical terminal artifacts")
    return {"manifest_sha256": manifest_sha256, "engine": extract["engine"], "version": extract["version"],
            "executable_sha256": extract["executable_sha256"],
            "technology_sha256": {item["file"]: item["sha256"] for item in technology},
            "dependencies": dependencies, "inputs_sha256": inputs, "artifacts_sha256": checksums,
            **witnesses}


def _artifact(directory, item):
    relative = Path(item["file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("extraction artifacts must use paths inside the bundle")
    target = (directory / relative).resolve()
    if not target.is_relative_to(directory) or not target.is_file() or fingerprint(target) != item["sha256"]:
        raise ValueError(f"extraction artifact {target.name} differs from the accepted manifest")
    return target


def _physical_reports(directory, manifest, identity):
    artifacts = manifest["extraction"]["artifacts"]
    reports = {name: json.loads(_artifact(directory, artifacts[name]).read_text()) for name in ("log", "drc", "lvs")}
    log, drc, lvs = (reports[key] for key in ("log", "drc", "lvs"))
    inputs = identity["inputs_sha256"]
    spice = identity["artifacts_sha256"]["spice"]
    counts = log["element_counts"]
    if (drc["layout_sha256"] != inputs["gds"] or type(drc["violations"]) is not int or drc["violations"] != 0
            or lvs["inputs_sha256"] != {**inputs, "spice": spice}
            or any(type(lvs[key]) is not int or lvs[key] != 0 for key in ("unmatched_devices", "unmatched_nets"))
            or not all(type(lvs[key]) is int and lvs[key] > 0 for key in ("matched_devices", "matched_nets"))
            or log["layout_sha256"] != inputs["gds"] or log["spice_sha256"] != spice
            or log["tool"] != {key: identity[key] for key in ("engine", "version", "executable_sha256")}
            or log["technology_sha256"] != identity["technology_sha256"]
            or log["recipe_sha256"] != identity["artifacts_sha256"]["recipe"]
            or log["layout_scope"] != "complete" or log["technology_scope"] != "qualified"
            or type(log["unresolved_cuts"]) is not int or log["unresolved_cuts"] != 0
            or log["coupling_capacitance"] is not True or log["distributed_resistance"] is not True
            or not all(type(counts[key]) is int and counts[key] > 0 for key in ("mos", "resistors", "capacitors"))):
        raise ValueError("Magic extraction and physical verification reports do not substantiate the manifest")
    return counts


def verify_extraction_sources(directory, manifest):
    extract = manifest["extraction"]
    _artifact(directory, extract["artifacts"]["recipe"])
    for item in (*extract["technology"], *extract["dependencies"]):
        _artifact(directory, item)



def extraction_bundle(path, expected):
    """Check the accepted bundle against its original GDS, LVS and extraction files."""
    path = path.resolve()
    raw = path.read_bytes()
    if not is_digest(expected) or sha256(raw).hexdigest() != expected:
        raise ValueError("extraction manifest differs from its accepted SHA-256")
    manifest = json.loads(raw)
    identity = extraction_identity(manifest, expected)

    physical = {key: _artifact(path.parent, manifest["artifacts"][key]) for key in ("gds", "lef", "spice", "config")}
    artifacts = manifest["extraction"]["artifacts"]
    spice = _artifact(path.parent, artifacts["spice"])
    verify_extraction_sources(path.parent, manifest)
    counts = _physical_reports(path.parent, manifest, identity)
    schematic = physical["spice"].read_text()
    top = manifest["top"]
    if spice_pins(schematic, top) != spice_pins(spice.read_text(), top):
        raise ValueError("extracted SRAM top pin names and order differ from OpenRAM stimulus")
    return manifest, identity, physical["config"], spice, counts


def statements(text):
    """Tokenize standard SPICE continuation lines without interpreting device parameters."""
    current = []
    for line in text.splitlines():
        line = line.strip().lower().partition("$")[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            if not current:
                raise ValueError("orphan SPICE continuation")
            current.extend(line[1:].split())
        else:
            if current:
                yield current
            current = line.split()
    if current:
        yield current


def spice_pins(text, top):
    headers = [line[2:] for line in statements(text) if line[:2] == [".subckt", top.lower()]]
    if len(headers) != 1 or not headers[0] or len(set(headers[0])) != len(headers[0]):
        raise ValueError(f"SPICE needs one {top} subcircuit with distinct ordered pins")
    return headers[0]


def _positive_component(token):
    match = re.fullmatch(r"(\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(meg|[tgkmunpfa])?", token)
    if match is None:
        raise ValueError(f"expected an explicit scalar SPICE resistance or capacitance, got {token}")
    units = {"t": 12, "g": 9, "meg": 6, "k": 3, "m": -3, "u": -6, "n": -9,
             "p": -12, "f": -15, "a": -18, None: 0}
    value = float(match[1]) * 10.0 ** units[match[2]]
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected positive finite SPICE resistance or capacitance, got {token}")


def _circuits(text, *, schematic=False):
    circuits = {}
    body = None
    master = None
    ended = False
    for line in statements(text):
        if ended:
            raise ValueError("unexpected statement after SPICE .end")
        if line[0] == ".subckt" and len(line) >= 2 and body is None and line[1] not in circuits:
            body = []
            master = line[1]
            circuits[master] = (line[2:], body)
        elif (line[0] == ".ends" and body is not None
              and (line[1:] in ([], [master]) or (schematic and len(line) == 2))):
            body = None
        elif schematic and line == [".end"] and body is None:
            ended = True
        elif body is not None and line[0][0] in "xmrc" and not line[0].startswith("."):
            body.append(line)
        else:
            raise ValueError(f"unsupported statement in self-contained extracted SPICE: {line[0]}")
    if body is not None:
        raise ValueError("unterminated extracted SPICE subcircuit")
    return circuits


def verify_active_paths(text, top, probes, expected_cells, counts=None, *, bindings=None):
    """Trace actual bench vectors through instance pins and extracted device terminals."""
    if bindings is not None:
        return bindings.active_paths(probes)
    circuits = _circuits(text)
    resistors = defaultdict(set)
    capacitances = []
    terminals = Counter()
    aliases = {}
    cell_count = 0
    sense_amps, multiplexers, selected_cell = [], [], []
    element_counts = Counter()
    drivers = set()
    root = "xsram."
    expected_probes = {"bl", "br", "sense", "q", "qbar", "dout"}
    if set(probes) != expected_probes or len(set(probes.values())) != len(expected_probes):
        raise ValueError("extracted SPICE needs distinct measured bitline, sense and storage probes")
    wanted = set(probes.values()) - {probes["dout"]}
    cell_path = probes["q"].rsplit(".", 1)[0] + "."

    def visit(master, path, ports, ancestors):
        nonlocal cell_count
        if master in ancestors or master not in circuits:
            raise ValueError(f"unresolved or recursive extracted SPICE subcircuit {master}")
        pins, devices = circuits[master]
        if len(pins) != len(ports) or len(set(pins)) != len(pins):
            raise ValueError(f"extracted SPICE pin arity differs at {path}")
        mapping = dict(zip(pins, ports))

        def node(name):
            full = path + name
            resolved = "0" if name == "0" else mapping.get(name, full)
            if full in wanted:
                aliases[full] = resolved
            return resolved

        transistor_ports = [(node(args[0]), node(args[1]), node(args[2])) for name, *args in devices
                            if name.startswith("m") and len(args) >= 5]
        contacts = {terminal for a, _, b in transistor_ports for terminal in (a, b)}
        if master == "cell_1rw":
            cell_count += 1
            if path == cell_path:
                selected_cell.extend((node("bl"), node("br"), contacts))
        if master == "sense_amp":
            sense_amps.append((node("dout"), node("en"), node("bl"), node("br"), transistor_ports, contacts))
        elif master.endswith("_column_mux"):
            multiplexers.append(transistor_ports)
        elif master != "cell_1rw":
            drivers.update(contacts)
        names = set()
        for name, *args in devices:
            if name in names:
                raise ValueError(f"duplicate extracted device {path}{name}")
            names.add(name)
            kind = name[0]
            if kind == "x":
                visit(args[-1], path + name + ".", [node(pin) for pin in args[:-1]], ancestors | {master})
            elif kind == "m":
                if len(args) < 5:
                    raise ValueError(f"invalid extracted MOS device {path}{name}")
                terminals.update(set(map(node, args[:4])))
                element_counts["mos"] += 1
            else:
                if len(args) != 3:
                    raise ValueError(f"expected explicit two-terminal RC device {path}{name}")
                left, right = map(node, args[:2])
                _positive_component(args[2])
                element_counts["resistors" if kind == "r" else "capacitors"] += 1
                if left == right:
                    raise ValueError(f"shorted extracted RC device {path}{name}")
                if kind == "r":
                    resistors[left].add(right)
                    resistors[right].add(left)
                else:
                    capacitances.append((left, right))

    top = top.lower()
    pins = circuits[top][0]
    supply = {"0", root + "vdd"}
    ports = ["0" if pin == "gnd" else root + pin for pin in pins]
    terminals.update(ports)
    visit(top, root, ports, set())
    if counts is not None and any(counts[key] != element_counts[key] for key in ("mos", "resistors", "capacitors")):
        raise ValueError("extracted SPICE element inventory differs from the Magic output receipt")
    if (cell_count != expected_cells or set(aliases) != wanted or len(selected_cell) != 3
            or probes["dout"] not in pins or probes["qbar"].rsplit(".", 1)[0] + "." != cell_path):
        raise ValueError("extracted SPICE addressable cell inventory or measurement nodes differ")
    for name in ("q", "qbar"):
        if not terminals[aliases[probes[name]]]:
            raise ValueError(f"extracted storage node {name} must be connected to device terminals")

    def connected(start):
        seen = {start}
        pending = [start]
        while pending:
            for peer in resistors.get(pending.pop(), ()):
                if peer not in seen:
                    seen.add(peer)
                    pending.append(peer)
        return seen

    ground = connected("0")
    rails = ground | connected(root + "vdd")
    nets = {name: connected(aliases[probes[name]]) for name in ("bl", "br", "sense")}
    if sum(map(len, nets.values())) != len(set().union(*nets.values())):
        raise ValueError("measured bitlines and sense enable are shorted in extracted SPICE")
    if any(pin not in nets[name] for name, pin in zip(("bl", "br"), selected_cell[:2])):
        raise ValueError("measured bitlines must reach the addressed storage cell")
    output = connected(root + probes["dout"])
    amps = [(en, bl, br, ports, contacts) for dout, en, bl, br, ports, contacts in sense_amps if dout in output]
    if len(amps) != 1:
        raise ValueError("cannot identify the selected sense amplifier through the measured output")
    enable, amp_bl, amp_br, amp_ports, amp_contacts = amps[0]
    sense = nets["sense"]
    selected_gates = {gate for drain, gate, source in amp_ports if gate in sense
                      and (drain in ground or source in ground)}
    if (enable not in sense or len(selected_gates) != 1
            or not (drivers & (sense - selected_gates))):
        raise ValueError("cannot trace interconnect resistance to the selected sense amplifier enable gate")

    def resistive_between(left, right):
        return bool(left and right and len(left | right) >= 2)

    # Match both wires to the same column switch and select gate when the compiler uses column muxing.
    switch_pairs = []
    amp_side = {name: connected(pin) for name, pin in (("bl", amp_bl), ("br", amp_br))}
    if amp_side["bl"] & amp_side["br"]:
        raise ValueError("selected sense amplifier bitline inputs are shorted")
    for ports in multiplexers:
        matches = {}
        for name in ("bl", "br"):
            matches[name] = [(a, gate, b) for drain, gate, source in ports
                             for a, b in ((drain, source), (source, drain))
                             if a in nets[name] and b in amp_side[name]]
        for left in matches["bl"]:
            for right in matches["br"]:
                if right[1] in connected(left[1]):
                    switch_pairs.append((left, right))
    direct = all(nets[name] == amp_side[name] for name in ("bl", "br"))
    if not direct and len(switch_pairs) != 1:
        raise ValueError("cannot trace the addressed bitline pair to the selected sense amplifier")
    receivers = {"sense": selected_gates.pop()}
    for index, name in enumerate(("bl", "br")):
        cell_contacts = selected_cell[2] & nets[name]
        amp_inputs = amp_contacts & amp_side[name]
        if direct:
            live_resistance = resistive_between(cell_contacts, amp_inputs)
        else:
            mux_in, _, mux_out = switch_pairs[0][index]
            live_resistance = (resistive_between(cell_contacts, {mux_in})
                               or resistive_between({mux_out}, amp_inputs))
        if not cell_contacts or len(amp_inputs) != 1 or not live_resistance:
            raise ValueError(f"expected interconnect resistance between live terminals on {name}")
        receivers[name] = next(iter(amp_inputs))
    for name, nodes in nets.items():
        if nodes & rails or sum(bool(terminals[node]) for node in nodes) < 2:
            raise ValueError(f"expected interconnect resistance between live terminals on {name}")
        caps = ((b if a in nodes else a) for a, b in capacitances if (a in nodes) != (b in nodes))
        ground_cap, coupled = False, False
        for peer in caps:
            if peer in ground:
                ground_cap = True
            elif peer not in rails and not coupled:
                coupled = any(terminals[node] for node in connected(peer))
            if ground_cap and coupled:
                break
        if not (ground_cap and coupled):
            raise ValueError(f"expected grounded and live inter-net coupling capacitance on {name}")
    return receivers


def check_extracted_record(path, manifest, table, manifest_sha256):
    """Check installed release measurements against their extracted SPICE artifact."""
    identity = extraction_identity(manifest, manifest_sha256)
    if table["extraction"] != identity or table["netlist_sha256"] != identity["artifacts_sha256"]["spice"]:
        raise ValueError("hot SRAM table must bind the accepted RC-extracted SPICE")
    item = manifest["extraction"]["artifacts"]["spice"]
    directory = path.resolve().parent
    counts = _physical_reports(directory, manifest, identity)
    verify_extraction_sources(directory, manifest)
    spice = _artifact(directory, item)
    from .sram_bindings import load_simulator_bindings

    bindings = load_simulator_bindings(directory, manifest, identity, spice, counts, required=True)
    if (table.get("idle_receivers") != bindings.idle
            or table.get("pulse_receivers") != bindings.pulse_receivers(table["rc_active_probes"]["q"])):
        raise ValueError("installed control observations differ from the accepted simulator bindings")
    actual = bindings.active_paths(table["rc_active_probes"])
    if actual != table["receiver_nodes"] or actual["sense"] != table["sense_receiver"]:
        raise ValueError("installed extraction and measured sense receiver differ")
    return bindings


def check_failed_corner(row, table, directory):
    """Check that a published failure refers to a completed electrical observation."""
    evidence = json.loads(verified_measurement_text(directory, row["evidence_sha256"]))
    if (evidence["temperature_c"] != row["temperature_c"]
            or evidence["netlist_sha256"] != table["netlist_sha256"]
            or evidence["manifest_sha256"] != table["extraction"]["manifest_sha256"]
            or evidence["status"] != "unqualified" or evidence["reason"] != row["reason"]
            or set(evidence["stage_receipts"]) != {"search", "access", "idle"}
            or not all(map(is_digest, evidence["stage_receipts"].values()))):
        raise ValueError("failed SRAM corner does not identify its admitted electrical evidence")


def finite_positive(value):
    return value is not None and 0 < value < math.inf


def validate_idle(result, temperature, vdd):
    if result["returncode"] != 0 or not result["klu"]:
        raise ValueError(f"{temperature:g} C: idle transient returned {result['returncode']} (KLU={result['klu']})")
    watts, settle_w = result["leakage_w"], result["settling_check_w"]
    if (not all(map(finite_positive, (watts, settle_w)))
            or abs(watts - settle_w) > result["max_relative_idle_delta"] * watts):
        raise ValueError(f"{temperature:g} C: idle power did not settle ({settle_w} W, {watts} W)")
    controls = result["control_levels_v"]
    if (not all(value is not None and math.isfinite(value) for value in controls.values())
            or any(controls[name] > 0.1 * vdd for name in ("wordline", "sense", "write"))
            or controls["precharge"] < 0.9 * vdd):
        raise ValueError(f"{temperature:g} C: idle controls did not stay deselected ({controls})")


def validate_access(full, temperature, vdd, *, extracted=False):
    """Check the full-netlist read, write, sense and receiving-edge measurements."""
    raw = full["meas_raw"]
    simulated_ns = full.get("stimulus_period_ns")
    if not finite_positive(simulated_ns):
        raise ValueError(f"{temperature:g} C: missing measured stimulus period")
    delays = [raw.get(key) for key in ("delay_lh0", "delay_hl0")]
    slews = [raw.get(key) for key in ("slew_lh0", "slew_hl0")]
    levels = [raw.get(key) for key in ("v_delay_lh0", "v_delay_hl0")]
    period_s = simulated_ns * 1e-9
    # Match OpenRAM's signed crossing check. A crossing before the falling
    # clock edge can capture precharge. The other edge must show a valid read.
    if (not all(delay is not None and abs(delay) <= period_s / 2 for delay in delays)
            or not any(delay > 0 for delay in delays)
            or not all(slew is not None and 0 <= slew <= limit for slew, limit in zip(slews, (period_s, period_s / 2)))
            or not all(level is not None and math.isfinite(level) for level in levels)):
        raise ValueError(f"{temperature:g} C: incomplete read transitions: delays={delays} s, slews={slews} s, levels={levels} V")
    if levels[0] < 0.9 * vdd or levels[1] > 0.1 * vdd:
        raise ValueError(f"{temperature:g} C: full-netlist read levels fall outside the 90/10% qualification bounds")
    end_levels = [raw.get(f"v_dout_read_end_{data}0") for data in ("one", "zero")]
    if (not all(value is not None and math.isfinite(value) for value in end_levels)
            or end_levels[0] < 0.9 * vdd or end_levels[1] > 0.1 * vdd):
        raise ValueError(f"{temperature:g} C: incorrect output at the end of an active read cycle")
    sense_names = ("delay_sen_receiver_one0", "delay_sen_receiver_zero0") if extracted else (
        "delay_sen_read_one0", "delay_sen0")
    sense = [raw.get(key) for key in sense_names]
    if not all(value is not None and 0 <= value <= period_s / 2 for value in sense):
        raise ValueError(f"{temperature:g} C: invalid sense-enable delays {sense} s for {simulated_ns:g} ns period")
    preclock = [raw.get(key) for key in ("v_preclock_lh0", "v_preclock_hl0")]
    if not all(value is not None and math.isfinite(value) for value in preclock):
        raise ValueError(f"{temperature:g} C: missing pre-clock read output samples")
    precharged = (preclock[0] >= 0.9 * vdd, preclock[1] <= 0.1 * vdd)
    if any(delay < 0 and not held for delay, held in zip(delays, precharged)):
        raise ValueError(f"{temperature:g} C: pre-clock crossing did not hold the expected read level")
    sensed_output = [raw.get(f"v_dout_sense_{data}0") for data in ("one", "zero")]
    if not all(value is not None and math.isfinite(value) for value in sensed_output):
        raise ValueError(f"{temperature:g} C: missing output levels at sense enable")
    valid_at_sense = (sensed_output[0] >= 0.9 * vdd, sensed_output[1] <= 0.1 * vdd)
    if any(delay < enabled and not valid for delay, enabled, valid in zip(delays, sense, valid_at_sense)):
        raise ValueError(f"{temperature:g} C: output crossing before sense enable did not hold the expected level")
    bitlines = {}
    sensed_bitlines = {}
    for value, discharged, charged in (("zero", "bl", "br"), ("one", "br", "bl")):
        voltages = {side: raw.get(f"v_{side}_read_{value}0") for side in ("bl", "br")}
        low, high = voltages[discharged], voltages[charged]
        if (low is None or high is None or not all(map(math.isfinite, (low, high)))
                or low >= 0.9 * vdd or high - low <= 0.1 * vdd):
            raise ValueError(f"{temperature:g} C: read {value} did not develop the expected bitline differential")
        bitlines[value] = voltages
        sensed = {side: raw.get(f"v_{side}_sense_{value}0") for side in ("bl", "br")}
        low, high = sensed[discharged], sensed[charged]
        if low is None or high is None or not all(map(math.isfinite, (low, high))) or high <= low:
            raise ValueError(f"{temperature:g} C: read {value} bitline polarity was incorrect at sense enable")
        if extracted:
            receiver = {side: raw.get(f"v_{side}_receiver_{value}0") for side in ("bl", "br")}
            low, high = receiver[discharged], receiver[charged]
            if low is None or high is None or not all(map(math.isfinite, (low, high))) or high <= low:
                raise ValueError(f"{temperature:g} C: receiving bitline polarity was incorrect at sense enable")
            sensed.update({f"{side}_receiver": level for side, level in receiver.items()})
        sensed_bitlines[value] = sensed
    states = {}
    for key, value in raw.items():
        if state := re.fullmatch(r"v_(q|qbar)_(a[01]+_b\d+)_(read|write)_(zero|one)0", key):
            node, cell, op, data = state.groups()
            states.setdefault(cell, {})[op, node, data] = value
    if not states:
        raise ValueError(f"{temperature:g} C: missing full-netlist bitcell measurements")
    for cell, measured in states.items():
        for op in ("read", "write"):
            for node, data, high in (("q", "zero", False), ("qbar", "zero", True),
                                     ("q", "one", True), ("qbar", "one", False)):
                value = measured.get((op, node, data))
                if (value is None or not math.isfinite(value)
                        or (value < 0.9 * vdd if high else value > 0.1 * vdd)):
                    raise ValueError(f"{temperature:g} C: {op} {data} left {cell} {node} at {value} V, expected {'high' if high else 'low'}")

    powers = {}
    for op in ("read", "write"):
        samples = [raw.get(f"{op}{bit}_power0") for bit in (0, 1)]
        if not all(map(finite_positive, samples)):
            raise ValueError(f"{temperature:g} C: full-netlist {op} is missing measured power")
        powers[op] = samples
    return powers, {
        "full_netlist_read_crossings_ns": dict(zip(("rise", "fall"), [delay * 1e9 for delay in delays])),
        "full_netlist_read_slews_ns": dict(zip(("rise", "fall"), [slew * 1e9 for slew in slews])),
        "full_netlist_read_levels_v": dict(zip(("high", "low"), levels)),
        "full_netlist_read_end_levels_v": dict(zip(("high", "low"), end_levels)),
        "full_netlist_sense_enable_ns": dict(zip(("one", "zero"), [value * 1e9 for value in sense])),
        "full_netlist_read_preclock_v": dict(zip(("rise", "fall"), preclock)),
        "full_netlist_sensed_output_v": dict(zip(("rise", "fall"), sensed_output)),
        "full_netlist_read_bitlines_v": bitlines,
        "full_netlist_sensed_bitlines_v": sensed_bitlines,
        "full_netlist_cell_state_v": {cell: {"_".join(key): value for key, value in measured.items()}
                                      for cell, measured in states.items()},
    }




def solver_listing_readings(text):
    return {name.lower(): float(value) for name, value in
            re.findall(r"^\s*(\w+)\s*=\s*([-0-9.eE+]+)", text, re.M)}


def transient_readings(text, temperature):
    """Read a completed ngspice transient at the requested temperature."""
    temperatures = re.findall(r"^Doing analysis at TEMP = ([-+.\d]+) and TNOM =", text, re.M)
    rows = re.findall(r"^No\. of Data Rows\s*:\s*(\d+)\s*$", text, re.M)
    if ("Using KLU as Direct Linear Solver" not in text or len(temperatures) != 1
            or float(temperatures[0]) != temperature or len(rows) != 1 or int(rows[0]) < 2):
        raise ValueError(f"{temperature:g} C: expected one completed KLU transient at the measured corner")
    return solver_listing_readings(text)


def verified_measurement_text(directory, digest):
    if not is_digest(digest):
        raise ValueError("invalid installed measurement artifact digest")
    return _artifact(directory, {"file": f"sram_evidence/{digest}.txt", "sha256": digest}).read_text(errors="replace")


def liberty_timing(text):
    temperature = re.search(r"\bnom_temperature\s*:\s*([-+\d.]+)\s*;", text)
    period = re.search(r'timing_type\s*:\s*"minimum_period".*?values\("([0-9.eE+-]+)"\)', text, re.S)
    delays = re.findall(r"pin\(dout0\[[^\]]*\]\)\{.*?cell_rise\(CELL_TABLE\)\s*\{\s*values\((.*?)\);"
                        r".*?cell_fall\(CELL_TABLE\)\s*\{\s*values\((.*?)\);", text, re.S)
    if not temperature or not period or not delays:
        raise ValueError("expected OpenRAM TT Liberty timing and read delay tables")
    # OpenRAM emits one timing table per output bus, repeated for its member pins.
    delay = max(float(value) for group in delays[-1] for value in re.findall(r"[0-9.eE+-]+", group))
    return float(temperature[1]), float(period[1]), delay

def validate_measurement_record(row, table, directory, *, bindings=None):
    """Recompute receiving-edge, power and idle qualification from captured measurements."""
    if table["models_sha256"] != NOMINAL_MODELS_SHA256 or table["versions"]["openram"] != "1.2.48":
        raise ValueError("installed RC characterization requires the pinned OpenRAM and FreePDK45 model cards")
    validate_solver_identity(table["simulator_files_sha256"])
    if table["simulator_libraries_sha256"] != NGSPICE_LIBRARIES_SHA256:
        raise ValueError("installed measurement does not identify the pinned ngspice loader and libraries")
    if table["simulator_startup_sha256"] != NGSPICE_STARTUP_SHA256:
        raise ValueError("installed measurement does not identify the pinned ngspice startup and module files")
    temperature, vdd = row["temperature_c"], table["vdd"]
    liberty = verified_measurement_text(directory, row["liberty_sha256"])
    if (liberty_timing(liberty) != (temperature, row["min_period_ns"], row["read_delay_ns"])
            or row["qualified_read_delay_ns"] != max(row["read_delay_ns"], row["stimulus_period_ns"] / 2)):
        raise ValueError("installed read delay does not reproduce the same-corner Liberty and receiving edge")
    access, idle = row["measured_access"], row["measured_idle"]
    if bindings is None:
        raise ValueError("installed RC characterization requires accepted physical simulator bindings")
    from .sram_bindings import check_execution_program, idle_control_levels, validate_routed_pulses

    executions = row["executed_programs"]
    if set(executions) != {"search", "access", "idle"}:
        raise ValueError("installed RC characterization requires all executed program receipts")
    programs = {}
    for stage, execution in executions.items():
        def load(name):
            return verified_measurement_text(directory, execution["files"][name])

        check_execution_program(execution, load, bindings, table, stage, temperature)
        programs[stage] = load(execution["stimulus"])
        if stage in {"access", "idle"}:
            measured = row[f"measured_{stage}"]
            if (execution["files"][execution["listing"]] != measured["listing_sha256"]
                    or execution["files"][execution["stimulus"]] != measured["stimulus_sha256"]):
                raise ValueError(f"installed {stage} listing does not belong to the executed program")
    if (programs["access"] != programs["search"].replace('.include "trimmed.sp"', '.include "sram_full.sp"')
            or executions["search"]["files"]["delay_meas.compiler.sp"]
            != executions["access"]["files"]["delay_meas.compiler.sp"]):
        raise ValueError("installed access did not extend the executed final-search program")
    validate_routed_pulses(access["raw"], vdd)
    for stage, stimulus in ((access, "stimulus_sha256"), (idle, "idle_stimulus_sha256")):
        if (stage["netlist_sha256"] != table["netlist_sha256"] or stage["stimulus_sha256"] != row[stimulus]
                or stage["sense_receiver"] != table["sense_receiver"]
                or not is_digest(stage["listing_sha256"])
                or type(stage["returncode"]) is not int or stage["returncode"] != 0 or stage["klu"] is not True):
            raise ValueError("installed access and idle results must use the same extracted deck and receiving probe")
        listing = verified_measurement_text(directory, stage["listing_sha256"])
        if transient_readings(listing, temperature) != stage["raw"]:
            raise ValueError("installed raw measurements do not reproduce the pinned ngspice listing")
    powers, measured = validate_access({"meas_raw": access["raw"], "stimulus_period_ns": row["stimulus_period_ns"]},
                                       temperature, vdd, extracted=True)
    if (any(row.get(key) != value for key, value in measured.items())
            or any(row[f"{kind}_power_w_by_value"] != dict(zip(("0", "1"), samples))
                   for kind, samples in powers.items())):
        raise ValueError("installed access summaries differ from the captured receiving-edge and power measurements")
    a, b = table["settling_window_ns"]
    c, d = table["idle_window_ns"]
    idle_raw = idle["raw"]
    controls = idle_control_levels(idle_raw, table["idle_receivers"])
    idle_result = {
        "returncode": idle["returncode"], "klu": idle["klu"], "leakage_w": -vdd * idle_raw["i_idle"],
        "settling_check_w": -vdd * idle_raw["i_settle"], "max_relative_idle_delta": table["max_relative_idle_delta"],
        "control_levels_v": controls,
    }
    if (b != c or b - a != 2 or d - c != 2 or not 0 <= idle_result["max_relative_idle_delta"] <= 0.01
            or any(row[key] != idle_result[key] for key in ("leakage_w", "settling_check_w"))
            or row["idle_control_levels_v"] != idle_result["control_levels_v"]):
        raise ValueError("installed idle summary differs from the measured settled rail and control signals")
    validate_idle(idle_result, temperature, vdd)
