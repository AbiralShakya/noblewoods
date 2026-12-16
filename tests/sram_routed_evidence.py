"""Synthetic routed OpenRAM evidence for native SRAM runtime tests.

The bundle is complete for the routed-macro checks: a compiler reference schematic, a flat
RC-extracted deck, physical terminal ownership and roles, compiler-to-physical simulator node
bindings, and the executed search, access and idle programs with their solver namespace
readbacks. Every value is a test input. The production validators check it unchanged.
"""
import copy
import json
from hashlib import sha256
from pathlib import Path

from noblewoods.backends.sram_bindings import (
    ROOT, SimulatorBindings, _compiler_nodes, access_measurement_program, idle_control_names, idle_control_program,
    namespace_program, pulse_measurements,
)
from noblewoods.backends.sram_extraction import (
    NGSPICE_LAUNCHER_SHA256, NGSPICE_LIBRARIES_SHA256, NGSPICE_SHA256, NGSPICE_STARTUP_SHA256, NOMINAL_MODELS_SHA256,
)

PINS = ["din0[0]", "addr0[0]", "csb0", "web0", "clk0", "dout0[0]", "vdd", "gnd"]
BENCH_PINS = ["din0_0", "a0_0", "csb0", "web0", "clk0", "dout0_0", "vdd", "0"]
IDLE_PINS = ["din0_0", "addr0_0", "csb0", "web0", "clk0", "dout0_0", "vdd", "0"]
IDLE_ROLES = ("wordline", "sense", "write", "precharge")
# Each routed conductor: (schematic net, physical driver landing, physical receiver landing).
WIRES = {
    "bl": [("bl", "bl_r", "bl_d")],
    "br": [("br", "br_r", "br_d")],
    "wordline": [("wl", "wl_d", "wl_r")],
    "sense": [("s_en0", "sense_d", "sense_r")],
    "write": [("w_en0", "write_d", "write_r")],
    "write_data": [("din0[0]", "din0[0]", "din_dff"), ("data_q", "data_dff", "write_data_r")],
    "read_data": [("dout0[0]", "output", "dout0[0]")],
    "precharge": [("p_en_bar0", "precharge_d", "precharge_r")],
}
SELECTED = "xcell0"
Q = f"{ROOT}{SELECTED}.q"
PROBES = {"bl": "xsram.bl", "br": "xsram.br", "q": Q, "qbar": Q + "_bar", "sense": "xsram.s_en0", "dout": "dout0[0]"}
ROLES = {
    "bl": [[[f"{SELECTED}/mbl", "d"], ["xamp/mr0", "g"]]],
    "br": [[[f"{SELECTED}/mbr", "d"], ["xamp/mr1", "g"]]],
    "wordline": [[["md2", "d"], [f"{SELECTED}/mbl", "g"]]],
    "sense": [[["md3", "d"], ["xamp/mr3", "g"]]],
    "write": [[["md4", "d"], ["xwrite/mr4", "g"]]],
    "write_data": [[["din0[0]", "port"], ["xreg/mi", "g"]], [["xreg/mq", "d"], ["xwrite/mr5", "g"]]],
    "read_data": [[["xamp/md6", "d"], ["dout0[0]", "port"]]],
    "precharge": [[["md7", "d"], ["xprecharge/mr7", "g"]]],
}
PERIPHERY = {
    "xreg/m0": "mreg register_r vdd gnd gnd nmos",
    "xreg/mi": "mregi register_r din_dff gnd gnd nmos",
    "xreg/mq": "mregq data_dff register_r vdd vdd pmos",
    "xamp/mr0": "mr0 recv0 bl_d gnd gnd nmos",
    "xamp/mr1": "mr1 recv1 br_d gnd gnd nmos",
    "xamp/mr3": "mr3 recv3 sense_r gnd gnd nmos",
    "xamp/md6": "md6 output recv3 vdd vdd pmos",
    "xwrite/mr4": "mr4 bl_d write_r gnd gnd nmos",
    "xwrite/mr5": "mr5 br_d write_data_r gnd gnd nmos",
    "xprecharge/mr7": "mr7 bl_r precharge_r vdd vdd pmos",
    "mselect": "mselect csb0 clk0 vdd vdd pmos",
    "md2": "md2 wl_d clk0 vdd vdd pmos",
    "md3": "md3 sense_d clk0 vdd vdd pmos",
    "md4": "md4 write_d clk0 vdd vdd pmos",
    "md7": "md7 precharge_d clk0 vdd vdd pmos",
}
SCHEMATIC_LIBRARY = """* Compiler reference
.subckt cell_1rw bl br wl vdd gnd
mbl bl wl q gnd nmos
mbr br wl q_bar gnd nmos
m0 q q_bar vdd vdd pmos
m1 q_bar q gnd gnd nmos
.ends
.subckt dff d q clk vdd gnd
m0 state vdd gnd gnd nmos
mi state d gnd gnd nmos
mq q state vdd vdd pmos
.ends
.subckt amp bl br dout en vdd gnd
mr0 recv0 bl gnd gnd nmos
mr1 recv1 br gnd gnd nmos
mr3 recv3 en gnd gnd nmos
md6 dout recv3 vdd vdd pmos
.ends
.subckt driver din bl br en vdd gnd
mr4 bl en gnd gnd nmos
mr5 br din gnd gnd nmos
.ends
.subckt precharge bl br en_bar vdd
mr7 bl en_bar vdd vdd pmos
.ends
"""
SCHEMATIC_PERIPHERY = """xreg din0[0] data_q clk0 vdd gnd dff
xamp bl br dout0[0] s_en0 vdd gnd amp
xwrite data_q bl br w_en0 vdd gnd driver
xprecharge bl br p_en_bar0 vdd precharge
mselect csb0 clk0 vdd vdd pmos
md2 wl clk0 vdd vdd pmos
md3 s_en0 clk0 vdd vdd pmos
md4 w_en0 clk0 vdd vdd pmos
md7 p_en_bar0 clk0 vdd vdd pmos
"""
# Synthetic compiler measurement program in the compiler's bench namespace (instance x<top>).
COMPILER_PROGRAM = """.meas tran delay_lh0 TRIG v(clk0) VAL=0.5 FALL=1 TD=10n TARG v(dout0_0) VAL=0.5 RISE=1 TD=10n
.meas tran delay_hl0 TRIG v(clk0) VAL=0.5 FALL=1 TD=20n TARG v(dout0_0) VAL=0.5 FALL=1 TD=20n
.meas tran delay_sen0 TRIG v(clk0) VAL=0.5 FALL=1 TD=20n TARG v({x}.s_en0) VAL=0.5 RISE=1 TD=20n
.meas tran slew_lh0 TRIG v(dout0_0) VAL=0.1 RISE=1 TD=10n TARG v(dout0_0) VAL=0.9 RISE=1 TD=10n
.meas tran slew_hl0 TRIG v(dout0_0) VAL=0.9 FALL=1 TD=20n TARG v(dout0_0) VAL=0.1 FALL=1 TD=20n
.meas tran v_delay_lh0 FIND v(dout0_0) AT=15n
.meas tran v_delay_hl0 FIND v(dout0_0) AT=25n
.meas tran v_bl_read_one0 FIND v({x}.bl) AT=15n
.meas tran v_br_read_one0 FIND v({x}.br) AT=15n
.meas tran v_bl_read_zero0 FIND v({x}.bl) AT=25n
.meas tran v_br_read_zero0 FIND v({x}.br) AT=25n
.meas tran read1_power0 AVG i(vvdd) FROM=10n TO=20n
.meas tran read0_power0 AVG i(vvdd) FROM=20n TO=30n
.meas tran write0_power0 AVG i(vvdd) FROM=30n TO=40n
.meas tran write1_power0 AVG i(vvdd) FROM=40n TO=50n
""" + "".join(
    f".meas tran v_{name}_a0_b0_{op}_{data}0 FIND v({{x}}.{SELECTED}.{node}) AT={at}n\n"
    for name, node in (("q", "q"), ("qbar", "q_bar"))
    for op, data, at in (("read", "one", 19), ("read", "zero", 29), ("write", "zero", 39), ("write", "one", 49)))
MODELS = sorted(NOMINAL_MODELS_SHA256)
STAGES = {
    "search": ("delay_stim.sp", "trimmed.sp", "delay_timing.lis"),
    "access": ("full_stim.sp", "sram_full.sp", "full_timing.lis"),
    "idle": ("idle.sp", "sram.sp", "idle.lis"),
}


def _digest(text):
    return sha256(text.encode()).hexdigest()


def routed_macro(top, cells):
    """The schematic, extracted deck and accepted simulator bindings of a one-bit-column macro."""
    instances = "".join(f"xcell{i} bl br wl vdd gnd cell_1rw\n" for i in range(cells))
    schematic = (SCHEMATIC_LIBRARY + f".subckt {top} {' '.join(PINS)}\n" + instances + SCHEMATIC_PERIPHERY
                 + ".ends\n.end\n")
    physical = {}
    for i in range(cells):
        physical.update({
            f"xcell{i}/mbl": f"mbl{i} bl_r wl_r qa{i} gnd nmos",
            f"xcell{i}/mbr": f"mbr{i} br_r wl_r qb{i} gnd nmos",
            f"xcell{i}/m0": f"mcell{i} qa{i} qb{i} vdd vdd pmos",
            f"xcell{i}/m1": f"mcellb{i} qb{i} qa{i} gnd gnd nmos",
        })
    physical.update(PERIPHERY)
    rc = []
    for index, (_, driver, receiver) in enumerate(wire for segments in WIRES.values() for wire in segments):
        rc.extend((f"rd{index} {driver} {receiver} 2", f"cg{index} {receiver} gnd 1f",
                   f"cc{index} {receiver} csb0 1f"))
    deck = f".subckt {top} {' '.join(PINS)}\n" + "\n".join([*physical.values(), *rc]) + "\n.ends\n"
    counts = {"mos": len(physical), "resistors": len(rc) // 3, "capacitors": 2 * len(rc) // 3}
    owners = {"ports": list(PINS), "fingers": {
        key: {"element": line.split()[0], "dgsb": line.split()[1:5]} for key, line in physical.items()}}
    roles = {"paths": {Q: ROLES}, "idle_receivers": {role: [ROLES[role][-1][1]] for role in IDLE_ROLES}}
    mapped = {"bl": "bl_d", "br": "br_d", "s_en0": "sense_d"}
    for i in range(cells):
        mapped.update({f"xcell{i}.q": f"qa{i}", f"xcell{i}.q_bar": f"qb{i}"})
    route = {"top": top.lower(), "nodes": {ROOT + native: ROOT + node for native, node in mapped.items()},
             "paths": {Q: {role: [[ROOT + driver, ROOT + receiver] for _, driver, receiver in segments]
                           for role, segments in WIRES.items()}},
             "idle_receivers": {role: [ROOT + WIRES[role][-1][2]] for role in IDLE_ROLES}}
    inventory, logical = _compiler_nodes(schematic, top.lower(), route["nodes"])
    source_nets = {node: logical[native] for native, node in route["nodes"].items()}
    for net, driver, receiver in (wire for segments in WIRES.values() for wire in segments):
        for node in (driver, receiver):
            source_nets[ROOT + node] = ROOT + net
    route["source_nets"] = source_nets
    bindings = SimulatorBindings(route, deck, inventory, cells, counts, logical=logical,
                                 schematic=schematic, owners=owners, roles=roles)
    return {"schematic": schematic, "deck": deck, "counts": counts, "owners": owners, "roles": roles,
            "route": route, "bindings": bindings, "probes": dict(PROBES),
            "receiver_nodes": bindings.active_paths(PROBES), "idle_receivers": bindings.idle,
            "pulse_receivers": bindings.pulse_receivers(Q)}


def install_witnesses(directory, macro, manifest, schematic_sha256):
    """Write the bindings and physical terminal witnesses and name them in the manifest extraction."""
    extract = manifest["extraction"]
    spice = extract["artifacts"]["spice"]["sha256"]
    inputs = {"gds": extract["inputs_sha256"]["gds"], "schematic": schematic_sha256, "spice": spice}

    def write(name, data):
        payload = json.dumps(data).encode()
        (directory / name).write_bytes(payload)
        return {"file": name, "sha256": sha256(payload).hexdigest()}

    extract["simulator_bindings"] = write("simulator_bindings.json", {**macro["route"], "schema": 1,
                                                                      "inputs_sha256": inputs})
    identity = write("terminal_identity.json", {**macro["owners"], "format": "routed-magic-rc/2", "scope": "complete",
                                                "top": macro["route"]["top"], "spice_sha256": spice,
                                                "schematic_sha256": schematic_sha256})
    extract["terminal_identity"] = identity
    extract["terminal_roles"] = write("terminal_roles.json", {**macro["roles"], "schema": 1, "inputs_sha256": inputs,
                                                              "terminal_identity_sha256": identity["sha256"]})


def _bench(title, temperature, netlist, instance, pins, top, extra=(), *, measurements=True):
    includes = [netlist, *(("delay_meas.sp",) if measurements else ()), *MODELS]
    cards = [f"* {title}", *(f'.include "{name}"' for name in includes), f".temp {temperature}",
             f"{instance} {' '.join(pins)} {top}"]
    cards += [f"v{pin} {pin} 0 1" for pin in pins if pin not in {"0", "dout0_0"}]
    cards += ["cload dout0_0 0 1f", ".tran 1p 50n", *extra, ".end"]
    return "\n".join(cards) + "\n"


def listing(temperature, readings):
    return (f"Doing analysis at TEMP = {temperature} and TNOM = 27\nUsing KLU as Direct Linear Solver\n"
            "No. of Data Rows : 80\n" + "".join(f"{key} = {value!r}\n" for key, value in readings.items()))


def search_readings(vdd):
    readings = {"delay_lh0": 0.8e-9, "delay_hl0": 0.8e-9, "delay_sen0": 0.4e-9, "slew_lh0": 0.1e-9,
                "slew_hl0": 0.1e-9, "v_delay_lh0": vdd, "v_delay_hl0": 0.0}
    for bit, data in ((1, "one"), (0, "zero")):
        readings.update({f"v_bl_read_{data}0": bit * vdd, f"v_br_read_{data}0": (1 - bit) * vdd})
        for op in ("read", "write"):
            readings[f"v_q_a0_b0_{op}_{data}0"] = bit * vdd
            readings[f"v_qbar_a0_b0_{op}_{data}0"] = (1 - bit) * vdd
    for op in ("read", "write"):
        for bit in (0, 1):
            readings[f"{op}{bit}_power0"] = -1e-3
    return readings


def routed_pulses(vdd):
    """Receiving-node pulses that reach each commanded state."""
    readings = {}
    for name, role, _, bit in pulse_measurements():
        high = (bit * vdd) if role == "write_data" else vdd
        readings.update({name: high, name + "_min": 0.0})
    return readings


def idle_controls(receivers, vdd):
    levels = {"wordline": 0.0, "sense": 0.0, "write": 0.0, "precharge": vdd}
    return levels, {name: levels[role] for role, nodes in receivers.items()
                    for name in idle_control_names(role, nodes)}


def executed_programs(artifact, macro, table, temperature, access_listing, idle_listing):
    """Write the executed programs of one corner and return their receipts and stimulus digests.

    ``artifact`` stores text as measurement evidence and returns its digest; ``access_listing`` and
    ``idle_listing`` are the digests of the measured listings already stored.
    """
    bindings, top = macro["bindings"], table["macro_top"]
    compiler_instance = f"x{top.lower()}"
    compiler = COMPILER_PROGRAM.format(x=compiler_instance)
    mapped = bindings.bind_measurements(compiler, compiler_instance)
    access_target = access_measurement_program(
        mapped, {role: bindings.access_node(node, compiler_instance) for role, node in table["receiver_nodes"].items()},
        {role: bindings.access_node(node, compiler_instance) for role, node in table["pulse_receivers"].items()})
    start, _ = table["settling_window_ns"]
    middle, end = table["idle_window_ns"]
    idle_program = [f".meas tran i_settle avg i(vvdd) from={start}n to={middle}n",
                    f".meas tran i_idle avg i(vvdd) from={middle}n to={end}n",
                    *idle_control_program(bindings.idle, start, end)]
    search = _bench("search", temperature, "trimmed.sp", compiler_instance, BENCH_PINS, top.lower())
    decks = {"search": search, "access": search.replace('.include "trimmed.sp"', '.include "sram_full.sp"'),
             "idle": _bench("idle", temperature, "sram.sp", "xsram", IDLE_PINS, top.lower(), idle_program,
                            measurements=False)}
    listings = {"search": artifact(listing(temperature, search_readings(table["vdd"]))),
                "access": access_listing, "idle": idle_listing}
    receipts = {}
    for stage, (stimulus, netlist, listed) in STAGES.items():
        root = stimulus.rsplit(".", 1)[0]
        namespace = [f"{root}.namespace.{kind}" for kind in ("sp", "cir", "lis")]
        instance = "xsram" if stage == "idle" else compiler_instance
        readback = "* elaborated circuit\n" + "".join(
            f"r{index} {node} 0 1\n" for index, node in enumerate(sorted(bindings.solver_nodes(instance))))
        startup = "set num_threads=1\n" + ("" if stage == "idle" else
                                           "set ngbehavior=hsa\nset ng_nomodcheck\noption klu\n")
        files = {stimulus: artifact(decks[stage]), netlist: table["netlist_sha256"], listed: listings[stage],
                 ".spiceinit": artifact(startup), **{name: NOMINAL_MODELS_SHA256[name] for name in MODELS},
                 namespace[0]: artifact(namespace_program(decks[stage], namespace[1])),
                 namespace[1]: artifact(readback), namespace[2]: artifact("ngspice elaboration\n")}
        if stage != "idle":
            files.update({"delay_meas.compiler.sp": artifact(compiler),
                          "delay_meas.sp": artifact(mapped if stage == "search" else access_target)})
        receipts[stage] = {"stimulus": stimulus, "compiler": None if stage == "idle" else "delay_meas.compiler.sp",
                           "files": files, "namespace": namespace,
                           "solver": [NGSPICE_LAUNCHER_SHA256, NGSPICE_SHA256], "libraries": NGSPICE_LIBRARIES_SHA256,
                           "startup": NGSPICE_STARTUP_SHA256, "listing": listed}
    return receipts, receipts["access"]["files"]["full_stim.sp"], receipts["idle"]["files"]["idle.sp"]


def reuse_validated_routed_records(monkeypatch):
    """Validate each distinct routed SRAM record once per test and reuse the result for identical inputs.

    Hardware is reloaded many times within one design evaluation (sensitivities, overrides), and each load
    re-validates the full routed macro against the same files. The key covers the record, its declaration and
    the bytes of every file in the routed bundle directory, so any change to the record, manifest or evidence
    runs the production validator again. Failures are never reused.
    """
    from noblewoods import thermal_characterization

    validate = thermal_characterization.hot_sram_record
    accepted = {}

    def bundle_digest(declaration):
        if "macro_manifest" not in declaration:
            return None
        root = Path(declaration["macro_manifest"]).resolve().parent
        digest = sha256(str(root).encode())
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            digest.update(str(path.relative_to(root)).encode() + b"\0" + sha256(path.read_bytes()).digest())
        return digest.hexdigest()

    def record(table, digest, declaration, where):
        bundle = bundle_digest(declaration)
        if bundle is None:
            return validate(table, digest, declaration, where)
        key = (json.dumps(table, sort_keys=True), digest, json.dumps(declaration, sort_keys=True, default=str),
               where, bundle)
        if key not in accepted:
            accepted[key] = validate(table, digest, declaration, where)
        return copy.deepcopy(accepted[key])

    monkeypatch.setattr(thermal_characterization, "hot_sram_record", record)
    return accepted
