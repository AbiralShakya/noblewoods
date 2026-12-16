from copy import deepcopy
from hashlib import sha256
import json
from subprocess import CompletedProcess

import pytest

from noblewoods.backends import sram_bindings, sram_extraction
from noblewoods.backends.sram_bindings import (
    SimulatorBindings, _compiler_nodes, check_access_bench, simulator_bindings, validate_routed_pulses,
)


def test_pinned_ngspice_resolves_binary_without_relocating_startup(tmp_path, monkeypatch):
    runtime = tmp_path / "package/share/ngspice-noble"
    launcher = runtime.parents[1] / "bin/ngspice"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(b"launcher")
    launcher.chmod(0o755)
    alias = tmp_path / "ngspice"
    alias.symlink_to(launcher)

    install = tmp_path / "install"
    binary = install / "bin/ngspice"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"binary")
    libraries = install / "lib/x86_64-linux-gnu"
    (libraries / "ngspice").mkdir(parents=True)
    loader = libraries / "ld-linux-x86-64.so.2"
    loader.write_bytes(b"loader")
    original = install / "share/ngspice/scripts/spinit"
    original.parent.mkdir(parents=True)
    original.write_text("codemodel /usr/lib/x86_64-linux-gnu/ngspice/sample.cm\n")
    module = libraries / "ngspice/sample.cm"
    module.write_bytes(b"module")
    startup = runtime / "scripts/spinit"
    startup.parent.mkdir(parents=True)
    (runtime / "usr").symlink_to(install, target_is_directory=True)
    selected_libraries = runtime / "usr/lib/x86_64-linux-gnu"
    rewritten = f"codemodel {selected_libraries}/ngspice/sample.cm\n"
    startup.write_text(rewritten)

    digest = sram_extraction.fingerprint
    monkeypatch.setattr(sram_extraction, "NGSPICE_LAUNCHER_SHA256", digest(launcher))
    monkeypatch.setattr(sram_extraction, "NGSPICE_SHA256", digest(binary))
    monkeypatch.setattr(sram_bindings, "NGSPICE_LOADER_SHA256", digest(loader))
    monkeypatch.setattr(sram_bindings, "NGSPICE_STARTUP_SHA256",
                        {"spinit": digest(original), module.name: digest(module)})
    checksum = sha256(f"{loader.name} {digest(loader)}\n".encode()).hexdigest()
    monkeypatch.setattr(sram_bindings, "NGSPICE_LIBRARIES_SHA256", checksum)

    calls = []

    def list_libraries(command, **options):
        calls.append(command)
        return CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(sram_bindings.subprocess, "run", list_libraries)
    assert sram_bindings.pinned_runtime(alias) == (launcher, binary)
    assert sram_bindings.solver_libraries((alias, binary)) == checksum
    assert calls == [[selected_libraries / loader.name, "--inhibit-cache", "--library-path",
                      selected_libraries, "--list", runtime / "usr/bin/ngspice"]]

    detached = tmp_path / "detached-ngspice"
    detached.write_bytes(binary.read_bytes())
    with pytest.raises(ValueError, match="supplied pinned binary"):
        sram_bindings.solver_libraries((alias, detached))
    startup.write_text(rewritten.replace(str(selected_libraries), str(libraries)))
    with pytest.raises(ValueError, match="startup script"):
        sram_bindings.solver_libraries((alias, binary))
    startup.write_text(rewritten)
    loader.write_bytes(b"substituted loader")
    with pytest.raises(ValueError, match="ELF loader"):
        sram_bindings.solver_libraries((alias, binary))
    binary.write_bytes(b"substituted binary")
    with pytest.raises(ValueError, match="pinned ngspice 42 runtime"):
        sram_bindings.pinned_runtime(alias)
    assert len(calls) == 1


def test_physical_simulator_bindings_reject_unproven_nodes_and_bench_changes(tmp_path):
    top = "macro"
    pins = "din0[0] addr0[0] csb0 web0 clk0 dout0[0] vdd gnd"
    wires = {
        "bl": [("bl", "bl_r", "bl_d")],
        "br": [("br", "br_r", "br_d")],
        "wordline": [("wl", "wl_d", "wl_r")],
        "sense": [("s_en0", "sense_d", "sense_r")],
        "write": [("w_en0", "write_d", "write_r")],
        "write_data": [("din0[0]", "din0[0]", "din_dff"), ("data_q", "data_dff", "write_data_r")],
        "read_data": [("dout0[0]", "output", "dout0[0]")],
        "precharge": [("p_en_bar0", "precharge_d", "precharge_r")],
    }
    schematic = f"""* Compiler reference
.subckt cell_1rw bl br wl vdd gnd
mbl bl wl q gnd nmos
mbr br wl q_bar gnd nmos
m0 q q_bar vdd vdd pmos
m1 q_bar q gnd gnd nmos
.ends
.subckt dummy_cell_1rw bl br wl vdd gnd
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
.subckt {top} {pins}
xdata bl br wl vdd gnd cell_1rw
xdummy bl br wl vdd gnd dummy_cell_1rw
xreg din0[0] data_q clk0 vdd gnd dff
xamp bl br dout0[0] s_en0 vdd gnd amp
xwrite data_q bl br w_en0 vdd gnd driver
xprecharge bl br p_en_bar0 vdd precharge
mselect csb0 clk0 vdd vdd pmos
md2 wl clk0 vdd vdd pmos
md3 s_en0 clk0 vdd vdd pmos
md4 w_en0 clk0 vdd vdd pmos
md7 p_en_bar0 clk0 vdd vdd pmos
.ends
.end
"""
    physical_mos = {
        "xdata/mbl": "mbl bl_r wl_r qa gnd nmos",
        "xdata/mbr": "mbr br_r wl_r qb gnd nmos",
        "xdata/m0": "mcell qa qb vdd vdd pmos",
        "xdata/m1": "mcellb qb qa gnd gnd nmos",
        "xdummy/m0": "mdummy da db vdd vdd pmos",
        "xdummy/m1": "mdummyb db da gnd gnd nmos",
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
    physical_roles = {
        "bl": [[["xdata/mbl", "d"], ["xamp/mr0", "g"]]],
        "br": [[["xdata/mbr", "d"], ["xamp/mr1", "g"]]],
        "wordline": [[["md2", "d"], ["xdata/mbl", "g"]]],
        "sense": [[["md3", "d"], ["xamp/mr3", "g"]]],
        "write": [[["md4", "d"], ["xwrite/mr4", "g"]]],
        "write_data": [[["din0[0]", "port"], ["xreg/mi", "g"]],
                       [["xreg/mq", "d"], ["xwrite/mr5", "g"]]],
        "read_data": [[["xamp/md6", "d"], ["dout0[0]", "port"]]],
        "precharge": [[["md7", "d"], ["xprecharge/mr7", "g"]]],
    }
    rc = []
    for index, (_, driver, receiver) in enumerate(wire for segments in wires.values() for wire in segments):
        rc.extend((f"rd{index} {driver} {receiver} 2", f"cg{index} {receiver} gnd 1f",
                   f"cc{index} {receiver} csb0 1f"))
    deck = f".subckt {top} {pins}\n" + "\n".join([*physical_mos.values(), *rc]) + "\n.ends\n"
    counts = {"mos": len(physical_mos), "resistors": 9, "capacitors": 18}
    owners = {"ports": pins.split(), "fingers": {
        key: {"element": line.split()[0], "dgsb": line.split()[1:5]} for key, line in physical_mos.items()
    }}
    idle_roles = ("wordline", "sense", "write", "precharge")
    terminal_roles = {"paths": {"xsram.xdata.q": physical_roles},
                      "idle_receivers": {role: [physical_roles[role][-1][1]] for role in idle_roles}}
    mapped = {"xdata.q": "qa", "xdata.q_bar": "qb", "xdummy.q": "da", "xdummy.q_bar": "db",
              "bl": "bl_d", "br": "br_d", "s_en0": "sense_d", "xreg.state": "register_r",
              "din0[0]": "din0[0]"}
    route = {"top": top, "nodes": {f"xsram.{native}": f"xsram.{physical}" for native, physical in mapped.items()},
             "paths": {"xsram.xdata.q": {role: [[f"xsram.{driver}", f"xsram.{receiver}"]
                                               for _, driver, receiver in segments]
                                        for role, segments in wires.items()}},
             "idle_receivers": {role: [f"xsram.{wires[role][-1][2]}"] for role in idle_roles}}
    inventory, logical = _compiler_nodes(schematic, top, route["nodes"])
    source_nets = {physical: logical[native] for native, physical in route["nodes"].items()}
    for net, driver, receiver in (wire for segments in wires.values() for wire in segments):
        for physical in (driver, receiver):
            source_nets[f"xsram.{physical}"] = f"xsram.{net}"
    route["source_nets"] = source_nets
    witness = {"schematic": schematic, "owners": owners, "roles": terminal_roles}
    bindings = SimulatorBindings(route, deck, inventory, 1, counts, logical=logical, **witness)
    probes = {"bl": "xsram.bl", "br": "xsram.br", "q": "xsram.xdata.q",
              "qbar": "xsram.xdata.q_bar", "sense": "xsram.s_en0", "dout": "dout0[0]"}
    assert bindings.active_paths(probes) == {"bl": "xsram.bl_d", "br": "xsram.br_d", "sense": "xsram.sense_r"}
    source = (".meas tran state find v(xmacro.xreg.state) at=1n\n"
              ".meas tran bit find v(dout0_0) at=2n\n"
              ".meas tran input find v(xmacro.din0[0]) at=3n\n")
    assert bindings.bind_measurements(source, "xmacro") == (
        source.replace("xreg.state", "register_r").replace("xmacro.din0[0]", "din0_0"))
    with pytest.raises(ValueError, match="unresolved OpenRAM observation"):
        bindings.bind_measurements(source.replace("xreg.state", "xreg.missing"), "xmacro")
    with pytest.raises(ValueError, match="non-measurement statement"):
        bindings.bind_measurements(source + "Vbypass xmacro.bl_r 0 1\n", "xmacro")
    changed = deepcopy(route)
    del changed["nodes"]["xsram.xdummy.q_bar"]
    remaining = {name: logical[name] for name in changed["nodes"]}
    with pytest.raises(ValueError, match="dummy storage"):
        SimulatorBindings(changed, deck, inventory, 1, counts, logical=remaining, **witness)
    changed = deepcopy(route)
    changed["nodes"]["xsram.bl"] = "xsram.register_r"
    changed["nodes"]["xsram.xreg.state"] = "xsram.bl_d"
    with pytest.raises(ValueError, match="does not match its schematic net"):
        SimulatorBindings(changed, deck, inventory, 1, counts, logical=logical, **witness)
    with pytest.raises(ValueError, match="emitted D/G/S/B"):
        SimulatorBindings(route, deck.replace("mbl bl_r wl_r", "mbl br_r wl_r"),
                          inventory, 1, counts, logical=logical, **witness)
    with pytest.raises(ValueError, match="write_data driver, receiver or distributed"):
        SimulatorBindings(route, deck.replace("cc6 write_data_r csb0", "cc6 write_data_r gnd"),
                          inventory, 1, counts, logical=logical, **witness)

    forged = deepcopy(route)
    forged["paths"]["xsram.xdata.q"]["sense"][-1][1] = "xsram.write_r"
    forged["idle_receivers"]["sense"] = ["xsram.write_r"]
    with pytest.raises(ValueError, match="designated physical receiving inventory"):
        SimulatorBindings(forged, deck, inventory, 1, counts, logical=logical, **witness)
    forged_roles = deepcopy(terminal_roles)
    forged_roles["idle_receivers"]["sense"] = [["xwrite/mr4", "g"]]
    with pytest.raises(ValueError, match="omit or substitute gates"):
        SimulatorBindings(forged, deck, inventory, 1, counts, logical=logical, schematic=schematic,
                          owners=owners, roles=forged_roles)
    register_bypass = deepcopy(terminal_roles)
    del register_bypass["paths"]["xsram.xdata.q"]["write_data"][0]
    with pytest.raises(ValueError, match="different compiler bus bits"):
        SimulatorBindings(route, deck, inventory, 1, counts, logical=logical, schematic=schematic,
                          owners=owners, roles=register_bypass)
    dead_gate = deepcopy(owners)
    dead_gate["fingers"]["xamp/mr3"]["dgsb"][0] = "gnd"
    dead_source = schematic.replace("mr3 recv3", "mr3 gnd")
    with pytest.raises(ValueError, match="degenerate receiving gate"):
        SimulatorBindings(route, deck.replace("mr3 recv3", "mr3 gnd"), inventory, 1, counts,
                          logical=logical, schematic=dead_source, owners=dead_gate, roles=terminal_roles)
    with pytest.raises(ValueError, match="commanded state"):
        validate_routed_pulses({"v_routed_wordline_read0": 1.0, "v_routed_wordline_read0_min": 1.0}, 1.0)

    spice = tmp_path / "layout.sp"
    spice.write_text(deck)
    checksum = sha256(spice.read_bytes()).hexdigest()
    stimulus = """* Access
.include layout.sp
.include delay_meas.sp
xmacro din0_0 a0_0 csb0 web0 clk0 dout0_0 vdd gnd macro
Vdin0_0 din0_0 0 1
Va0_0 a0_0 0 1
Vcsb0 csb0 0 1
Vweb0 web0 0 1
Vclk0 clk0 0 1
Vvdd vdd 0 1
Cload dout0_0 0 1f
.tran 1p 1n
.end
"""
    meas = tmp_path / "delay_meas.sp"
    check_access_bench(stimulus, tmp_path, top, pins.split(), spice, meas, checksum, {})
    with pytest.raises(ValueError, match="unexpected element"):
        check_access_bench(stimulus.replace(".end", "Vbypass xmacro.bl_r 0 1\n.end"),
                           tmp_path, top, pins.split(), spice, meas, checksum, {})
    with pytest.raises(ValueError, match="ordered physical macro pins"):
        check_access_bench(stimulus.replace("din0_0 a0_0", "a0_0 din0_0"),
                           tmp_path, top, pins.split(), spice, meas, checksum, {})
    hidden = stimulus.replace("* Access\n", ".include delay_meas.sp\n").replace(
        ".include delay_meas.sp\nxmacro", "xmacro")
    with pytest.raises(ValueError, match="full routed deck"):
        check_access_bench(hidden, tmp_path, top, pins.split(), spice, meas, checksum, {})
    check_access_bench(stimulus.replace(".include layout.sp", '.INCLUDE\n+ "layout.sp"'),
                       tmp_path, top, pins.split(), spice, meas, checksum, {})
    spice.write_text(deck.replace("rd0 bl_r bl_d 2", "rd0 bl_r bl_d 3"))
    with pytest.raises(ValueError, match="full routed deck"):
        check_access_bench(stimulus, tmp_path, top, pins.split(), spice, meas, checksum, {})

    route.update(schema=1, inputs_sha256={"gds": "a" * 64, "schematic": "b" * 64, "spice": checksum})
    receipt = tmp_path / "bindings.json"
    receipt.write_text(json.dumps(route))
    initial = sha256(receipt.read_bytes()).hexdigest()
    manifest = {"top": top, "extraction": {"simulator_bindings": {"file": receipt.name, "sha256": initial}}}
    identity = {"inputs_sha256": {"gds": "a" * 64, "schematic": "b" * 64},
                "artifacts_sha256": {"spice": checksum}, "simulator_bindings_sha256": initial}
    assert simulator_bindings(tmp_path, manifest, identity, required=True)[1] == route
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="differs from the accepted manifest"):
        simulator_bindings(tmp_path, manifest, identity, required=True)
