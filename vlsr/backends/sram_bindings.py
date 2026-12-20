"""Bind OpenRAM measurements to the accepted routed SPICE namespace."""

from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
from shutil import which
import subprocess

from .sram_extraction import (
    NGSPICE_LIBRARIES_SHA256, NGSPICE_LOADER_SHA256, NGSPICE_STARTUP_SHA256, _artifact, _circuits, _positive_component,
    fingerprint, statements, transient_readings, validate_solver_identity,
)

ROOT = "xsram."
NODE = re.compile(r"[a-z0-9_./:#\[\]!%+~-]+")
VOLTAGE = re.compile(r"(?<![\w.])v\(\s*([^()\s,]+)\s*\)", re.I)
PATH_ROLES = {"wordline", "bl", "br", "sense", "write", "write_data", "read_data", "precharge"}
IDLE_ROLES = {"wordline", "sense", "write", "precharge"}
PULSE_ROLES = {"wordline": ("read", "write"), "write": ("write",), "write_data": ("write",)}


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate routed node binding key {key}")
        result[key] = value
    return result


def idle_control_names(role, nodes):
    return [f"{role}_{index}" for index in range(len(nodes))]


def idle_control_levels(raw, receivers):
    levels = {}
    for role, nodes in receivers.items():
        samples = [raw.get(name, math.nan) for name in idle_control_names(role, nodes)]
        if not samples or not all(map(math.isfinite, samples)):
            raise ValueError(f"missing physical idle {role} receiver measurement")
        levels[role] = (min if role == "precharge" else max)(samples)
    return levels


def pulse_measurements():
    for role, operations in PULSE_ROLES.items():
        for operation in operations:
            for bit in (0, 1):
                yield f"v_routed_{role}_{operation}{bit}", role, operation, bit


def validate_routed_pulses(raw, vdd):
    for name, role, _, bit in pulse_measurements():
        high, low = raw.get(name, math.nan), raw.get(name + "_min", math.nan)
        if not all(map(math.isfinite, (high, low))) or (
            high < vdd / 2 if role != "write_data" or bit else high >= vdd / 2
        ) or (role != "write_data" and low >= vdd / 2):
            raise ValueError(f"physical receiving-node measurement {name} did not reach its commanded state")


def simulator_bindings(directory, manifest, identity, *, required=False):
    item = manifest["extraction"].get("simulator_bindings")
    if item is None:
        if required:
            raise ValueError("routed characterization requires an accepted simulator binding artifact")
        return None
    artifact = _artifact(directory, item)
    raw = artifact.read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if (sha256(raw).hexdigest() != identity["simulator_bindings_sha256"] or data["schema"] != 1
            or data["top"] != manifest["top"].lower() or data["inputs_sha256"] != {
                **identity["inputs_sha256"], "spice": identity["artifacts_sha256"]["spice"],
            }):
        raise ValueError("simulator binding artifact identifies different physical inputs")
    return artifact, data


def load_simulator_bindings(directory, manifest, identity, spice, counts, *, required=False):
    accepted = simulator_bindings(directory, manifest, identity, required=required)
    if accepted is None:
        return None
    _, data = accepted
    schematic = _artifact(directory, manifest["artifacts"]["spice"])
    raw = spice.read_bytes()
    if sha256(raw).hexdigest() != data["inputs_sha256"]["spice"]:
        raise ValueError("simulator bindings differ from the selected extracted SPICE bytes")
    schematic_text = schematic.read_text()
    inventory, logical = _compiler_nodes(schematic_text, data["top"], data["nodes"])
    witnesses = {}
    for key in ("terminal_identity", "terminal_roles"):
        item = manifest["extraction"][key]
        if item["sha256"] != identity[f"{key}_sha256"]:
            raise ValueError(f"unexpected {key} digest")
        witnesses[key] = json.loads(_artifact(directory, item).read_bytes(), object_pairs_hook=_unique_object)
    owners = witnesses["terminal_identity"]
    roles = witnesses["terminal_roles"]
    if (owners["format"] != "routed-magic-rc/2" or owners["scope"] != "complete"
            or owners["top"] != data["top"] or owners["spice_sha256"] != data["inputs_sha256"]["spice"]
            or owners["schematic_sha256"] != data["inputs_sha256"]["schematic"]
            or roles["schema"] != 1 or roles["inputs_sha256"] != data["inputs_sha256"]
            or roles["terminal_identity_sha256"] != identity["terminal_identity_sha256"]):
        raise ValueError("physical terminal evidence identifies different extraction inputs")
    count = manifest["settings"]["word_size"] * manifest["settings"]["num_words"]
    return SimulatorBindings(data, raw.decode(), inventory, count, counts, logical=logical,
                             schematic=schematic_text, owners=owners, roles=roles)


def bench_pin(formal):
    pin = re.sub(r"\[(\d+)\]", r"_\1", formal)
    return re.sub(r"^addr(?=\d+_)", "a", pin)


def bench_cards(text):
    """Read executable logical cards, preserving the spelling of include filenames."""
    cards = []
    for physical in text.splitlines()[1:]:
        line = physical.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            if not cards:
                raise ValueError("orphan SPICE bench continuation")
            cards[-1] += " " + line[1:].strip()
        else:
            cards.append(line)
    if not cards or cards[-1].lower() != ".end" or any(row.lower() == ".end" for row in cards[:-1]):
        raise ValueError("expected one final .end card in the SPICE bench")
    return cards


def bench_includes(text):
    for card in bench_cards(text):
        if card.split()[0].lower() == ".include":
            match = re.fullmatch(r"""\.include\s+(?:"([^"]+)"|'([^']+)'|([^\s"'$]+))(?:\s+\$.*)?""", card, re.I)
            if match is None:
                raise ValueError("invalid SPICE include filename")
            yield next(name for name in match.groups() if name is not None)


def portable_bench(stimulus):
    """Stage the exact includes and execute the bench using local names."""
    text = stimulus.read_text()
    cards = bench_cards(text)
    targets = iter(bench_includes(text))
    local = set()
    for index, card in enumerate(cards):
        if card.split()[0].lower() != ".include":
            continue
        source = (stimulus.parent / next(targets)).resolve()
        target = stimulus.parent / source.name
        if target.name in local:
            raise ValueError(f"duplicate local SPICE include {target.name}")
        local.add(target.name)
        if target != source:
            target.write_bytes(source.read_bytes())
        cards[index] = f'.include "{target.name}"'
    stimulus.write_text("\n".join([text.splitlines()[0], *cards]) + "\n")


def check_access_bench(text, directory, top, pins, netlist, measurements, expected_sha256, model_hashes):
    """Allow the compiler's pin-only sources and load capacitors around the exact macro."""
    check_access_cards(text, top, pins)
    models = {}
    includes = []
    for filename in bench_includes(text):
        target = (directory / filename).resolve()
        if target not in (netlist.resolve(), measurements.resolve()):
            if target.name not in model_hashes or target.name in models:
                raise ValueError(f"unexpected model or circuit include: {target.name}")
            models[target.name] = fingerprint(target)
        includes.append(target)
    if (models != model_hashes or includes.count(netlist.resolve()) != 1
            or includes.count(measurements.resolve()) != 1 or fingerprint(netlist) != expected_sha256):
        raise ValueError("access stimulus differs from the full routed deck, pinned models or macro pin loads")


def check_access_cards(text, top, pins):
    external = [bench_pin(pin) for pin in pins]
    driven = set(external) - {"gnd"} - {name for name in external if name.startswith("dout")}
    loads = {name for name in external if name.startswith("dout")}
    found_sources, found_loads = set(), set()
    instance_count = 0
    cards = bench_cards(text)
    if sum(row.split()[0].lower() == ".tran" for row in cards) != 1:
        raise ValueError("routed access stimulus requires one executable transient")
    for row in statements("\n".join(cards)):
        name, *args = row
        if name == ".include":
            continue
        if name == "x" + top:
            nodes, master = args[:-1], args[-1]
            if master != top or ["gnd" if node == "0" else node for node in nodes] != external:
                raise ValueError("access stimulus does not use the ordered physical macro pins")
            instance_count += 1
        elif name.startswith("v") and len(args) >= 3 and args[1] == "0" and args[0] in driven - found_sources:
            found_sources.add(args[0])
        elif name.startswith("c") and len(args) == 3 and args[1] == "0" and args[0] in loads - found_loads:
            _positive_component(args[2])
            found_loads.add(args[0])
        elif name not in {".temp", ".tran", ".options", ".end", ".plot", ".probe"}:
            raise ValueError(f"unexpected element or directive in routed access stimulus: {name}")
    if instance_count != 1 or found_sources != driven or found_loads != loads:
        raise ValueError("access stimulus differs from the ordered physical macro pins and loads")


def namespace_program(text, expanded):
    lines = text.splitlines(keepends=True)
    bench_cards(text)
    end, = (index for index, row in enumerate(lines[1:], 1) if row.strip().lower() == ".end")
    lines[end] = f".control\nlisting runnable > {expanded}\nquit\n.endc\n.end\n"
    return "".join(lines)


def verify_solver_namespace(stimulus, expected, timeout, *, executable="ngspice"):
    """Read the elaborated circuit from ngspice without running an analysis."""
    stub = stimulus.with_suffix(".namespace.sp")
    expanded = stimulus.with_suffix(".namespace.cir")
    log = stimulus.with_suffix(".namespace.lis")
    expanded.unlink(missing_ok=True)
    stub.write_text(namespace_program(stimulus.read_text(), expanded.name))
    with log.open("w") as stream:
        process = subprocess.run([executable, "-b", stub.name], cwd=stub.parent, stdout=stream,
                                 stderr=subprocess.STDOUT, timeout=timeout, check=False)
    if process.returncode or not expanded.is_file():
        raise ValueError(f"ngspice did not elaborate the routed bench, see {log}")
    check_namespace_readback(expanded.read_text(), expected)
    return stub, expanded, log


def check_namespace_readback(text, expected):
    unresolved = set(expected)
    for line in text.splitlines()[1:]:
        name, *fields = line.lower().split() or [""]
        ports = {"m": 4, "r": 2, "c": 2}.get(name[:1], 0)
        unresolved.difference_update(fields[:ports])
    if unresolved:
        raise ValueError(f"ngspice namespace lacks physical observation {min(unresolved)}")


def pinned_runtime(executable):
    launcher = which(executable)
    if launcher is None:
        raise ValueError("missing pinned ngspice launcher")
    launcher = Path(launcher).resolve()
    binary = (launcher.parents[1] / "share/ngspice-noble/usr/bin/ngspice").resolve(strict=True)
    validate_solver_identity([fingerprint(path) for path in (launcher, binary)])
    return launcher, binary


def solver_libraries(runtime):
    launcher, executable = runtime
    launcher = launcher.resolve(strict=True)
    # Match the launcher's prefix and preserve its path spelling for spinit and the loader.
    runtime_root = launcher.parents[1] / "share/ngspice-noble"
    binary = runtime_root / "usr/bin/ngspice"
    if executable.resolve(strict=True) != binary.resolve(strict=True):
        raise ValueError("ngspice launcher must resolve to the supplied pinned binary")
    validate_solver_identity([fingerprint(path) for path in (launcher, binary)])
    libraries = runtime_root / "usr/lib/x86_64-linux-gnu"
    packaged_startup = (runtime_root / "usr/share/ngspice/scripts/spinit").read_bytes()
    module_root = libraries / "ngspice"
    rewritten = packaged_startup.replace(b"/usr/lib/x86_64-linux-gnu/ngspice/", os.fsencode(module_root) + b"/")
    modules = {item.name: fingerprint(item) for item in module_root.glob("*.cm")}
    if ({"spinit": sha256(packaged_startup).hexdigest(), **modules} != NGSPICE_STARTUP_SHA256
            or (runtime_root / "scripts/spinit").read_bytes() != rewritten):
        raise ValueError("ngspice startup script or code modules differ from the pinned runtime")
    loader = libraries / "ld-linux-x86-64.so.2"
    if fingerprint(loader) != NGSPICE_LOADER_SHA256:
        raise ValueError("ngspice ELF loader differs from the pinned runtime")
    env = {key: value for key, value in os.environ.items() if not key.startswith("LD_")}
    result = subprocess.run([loader, "--inhibit-cache", "--library-path", libraries, "--list", binary],
                            env=env, check=True, capture_output=True, text=True, timeout=15)
    paths = {loader, *map(Path, re.findall(r"^\s*\S+\s+=>\s+(/\S+)", result.stdout, re.M))}
    hashes = sorted({f"{item.name} {fingerprint(item)}\n" for item in paths})
    checksum = sha256("".join(hashes).encode()).hexdigest()
    if checksum != NGSPICE_LIBRARIES_SHA256:
        raise ValueError("ngspice loaded a different ELF loader or shared-library set")
    return checksum


def execution_inputs(stimulus, executable, expected, timeout, *, compiler=None):
    """Seal the actual files in the simulator's working directory before execution."""
    paths = pinned_runtime(executable)
    libraries = solver_libraries(paths)
    directory = stimulus.parent
    includes = tuple(directory / filename for filename in bench_includes(stimulus.read_text()))
    files = (stimulus, directory / ".spiceinit", *includes, *((compiler,) if compiler is not None else ()))
    if any(path.parent != directory for path in files):
        raise ValueError("routed simulator includes must be staged in the execution directory")
    inputs = {path.name: fingerprint(path) for path in files}
    namespace = verify_solver_namespace(stimulus, expected, timeout, executable=paths[0])
    return {
        "stimulus": stimulus.name, "compiler": compiler.name if compiler is not None else None,
        "files": {**inputs, **{path.name: fingerprint(path) for path in namespace}},
        "namespace": [path.name for path in namespace],
        "solver": [fingerprint(path) for path in paths],
        "libraries": libraries, "startup": NGSPICE_STARTUP_SHA256,
    }


def finish_execution(stimulus, executable, listing, receipt):
    runtime = pinned_runtime(executable)
    if (receipt["solver"] != [fingerprint(path) for path in runtime]
            or receipt["libraries"] != solver_libraries(runtime)
            or not all(fingerprint(stimulus.parent / name) == checksum
                       for name, checksum in receipt["files"].items())):
        raise ValueError("routed simulation inputs changed during execution")
    return {**receipt, "listing": listing.name,
            "files": {**receipt["files"], listing.name: fingerprint(listing)}}


def idle_control_program(receivers, start, end):
    return [f".meas tran {name} {'min' if role == 'precharge' else 'max'} v({node}) from={start}n to={end}n"
            for role, nodes in receivers.items()
            for name, node in zip(idle_control_names(role, nodes), nodes, strict=True)]


def check_execution_program(receipt, load, bindings, table, stage, temperature):
    """Replay the actual executed SPICE inputs using the accepted physical and solver identities."""
    limits = {
        "search": ("delay_stim.sp", "trimmed.sp", "delay_timing.lis"),
        "access": ("full_stim.sp", "sram_full.sp", "full_timing.lis"),
        "idle": ("idle.sp", "sram.sp", "idle.lis"),
    }
    stimulus, netlist, listing = limits[stage]
    compiler = "delay_meas.compiler.sp" if stage != "idle" else None
    root = Path(stimulus).stem
    namespace = [f"{root}.namespace.{kind}" for kind in ("sp", "cir", "lis")]
    target = "delay_meas.sp"
    files = receipt["files"]
    expected = {stimulus, netlist, listing, ".spiceinit", *table["models_sha256"], *namespace}
    if compiler:
        expected.update((compiler, target))
    if (set(files) != expected or receipt["stimulus"] != stimulus or receipt["listing"] != listing
            or receipt["compiler"] != compiler or receipt["namespace"] != namespace
            or receipt["solver"] != table["simulator_files_sha256"]
            or receipt["libraries"] != NGSPICE_LIBRARIES_SHA256 or receipt["startup"] != NGSPICE_STARTUP_SHA256
            or files[netlist] != table["netlist_sha256"]
            or any(files[name] != value for name, value in table["models_sha256"].items())):
        raise ValueError(f"{stage} receipt identifies different simulator inputs")
    deck = load(stimulus)
    cards = list(statements("\n".join(bench_cards(deck))))
    temps = [row[1:] for row in cards if row[0] == ".temp"]
    includes = tuple(bench_includes(deck))
    expected_includes = {netlist, *table["models_sha256"]}
    if compiler:
        expected_includes.add(target)
    if len(temps) != 1 or len(temps[0]) != 1 or float(temps[0][0]) != temperature:
        raise ValueError(f"{stage} program has a different temperature")
    if len(includes) != len(expected_includes) or set(includes) != expected_includes:
        raise ValueError(f"{stage} program does not execute its sealed includes exactly once")
    top = table["macro_top"].lower()
    instance = "x" + top if compiler else "xsram"
    if compiler:
        check_access_cards(deck, top, bindings.pins)
    else:
        expected_pins = ["0" if pin == "gnd" else re.sub(r"\[(\d+)\]", r"_\1", pin) for pin in bindings.pins]
        if [row for row in cards if row[0].startswith("x")] != [[instance, *expected_pins, top]]:
            raise ValueError("idle program does not use the accepted ordered macro ports")
    if load(namespace[0]) != namespace_program(deck, namespace[1]):
        raise ValueError(f"{stage} elaboration did not use the executed stimulus")
    check_namespace_readback(load(namespace[1]), bindings.solver_nodes(instance))
    load(namespace[2])
    startup = load(".spiceinit")
    if stage == "idle":
        pattern = r"set num_threads=[1-9]\d*\n"
    else:
        pattern = r"set num_threads=[1-9]\d*\nset ngbehavior=hsa\nset ng_nomodcheck\noption klu\n"
    if not re.fullmatch(pattern, startup):
        raise ValueError(f"{stage} did not execute the expected ngspice startup program")
    if compiler:
        mapped = bindings.bind_measurements(load(compiler), instance)
        if stage == "access":
            receivers = {role: bindings.access_node(node, instance) for role, node in table["receiver_nodes"].items()}
            pulses = {role: bindings.access_node(node, instance) for role, node in table["pulse_receivers"].items()}
            mapped = access_measurement_program(mapped, receivers, pulses)
        if load(target) != mapped:
            raise ValueError(f"{stage} executed a different compiler measurement program")
        if stage == "search":
            required = {"delay_lh0", "delay_hl0", "delay_sen0", "slew_lh0", "slew_hl0", "v_delay_lh0",
                        "v_delay_hl0", *(f"{op}{bit}_power0" for op in ("read", "write") for bit in (0, 1))}
            names = [row[2] for row in statements(mapped) if row[:2] == [".meas", "tran"]]
            storage = {name for name in names if re.fullmatch(r"v_q(?:bar)?_a[01]+_b\d+_(?:read|write)_(?:zero|one)0", name)}
            observed = transient_readings(load(listing), temperature)
            if (len(storage) != 8 or len(names) != len(set(names)) or not required <= set(names)
                    or any(not math.isfinite(observed.get(name, math.nan)) for name in required | storage)):
                raise ValueError("final search listing lacks measurements from its sealed timing and storage program")
    else:
        start, middle = table["settling_window_ns"]
        end = table["idle_window_ns"][-1]
        program = [f".meas tran i_settle avg i(vvdd) from={start}n to={middle}n",
                   f".meas tran i_idle avg i(vvdd) from={middle}n to={end}n",
                   *idle_control_program(bindings.idle, start, end)]
        if [row for row in cards if row[0] == ".meas"] != list(statements("\n".join(program))):
            raise ValueError("idle program differs from the designated receiver and rail measurements")


def _walk(circuits, top):
    """Follow the simulator's positional pin substitution at each hierarchy level."""
    def visit(master, path, ports, ancestors):
        if master in ancestors or master not in circuits:
            raise ValueError(f"unresolved or recursive simulator subcircuit {master}")
        pins, elements = circuits[master]
        if len(pins) != len(ports) or len(set(pins)) != len(pins):
            raise ValueError(f"unresolved simulator port correspondence at {path}")
        formal = dict(zip(pins, ports, strict=True))

        def node(name):
            return "0" if name == "0" else formal.get(name, path + name)

        yield master, path, node, elements
        for name, *fields in elements:
            if name.startswith("x"):
                if not fields:
                    raise ValueError(f"missing simulator master at {path}{name}")
                yield from visit(fields[-1], path + name + ".", list(map(node, fields[:-1])),
                                 ancestors | {master})

    if top not in circuits:
        raise ValueError(f"missing simulator top {top}")
    yield from visit(top, ROOT, ["0" if pin == "gnd" else ROOT + pin for pin in circuits[top][0]], set())


def _compiler_nodes(schematic, top, wanted):
    circuits = _circuits(schematic, schematic=True)
    inventory = {}
    logical = {}
    for master, path, node, elements in _walk(circuits, top):
        for card in elements:
            kind = card[0][0]
            names = card[1:-1] if kind == "x" else card[1:5 if kind == "m" else 3]
            for name in names:
                native = path + name
                if native in wanted:
                    logical[native] = node(name)
        if master in {"cell_1rw", "dummy_cell_1rw"}:
            names = (node("q"), node("q_bar"))
            if any(name in inventory for name in names) or names != (path + "q", path + "q_bar"):
                raise ValueError(f"ambiguous schematic storage identity at {path}")
            if not {"q", "q_bar"} <= {n for card in elements if card[0].startswith("m") for n in card[1:4]}:
                raise ValueError(f"missing schematic storage devices at {path}")
            inventory.update(dict.fromkeys(names, master == "cell_1rw"))
    if set(logical) != set(wanted):
        missing = sorted(set(wanted) - logical.keys())
        raise ValueError(f"unresolved schematic observation {missing[0]}")
    return inventory, logical


def _source_devices(schematic, top):
    for _, path, node, elements in _walk(_circuits(schematic, schematic=True), top):
        for name, *fields in elements:
            if not name.startswith("m"):
                continue
            source = path.removeprefix(ROOT).replace(".", "/") + name
            multiple = next((Decimal(param[2:]) for param in fields[5:] if param.startswith("m=")), 1)
            count = int(multiple)
            if count <= 0 or count != multiple:
                raise ValueError(f"invalid source MOS multiplicity at {source}")
            for index in range(count):
                key = source if count == 1 else f"{source}[{index}]"
                yield key, (tuple(map(node, fields[:4])), fields[4])


def _physical_owners(owners, devices, schematic, top, pins, component):
    source = dict(_source_devices(schematic, top))
    if owners["ports"] != pins or source.keys() != owners["fingers"].keys():
        raise ValueError("physical receipt omits source fingers or ordered ports")
    physical = {}
    wire_nets = {}

    def connect(landing, net):
        wire = component(landing)
        if wire_nets.setdefault(wire, net) != net:
            raise ValueError("physical terminal receipt joins different source nets")

    for pin in pins:
        node = "0" if pin == "gnd" else ROOT + pin
        connect(node, node)
    for key, item in owners["fingers"].items():
        element = ROOT + item["element"]
        nodes = tuple("0" if name in {"0", "gnd"} else ROOT + name for name in item["dgsb"])
        native, model = source[key]
        emitted, emitted_model = devices[element]
        d, g, s, b = emitted
        if (element in physical or model != emitted_model
                or nodes not in {emitted, (s, g, d, b)}):
            raise ValueError(f"physical receipt disagrees with emitted D/G/S/B at {element}")
        physical[element] = nodes
        for landing, net in zip(nodes, native, strict=True):
            connect(landing, net)
    if physical.keys() != devices.keys() or len(set(wire_nets.values())) != len(wire_nets):
        raise ValueError("physical terminal receipt omits devices or splits a source conductor")
    return wire_nets, physical


def _check_owned_roles(roles, paths, idle, owners, physical, pins, component, wire_nets, schematic, top):
    def endpoint(ref, allowed, *, gate=False):
        key, terminal = ref
        if terminal == "port" and not gate and key in pins:
            return ROOT + key
        if terminal not in allowed:
            raise ValueError(f"invalid designated physical terminal {ref}")
        element = ROOT + owners["fingers"][key]["element"]
        drain, control, source, body = physical[element]
        if gate and component(drain) == component(source):
            raise ValueError(f"degenerate receiving gate at {element}")
        return dict(zip("dgsb", (drain, control, source, body), strict=True))[terminal]

    schematic_circuits = _circuits(schematic, schematic=True)
    instances = {}
    registers = set()
    for master, path, node, _ in _walk(schematic_circuits, top):
        key = path.removeprefix(ROOT).rstrip(".").replace(".", "/")
        instances[key] = {pin: node(pin) for pin in schematic_circuits[master][0]}
        if master == "dff":
            registers.add(key)
    source_mos = dict(_source_devices(schematic, top))
    source_idle = {
        role: {endpoint((key, "g"), {"g"}, gate=True)
               for key, (nodes, _) in source_mos.items() if nodes[1] == ROOT + control}
        for role, control in {"wordline": "wl_en0", "sense": "s_en0", "write": "w_en0",
                              "precharge": "p_en_bar0"}.items()
    }
    source_idle["wordline"].update(endpoint(items["wordline"][-1][1], {"g"}, gate=True)
                                   for items in roles["paths"].values())
    owned_idle = {role: [endpoint(ref, {"g"}, gate=True) for ref in refs]
                  for role, refs in roles["idle_receivers"].items()}
    if owned_idle != idle:
        raise ValueError("idle observations differ from the designated physical receiving inventory")
    if {role: set(nodes) for role, nodes in owned_idle.items()} != source_idle:
        raise ValueError("idle receivers omit or substitute gates on the source control conductors")
    owned_paths = {}
    for q, items in roles["paths"].items():
        owned_paths[q] = {}
        for role, segments in items.items():
            receivers = owned_paths[q][role] = []
            for index, (driver, receiver) in enumerate(segments):
                # Bitline segments run from the cell access transistor towards the sense input.
                last = index == len(segments) - 1
                gate = last and role in IDLE_ROLES
                receivers.append([endpoint(driver, {"d", "s"}),
                                  endpoint(receiver, {"g"} if gate else {"d", "g", "s"}, gate=gate)])
            if role in {"bl", "br"} and len(segments) == 2:
                _, mux_in = segments[0]
                mux_out, _ = segments[1]
                if mux_in[0] != mux_out[0] or {mux_in[1], mux_out[1]} != {"d", "s"}:
                    raise ValueError("bitline segments do not cross the designated mux transistor")
            if role in {"sense", "write", "precharge"} and (
                wire_nets.get(component(receivers[-1][1])) != ROOT + {
                    "sense": "s_en0", "write": "w_en0", "precharge": "p_en_bar0",
                }[role]
            ):
                raise ValueError(f"designated {role} receiver does not land on its source control")
        _check_selected_source(q, items, instances, registers, source_mos)
    if owned_paths != paths:
        raise ValueError("active observations differ from the designated ordered physical endpoints")


def _check_selected_source(q, paths, instances, registers, devices):
    def owner(ref):
        return ref[0].rpartition("/")[0]

    def net(ref):
        key, terminal = ref
        return ROOT + key if terminal == "port" else devices[key][0]["dgsb".index(terminal)]

    def end(role):
        return paths[role][-1][1]

    cell = q.removeprefix(ROOT).rsplit(".", 1)[0].replace(".", "/")
    bitlines = {role: paths[role][0][0] for role in ("bl", "br")}
    if any(owner(ref) != cell or net(ref) != instances[cell].get(role) for role, ref in bitlines.items()):
        raise ValueError("selected bitline launch does not belong to the addressed source cell")
    read_pad, write_pad = end("read_data"), paths["write_data"][0][0]
    output = re.fullmatch(r"dout0\[(\d+)\]", read_pad[0])
    if output is None or read_pad[1] != "port" or tuple(write_pad) != (f"din0[{output[1]}]", "port"):
        raise ValueError("selected data paths use different compiler bus bits")
    sense = owner(end("sense"))
    amp = instances[sense]
    if (net(end("sense")) != amp.get("en") or net(paths["read_data"][0][0]) != amp.get("dout")
            or owner(paths["read_data"][0][0]) != sense or net(read_pad) != amp.get("dout")
            or any(owner(end(role)) != sense or net(end(role)) != amp.get(role) for role in bitlines)):
        raise ValueError("selected sense receiver, bitlines and read pad do not use the same source amplifier")
    writer = owner(end("write"))
    write = instances[writer]
    if (len(paths["write_data"]) != 2 or owner(end("write_data")) != writer
            or net(end("write_data")) != write.get("din") or net(end("write")) != write.get("en")
            or any(write.get(role) != amp.get(role) for role in bitlines)):
        raise ValueError("selected data and enable do not reach the source write driver on both bitlines")
    _, data_in = paths["write_data"][0]
    data_out, _ = paths["write_data"][1]
    register_key = owner(data_in)
    register = instances[register_key]
    if (register_key not in registers or register_key != owner(data_out)
            or net(data_in) != register.get("d") or net(data_out) != register.get("q")):
        raise ValueError("selected write data bypasses its source data register")
    precharge = instances[owner(end("precharge"))]
    if (net(end("precharge")) != precharge.get("en_bar")
            or any(precharge.get(role) != net(ref) for role, ref in bitlines.items())):
        raise ValueError("precharge receiver does not control the selected source bitlines")
    if len(paths["bl"]) != len(paths["br"]):
        raise ValueError("selected complementary bitlines have different mux structure")
    if len(paths["bl"]) == 2:
        mux_ref = paths["bl"][0][1]
        mux = instances[owner(mux_ref)]
        select = re.fullmatch(r"(.+\.sel0_)(\d+)", mux.get("sel", ""))
        column = re.search(r"/xbit_r\d+_c(\d+)$", cell)
        if not select or not column:
            raise ValueError("cannot resolve the selected source column and mux select")
        wires = {int(match[1]) for nodes, _ in devices.values()
                 if (match := re.fullmatch(re.escape(select[1]) + r"(\d+)", nodes[1]))}
        ways = len(wires)
        if (wires != set(range(ways)) or not ways or divmod(int(column[1]), ways) != (int(output[1]), int(select[2]))
                or any(owner(paths[role][0][1]) != owner(mux_ref) or mux.get(role) != net(ref)
                       or mux.get(role + "_out") != amp.get(role) for role, ref in bitlines.items())):
            raise ValueError("physical mux does not switch the selected source column and data bit")


class SimulatorBindings:
    """Validate external observations and physical device landings without changing the deck."""

    def __init__(self, data, text, inventory, count, element_counts, *, logical, schematic, owners, roles):
        top = data["top"]
        self.nodes = data["nodes"]
        if not self.nodes or any(not self._internal(node) for node in (*self.nodes, *self.nodes.values())):
            raise ValueError("expected explicit compiler-to-physical simulator node bindings")
        self.source_nets = data["source_nets"]
        if logical.keys() != self.nodes.keys() or any(
                self.source_nets.get(physical) != logical[native] for native, physical in self.nodes.items()):
            raise ValueError("emitted observation does not match its schematic net in the terminal correspondence")
        if (sum(inventory.values()) != 2 * count or not inventory or not inventory.keys() <= self.nodes.keys()):
            raise ValueError("simulator bindings omit addressed or dummy storage states")
        self.addressed = {name for name, addressed in inventory.items() if addressed}
        self.storage = [(self.nodes[name], self.nodes[name + "_bar"])
                        for name in inventory if name.endswith(".q")]
        circuits = _circuits(text)
        self.pins = circuits[top][0]
        self.paths = data["paths"]
        self.idle = data["idle_receivers"]
        if set(self.idle) != IDLE_ROLES or any(not nodes or len(set(nodes)) != len(nodes)
                                               for nodes in self.idle.values()):
            raise ValueError("simulator bindings need distinct idle receivers for each control")
        if (not self.paths or any(set(paths) != PATH_ROLES for paths in self.paths.values())
                or any(q not in self.addressed or not q.endswith(".q") for q in self.paths)):
            raise ValueError("simulator bindings need complete active paths for addressed storage")
        self._verify(circuits, top, element_counts, schematic, owners, roles)

    @staticmethod
    def _internal(node):
        return isinstance(node, str) and node.startswith(ROOT) and NODE.fullmatch(node) is not None

    def _verify(self, circuits, top, expected, schematic, owners, roles):
        resistors = defaultdict(set)
        capacitors = []
        terminals = defaultdict(set)
        channels = defaultdict(list)
        devices = {}
        canonical_nodes = set()
        counts = Counter()
        for _, path, node, elements in _walk(circuits, top):
            names = set()
            for name, *fields in elements:
                if name in names:
                    raise ValueError(f"duplicate extracted device {path}{name}")
                names.add(name)
                kind = name[0]
                if kind == "m" and len(fields) >= 5:
                    placed = tuple(map(node, fields[:4]))
                    devices[path + name] = placed, fields[4]
                    for terminal, landing in zip("dgsb", placed, strict=True):
                        terminals[landing].add(terminal)
                    drain, gate, source, _ = placed
                    channels[drain].append((gate, source))
                    channels[source].append((gate, drain))
                    canonical_nodes.update(placed)
                    counts["mos"] += 1
                elif kind in "rc" and len(fields) == 3:
                    a, b = map(node, fields[:2])
                    _positive_component(fields[2])
                    if a == b:
                        raise ValueError(f"shorted extracted RC device {path}{name}")
                    canonical_nodes.update((a, b))
                    if kind == "r":
                        resistors[a].add(b)
                        resistors[b].add(a)
                        counts["resistors"] += 1
                    else:
                        capacitors.append((a, b))
                        counts["capacitors"] += 1
                elif kind != "x":
                    raise ValueError(f"invalid extracted device {path}{name}")
        if counts != Counter(expected):
            raise ValueError("simulator netlist inventory differs from the extraction receipt")
        if not set(self.nodes.values()) <= canonical_nodes:
            raise ValueError("compiler observation does not exist in the emitted simulator namespace")
        if (not set(self.source_nets) <= canonical_nodes or
                any(not self._internal(node) for node in self.source_nets.values())):
            raise ValueError("unresolved physical node or source net in the terminal correspondence")

        parts = {}
        def component(first):
            if first not in parts:
                parts[first] = first
                pending = [first]
                while pending:
                    for node in resistors.get(pending.pop(), ()):
                        if node not in parts:
                            parts[node] = first
                            pending.append(node)
            return parts[first]

        rails = {component("0"), component(ROOT + "vdd")}
        wire_nets, physical = _physical_owners(owners, devices, schematic, top, self.pins, component)
        if any(wire_nets.get(component(node)) != net for node, net in self.source_nets.items()):
            raise ValueError("simulator observations disagree with physical terminal ownership")
        _check_owned_roles(roles, self.paths, self.idle, owners, physical, self.pins, component, wire_nets,
                           schematic, top)
        if len(rails) != 2:
            raise ValueError("shorted simulator supply and return")
        pin_nodes = {ROOT + pin for pin in self.pins} - {ROOT + "vdd", ROOT + "gnd"}
        driven = {component(node) for node in pin_nodes if not node.startswith(ROOT + "dout")}
        storage_nodes = [node for pair in self.storage for node in pair]
        storage_parts = {component(node) for node in storage_nodes}
        if len(storage_parts) != len(storage_nodes) or storage_parts & (rails | driven):
            raise ValueError("shorted or unresolved addressed or dummy storage terminals")

        ground_caps, coupled = set(), set()
        live = {component(node) for node, roles in terminals.items() if roles & {"d", "g", "s"}}
        if not storage_parts <= live:
            raise ValueError("addressed or dummy storage is disconnected from physical devices")
        for a, b in capacitors:
            left, right = component(a), component(b)
            if left == right:
                continue
            if left == component("0"):
                ground_caps.add(right)
            elif right == component("0"):
                ground_caps.add(left)
            elif left in live and right in live and left not in rails and right not in rails:
                coupled.update((left, right))

        for role, nodes in self.idle.items():
            if any(not self._internal(node) or node not in self.source_nets or "g" not in terminals.get(node, ())
                   or component(node) in rails | driven for node in nodes):
                raise ValueError(f"unresolved physical idle {role} receiver")
        self.path_components = {}
        storage_channels = defaultdict(list)
        for landing, devices in channels.items():
            if component(landing) in storage_parts:
                storage_channels[component(landing)].extend(devices)
        for q, paths in self.paths.items():
            parts_by_role = self.path_components[q] = {}
            for role, segments in paths.items():
                if not segments:
                    raise ValueError(f"missing routed {role} segments")
                if role not in {"bl", "br", "write_data"} and len(segments) != 1:
                    raise ValueError(f"unverified inter-stage continuity for routed {role}")
                wire_parts = []
                for driver, receiver in segments:
                    start, end = component(driver), component(receiver)
                    if (driver == receiver or start != end or start in rails or
                            start not in ground_caps or start not in coupled or
                            driver not in self.source_nets or receiver not in self.source_nets or
                            (driver not in pin_nodes and not terminals.get(driver, set()) & {"d", "s"}) or
                            (receiver not in pin_nodes and not terminals.get(receiver, set()) & {"d", "g", "s"})):
                        raise ValueError(f"unverified {role} driver, receiver or distributed R/C")
                    wire_parts.append(start)
                receiver = segments[-1][1]
                if role in IDLE_ROLES and receiver not in self.idle[role]:
                    raise ValueError(f"unverified {role} receiving gate")
                parts_by_role[role] = wire_parts
            if set(parts_by_role["bl"]) & set(parts_by_role["br"]):
                raise ValueError("shorted simulator bitline rails")
            switches = {}
            for role in ("bl", "br"):
                segments = paths[role]
                if len(segments) == 2:
                    before, after = segments[0][1], segments[1][0]
                    switches[role] = {component(gate) for gate, other in channels[before] if other == after}
                elif len(segments) != 1:
                    raise ValueError(f"unexpected segment sequence for the routed {role}")
            if switches and (set(switches) != {"bl", "br"} or len(switches["bl"] & switches["br"]) != 1):
                raise ValueError("routed bitlines do not share one physical column select")
            wordline = paths["wordline"][-1][1]
            # A selected cell has one access transistor from each complementary
            # storage conductor to its corresponding bitline, on the same wordline.
            selected = {"bl": component(self.nodes[q]), "br": component(self.nodes[q + "_bar"])}
            selected_gates = set()
            for role, storage in selected.items():
                bitline = parts_by_role[role][0]
                landing = paths[role][0][0]
                gates_on_wl = {gate for gate, other in storage_channels[storage]
                               if component(gate) == component(wordline) and component(other) == bitline}
                if not gates_on_wl or not any(gate in gates_on_wl and component(other) == storage
                                              for gate, other in channels[landing]):
                    raise ValueError(f"routed {role} and wordline do not reach the selected storage pair")
                selected_gates.update(gates_on_wl)
            if wordline not in selected_gates:
                raise ValueError("wordline receiver is not an access gate on the selected storage pair")
        self.observation_components = {name: component(node) for name, node in self.nodes.items()}

    def active_paths(self, probes):
        q = probes["q"]
        try:
            paths = self.paths[q]
            parts = self.path_components[q]
            observations = {name: self.nodes[probes[name]] for name in ("bl", "br", "sense", "q", "qbar")}
        except KeyError as error:
            raise ValueError(f"unresolved routed active observation {error}") from error
        if (probes["qbar"] != q + "_bar" or len(set(observations.values())) != len(observations)
                or ROOT + probes["dout"] != paths["read_data"][-1][1]
                or ROOT + probes["dout"].replace("dout", "din", 1) != paths["write_data"][0][0]
                or any(self.observation_components[probes[role]] not in parts[role] for role in ("bl", "br", "sense"))):
            raise ValueError("physical path does not match the selected OpenRAM read/write observations")
        return {role: paths[role][-1][1] for role in ("bl", "br", "sense")}

    def pulse_receivers(self, probe):
        return {role: self.paths[probe][role][-1][1] for role in PULSE_ROLES}

    def solver_nodes(self, instance):
        terminals = {ROOT + pin for pin in self.pins}
        return {instance.lower() + "." + node[len(ROOT):] for node in self.source_nets.keys() - terminals}

    def access_node(self, node, instance):
        """Resolve a physical node in the compiler's bench, including positional pads."""
        if not self._internal(node) or node not in self.source_nets:
            raise ValueError(f"unresolved routed access node {node}")
        relative = node[len(ROOT):]
        if relative in self.pins:
            return "0" if relative == "gnd" else bench_pin(relative)
        return f"{instance.lower()}.{relative}"

    def bind_measurements(self, text, instance):
        for statement in statements(text):
            if statement[:2] != [".meas", "tran"]:
                raise ValueError("routed access measurement file contains a non-measurement statement")
        result = self.translate(text, instance)
        for statement in statements(result):
            # The compiler emits scalar voltage observations, except for its
            # differential path test, which subtracts two scalar observations.
            line = " ".join(statement)
            if re.search(r"\bv\s*\(", VOLTAGE.sub("", line)):
                raise ValueError("unsupported voltage observation in routed access measurements")
        return result

    def translate(self, text, instance):
        prefix = instance.lower() + "."
        external = {bench_pin(pin) for pin in self.pins} | {"0"}

        def replace(match):
            name = match[1].lower()
            if not name.startswith(prefix):
                if name not in external:
                    raise ValueError(f"unexpected simulator observation {name}")
                return match[0]
            native = ROOT + name[len(prefix):]
            if native not in self.nodes:
                raise ValueError(f"unresolved OpenRAM observation {native}")
            return f"v({self.access_node(self.nodes[native], instance)})"

        return VOLTAGE.sub(replace, text)


def access_measurement_program(deck, receiver_nodes=None, pulse_receivers=None):
    lines = {}
    for name in ("delay_lh0", "delay_hl0", "delay_sen0", "v_delay_lh0", "v_delay_hl0",
                 "read0_power0", "read1_power0"):
        match = re.search(rf"^\.meas\s+tran\s+{name}\s+.+$", deck, re.I | re.M)
        if match is None:
            raise ValueError(f"missing OpenRAM measurement {name}")
        lines[name] = match[0]
    delay_pattern = r"\bTD=([\d.eE+-]+)n\b"
    starts = [re.search(delay_pattern, lines[name], re.I) for name in ("delay_lh0", "delay_hl0", "delay_sen0")]
    if not all(starts):
        raise ValueError("OpenRAM read measurements do not declare their trigger windows")
    rise_start, fall_start, sense_start = (Decimal(match[1]) for match in starts)
    # OpenRAM times sense enable in the read-zero cycle. Use the same clock phase in the read-one cycle.
    shift = rise_start - fall_start
    rise_sense = re.sub(delay_pattern, lambda match: f"TD={Decimal(match[1]) + shift}n", lines["delay_sen0"], flags=re.I)
    extra = []
    edge = re.search(r"\bTARG\s+(\S+)\s+VAL=([\d.eE+-]+)\s+RISE=1\b", lines["delay_sen0"], re.I)
    clock = re.search(r"\bTRIG\s+(\S+)\s+VAL=([\d.eE+-]+)\s+FALL=1\b", lines["delay_sen0"], re.I)
    if edge is None or clock is None:
        raise ValueError("OpenRAM sense-enable measurement does not declare its clock and control edges")
    sense_signal, sense_threshold = edge.groups()
    if receiver_nodes is not None:
        receiver = f"v({receiver_nodes['sense']})"
        # Keep the compiler's source timing and independently time the receiving gate.
        for key, line in (("one", rise_sense), ("zero", lines["delay_sen0"])):
            extra.append(line.replace("delay_sen0", f"delay_sen_receiver_{key}0").replace(sense_signal, receiver))
        sense_signal = receiver
    extra.append(rise_sense.replace("delay_sen0", "delay_sen_read_one0"))
    clock_signal, clock_threshold = clock.groups()
    for suffix, at_ns in (("lh", sense_start + shift), ("hl", sense_start)):
        level = lines[f"v_delay_{suffix}0"]
        level, count = re.subn(r"\bAT=[\d.eE+-]+n\b", f"AT={at_ns}n", level, flags=re.I)
        if count != 1:
            raise ValueError(f"OpenRAM output measurement v_delay_{suffix}0 needs one sample time")
        extra.append(level.replace(f"v_delay_{suffix}0", f"v_preclock_{suffix}0"))
        data = "one" if suffix == "lh" else "zero"
        output = re.search(r"\bFIND\s+(\S+)\s+AT=", level, re.I)
        if output is None:
            raise ValueError(f"OpenRAM output measurement v_delay_{suffix}0 is missing its signal")
        power = lines["read1_power0" if data == "one" else "read0_power0"]
        end = re.search(r"\bTO=([\d.eE+-]+n)\b", power, re.I)
        if end is None:
            raise ValueError(f"OpenRAM read {data} power lacks a cycle end")
        extra.append(f".meas tran v_dout_read_end_{data}0 FIND {output[1]} "
                     f"WHEN {clock_signal}={clock_threshold} RISE=1 TD={end[1]}")
        sense_window = f"WHEN {sense_signal}={sense_threshold} RISE=1 TD={at_ns}n"
        extra.append(f".meas tran v_dout_sense_{data}0 FIND {output[1]} {sense_window}")
        for side in ("bl", "br"):
            signal = re.search(rf"^\.meas\s+tran\s+v_{side}_read_{data}0\s+FIND\s+(\S+)\s+AT=",
                               deck, re.I | re.M)
            if signal is None:
                raise ValueError(f"missing OpenRAM bitline measurement v_{side}_read_{data}0")
            extra.append(f".meas tran v_{side}_sense_{data}0 FIND {signal[1]} {sense_window}")
            if receiver_nodes is not None:
                extra.append(f".meas tran v_{side}_receiver_{data}0 FIND v({receiver_nodes[side]}) {sense_window}")
    if pulse_receivers is not None:
        for name, role, operation, bit in pulse_measurements():
            power = re.search(rf"^\.meas\s+tran\s+{operation}{bit}_power0\s+.*?"
                              r"\bFROM=(\S+)\s+TO=(\S+)", deck, re.I | re.M)
            if power is None:
                raise ValueError(f"missing OpenRAM {operation} {bit} power window")
            for suffix, operation_name in (("", "MAX"), ("_min", "MIN")):
                extra.append(f".meas tran {name}{suffix} {operation_name} "
                             f"v({pulse_receivers[role]}) from={power[1]} to={power[2]}")
    return deck + "\n" + "\n".join(extra) + "\n"
