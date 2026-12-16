"""Check routed FIFO power captures against independently counted gate activity."""

from base64 import b64encode
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from gzip import compress
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

from collect_pulp_physical import checked_power_activity, power_sample, require_matched_power

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))
from lib2verilog import _attr, _groups, _strip_comments


PORTS = "wclk rclk wrst_n rrst_n winc rinc wfull rempty wdata rdata".split()
FLOP_PINS = "CK D RN Q QN".split()
DUT = ("fifo_stream_tb", "dut")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def trace(path, flops, start, end, annotated, connections):
    """Read the settled end-of-timestamp values of the relevant Icarus signals."""
    paths, widths, positions, scopes, timescale = {}, {}, {}, [], []
    with path.open() as source:
        for line in source:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "$scope":
                scopes.append(fields[2])
            elif fields[0] == "$upscope":
                scopes.pop()
            elif fields[0] == "$timescale":
                while fields[-1] != "$end":
                    fields.extend(next(source).split())
                timescale = fields[1:-1]
            elif fields[0] == "$var":
                width, code, name = int(fields[2]), fields[3], fields[4]
                require(widths.setdefault(code, width) == width, "Inconsistent VCD alias width")
                paths[(*scopes, name)] = code
                if tuple(scopes[:len(DUT)]) != DUT:
                    continue
                pin = "/".join([*scopes[len(DUT):], name])
                if width == 1 and len(fields) == 6:
                    positions[pin] = (code, 0)
                else:
                    vector = re.fullmatch(r"\[(-?\d+)(?::(-?\d+))?\]", fields[5])
                    require(vector is not None, f"Missing VCD bit range for {pin}")
                    msb = int(vector[1])
                    lsb = int(vector[2]) if vector[2] is not None else msb
                    step = 1 if msb >= lsb else -1
                    require(abs(msb - lsb) + 1 == width, f"Wrong VCD bit range for {pin}")
                    for bit in range(width):
                        positions[f"{pin}[{lsb + bit * step}]"] = (code, bit)
            elif fields[0] == "$enddefinitions":
                break
        require("".join(timescale) == "1ps", "Expected a 1 ps VCD timescale")
        ports = {pin: paths[(*DUT, pin)] for pin in PORTS}
        pins = {name: [paths[(*DUT, name, pin)] for pin in FLOP_PINS] for name in flops}
        marker = paths[("fifo_stream_tb", "window_closed")]
        tracked = {*ports.values(), marker, *(code for cell in pins.values() for code in cell)}
        pin_map = {}
        for pin in sorted(annotated):
            location = positions.get(pin, positions.get(connections.get(pin)))
            require(location is not None, f"Annotated pin {pin} has no routed VCD pin or net")
            pin_map[pin] = location
        required = tracked | {code for code, _ in pin_map.values()}
        events = defaultdict(list)
        unknown = set()
        raw_values, initials = {}, set()
        transitions = {code: [0] * widths[code] for code in required}
        pending = {}
        time = None

        def record(code, raw):
            if code not in required:
                return
            require(time is not None, "Power-contributing VCD value precedes the capture")
            if len(raw) > widths[code] or "x" in raw or "z" in raw:
                unknown.add(code)
                return
            value = int(raw, 2)
            if time == start:
                initials.add(code)
            if code in raw_values:
                changed = value ^ raw_values[code]
                while changed:
                    low = changed & -changed
                    transitions[code][low.bit_length() - 1] += 1
                    changed ^= low
            raw_values[code] = value
            if code in tracked:
                pending[code] = value

        def store():
            for code, value in pending.items():
                history = events[code]
                if not history or value != history[-1][1]:
                    history.append((time, value))
            pending.clear()

        for line in source:
            if line.startswith("#"):
                if time is None:
                    require(int(line[1:]) == start, "Incorrect VCD start timestamp")
                else:
                    store()
                new_time = int(line[1:])
                require(time is None or new_time > time, "VCD timestamps must strictly increase")
                time = new_time
            elif line.startswith(("0", "1", "x", "z", "X", "Z")):
                record(line[1:].strip(), line[0].lower())
            elif line.startswith("b"):
                raw, code = line[1:].split()
                record(code, raw.lower())
            elif line.startswith("$"):
                command = line.strip()
                # Icarus emits a parameter-only dump block before the first timestamp.
                if time is None and (command == "$dumpall"
                                     or (command.startswith("$comment ") and command.endswith(" $end"))):
                    continue
                require(command in {"$dumpvars", "$end"}, f"Unexpected VCD command {command}")
        store()
    require(time == end and events[marker] == [(start, 0), (end, 1)], "Incorrect VCD end marker")
    require(required == initials and not unknown, "A power-contributing VCD bit is unknown or uninitialized")
    inventory = [[pin, code, bit, transitions[code][bit]] for pin, (code, bit) in pin_map.items()]
    return {pin: events[code] for pin, code in ports.items()}, events, pins, transitions, inventory


class Clock:
    def __init__(self, history, start, end, period, phase):
        high = period // 2
        # A capture starts with a state snapshot. Edges on its final timestamp
        # count toward work, even though they contribute no dwell time.
        self.rises = list(range(start + 1 + (phase + high - start - 1) % period, end + 1, period))
        self.falls = list(range(start + 1 + (phase - start - 1) % period, end + 1, period))
        initial = int((start - phase - high) % period < high + period % 2)
        expected = [(start, initial), *sorted([(t, 1) for t in self.rises] + [(t, 0) for t in self.falls])]
        require(history == expected, f"Unexpected clock edges or phase for {period} ps clock")
        self.high_ps = lambda t: self.high_time(t, phase + high, period, period - high)
        self.duty = (self.high_ps(end) - self.high_ps(start)) / (end - start)
        self.density = (len(self.rises) + len(self.falls)) / ((end - start) * 1e-12)

    @staticmethod
    def high_time(time, rise, period, high):
        cycles, remainder = divmod(time - rise, period)
        return cycles * high + min(remainder, high)

    def summary(self):
        return {"rises": len(self.rises), "falls": len(self.falls), "high_fraction": self.duty}


def endpoint(ports, clock, prefix, start_index, bits, finish, full_toggle):
    control, backpressure, data = {
        "write": ("winc", "wfull", "wdata"),
        "read": ("rinc", "rempty", "rdata"),
    }[prefix]
    accept = []
    for time in clock.rises:
        previous = lambda pin: ports[pin][bisect_right(ports[pin], (time - 1, 1 << bits)) - 1][1]
        if previous(control) and not previous(backpressure):
            index = start_index + len(accept)
            payload = (index * 0x9e3779b97f4a7c15) % (1 << bits)
            if full_toggle:
                payload = (index % 2) * ((1 << bits) - 1)
            require(previous(data) == payload, f"{prefix} payload mismatch at {time} ps")
            accept.append(time)
    require(len(accept) == finish - start_index, f"{prefix} work disagrees with scoreboard")
    return len(accept)


def state_groups(body, pin_order):
    """Decode the library's minterms without treating Q and QN as independent."""
    states = {}
    for condition, value in body:
        bits = {}
        for term in condition.split(" & "):
            bits[term.lstrip("!")] = int(not term.startswith("!"))
        require(set(bits) == set(pin_order) | {"RN", "QN"}, f"Unsupported Liberty state {condition}")
        if bits["RN"]:
            require(bits["QN"] == 1 - bits["Q"], f"Unexpected complement in {condition}")
            key = tuple(bits[pin] for pin in pin_order)
            require(key not in states, f"Duplicate Liberty state {condition}")
            states[key] = value
    require(len(states) == 2 ** len(pin_order), "Incomplete Liberty state partition with reset inactive")
    return states


def clock_tables(liberty):
    body = _strip_comments(liberty.read_text())
    _, library = next(_groups(body, "library"))
    require(_attr(library, "time_unit") == "1ns" and _attr(library, "voltage_unit") == "1V"
            and _attr(library, "leakage_power_unit") == "1nW"
            and re.search(r"capacitive_load_unit\s*\(\s*1\s*,\s*ff\s*\)", library),
            "Unexpected Liberty units")
    flop = next(cell for name, cell in _groups(library, "cell") if name == "DFFR_X1")
    clock = next(pin for name, pin in _groups(flop, "pin") if name == "CK")

    def table_limits(group, edge):
        _, table = next(_groups(group, f"{edge}_power"))
        values = lambda name: tuple(float(number) for number in re.search(
            rf'{name}\s*\("([^"]+)"\)', table)[1].split(","))
        energies = values("values")
        index = values("index_1") if len(energies) > 1 else ()
        return index, energies

    tables = state_groups(((_attr(g, "when"), (table_limits(g, "rise"), table_limits(g, "fall")))
                           for _, g in _groups(clock, "internal_power")), ("D", "Q"))
    leakage = state_groups(((_attr(g, "when"), float(_attr(g, "value")))
                            for _, g in _groups(flop, "leakage_power")), ("CK", "D", "Q"))
    return tables, leakage


def interpolate(table, slew):
    xs, ys = table
    if not xs:
        return ys[0]
    require(xs[0] <= slew <= xs[-1], f"Clock slew {slew:g} ns outside Liberty table")
    hi = min(bisect_right(xs, slew), len(xs) - 1)
    lo = hi - 1
    return ys[lo] + (ys[hi] - ys[lo]) * (slew - xs[lo]) / (xs[hi] - xs[lo])


def clock_edge_power_bounds(clock, transition_count, rise, fall, tables, window, name):
    """Bound CK internal power over reset-inactive data states at the measured slews."""
    counts = len(clock.rises), len(clock.falls)
    require(transition_count == sum(counts),
            f"{name}: raw flop clock activity disagrees with its port clock (CK edge count mismatch)")
    extrema = []
    for edge, slew in enumerate((rise, fall)):
        require(math.isfinite(slew) and slew > 0, f"{name}: invalid measured CK slew")
        energies = [interpolate(state[edge], slew) for state in tables.values()]
        extrema.append((min(energies), max(energies)))
    # Each Liberty edge energy is in fJ. The capture duration is in ps.
    return tuple(math.fsum(count * energy for count, energy in zip(counts, bound)) * 1e-3 / window
                 for bound in zip(*extrema))


def gross_energy_j(sample):
    dynamic, leakage, window = (sample[key] for key in ("dynamic_w", "leakage_w", "window_ps"))
    require(all(math.isfinite(value) and value >= 0 for value in (dynamic, leakage))
            and type(window) is int and window > 0, "Invalid gross state estimate")
    return (dynamic + leakage) * window * 1e-12


def flop_state(clock, signals, start, end):
    """Count joint dwell and sample the settled pre-edge state at each clock edge."""
    dwell, edge_counts = defaultdict(int), defaultdict(int)
    changes = sorted((time, pin, value) for pin, history in enumerate(signals) for time, value in history)
    changes.append((end, 0, 0))
    state = [None] * len(signals)
    left = start
    for right, pin, value in changes:
        if right > left:
            d, reset_n, q, qn = state
            require(reset_n == 1 and q + qn == 1, "Flop reset asserted or outputs not complementary")
            high_ps = clock.high_ps(right) - clock.high_ps(left)
            dwell[0, d, q] += right - left - high_ps
            dwell[1, d, q] += high_ps
            for edge, times in enumerate((clock.rises, clock.falls)):
                edge_counts[edge, d, q] += bisect_right(times, right) - bisect_right(times, left)
            left = right
        state[pin] = value
    require(sum(dwell.values()) == end - start
            and sum(edge_counts.values()) == len(clock.rises) + len(clock.falls),
            "Flop duration or edge accounting is incomplete")
    return dwell, edge_counts


def sta_clock_power(path, flops):
    """Read the CK contribution that OpenSTA actually added to internal power."""
    values = defaultdict(list)
    name, on_clock_input = None, False
    with path.open() as report:
        for line in report:
            line = line.removeprefix("power: ").strip()
            if line.startswith("find power "):
                name = line.split()[-1]
                on_clock_input = False
            elif line.startswith("internal "):
                on_clock_input = name in flops and line.startswith(f"internal input {name}/CK ")
            elif on_clock_input and line.startswith("CK "):
                detail = line.removesuffix(" no pg_pin") if line.endswith(" no pg_pin") else line.rsplit(maxsplit=1)[0]
                values[name].append(Decimal(detail.split()[-1]))
    require(set(values) == flops and all(len(rows) == 6 for rows in values.values()),
            "OpenSTA CK details lack the six library states for each routed flop")
    return {name: (float(sum(rows)),
                   sum(float(Decimal(1).scaleb(value.as_tuple().exponent)) / 2 for value in rows if value))
            for name, rows in values.items()}


def check_power_table(log, sample, instances):
    fields = ("internal", "switching", "leakage")
    require(instances and len({row["name"] for row in instances}) == len(instances),
            "Missing or duplicated instance power records")
    # OpenSTA separately accumulates every instance into a float Total and
    # into a float category. The sum-of-products rounding bound for n terms
    # is gamma_n * sum(abs(terms)), with unit roundoff 2^-24 for binary32.
    unit_roundoff = 2 ** -24
    nu = len(instances) * unit_roundoff
    require(nu < 1, "Instance inventory exceeds the summation bound")
    gamma = nu / (1 - nu)
    for row in ("Sequential", "Combinational", "Clock", "Macro", "Pad", "Total"):
        entries = re.findall(rf"^{row}\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", log, re.M)
        require(len(entries) == 1, f"Expected exactly one {row} power row")
        internal, switching, leak, total = map(float, entries[0])
        parts = internal, switching, leak
        require(all(map(math.isfinite, (*parts, total)))
                and abs(math.fsum(parts) - total) <= 3 * unit_roundoff * math.fsum(map(abs, parts)),
                f"{row} power components do not sum to total")
        sample[row.lower()] = dict(zip((f"{field}_w" for field in fields), parts))
    residuals, instance_residuals, bounds = {}, {}, {}
    for field in fields:
        column = f"{field}_w"
        categories = math.fsum(sample[row][column] for row in ("sequential", "combinational", "clock", "macro", "pad"))
        terms = [row[field] for row in instances]
        require(all(map(math.isfinite, terms)), f"Nonfinite per-instance {field}")
        total = sample["total"][column]
        reference = math.fsum(terms)
        # The nine decimal print places in scientific notation add less
        # error than another binary32 rounding step.
        bound = (gamma + 2 * unit_roundoff) * math.fsum(map(abs, terms))
        require(abs(categories - reference) <= bound and abs(total - reference) <= bound,
                f"Instance powers do not reconcile with {field} categories and Total")
        residuals[column] = total - categories
        instance_residuals[column] = total - reference
        bounds[column] = bound
    sample.update(category_residual_w=residuals, instance_residual_w=instance_residuals,
                  instance_reduction_bound_w=bounds, reported_instances=len(instances))


def check_activity(row, expected_density, expected_duty, allowed_origins, label):
    density, duty, origin = row
    # The pin property prints six significant figures for density and three
    # decimal places for duty. The separate waveform check is exact.
    require(origin in allowed_origins and math.isclose(float(density), expected_density, rel_tol=5.2e-6)
            and math.isclose(float(duty), expected_duty, abs_tol=0.000501),
            f"{label}: STA activity {origin} {density}/{duty} differs from "
            f"the expected {expected_density:g}/{expected_duty:g}")


def record_instances(directory, label):
    raw = (directory / f"{label}-instances.json").read_bytes()
    record = b64encode(compress(raw, mtime=0)) + b"\n"
    require(len(record) < 250 * 1024, f"{label}: instance power record exceeds the capture limit")
    (directory / f"{label}-instance-power.txt").write_bytes(record)


def flop_power(directory, label, liberty, route, bits, depth, write_ps, read_ps, phase):
    sample = power_sample(directory, label, 0 if label == "idle" else 1024)
    sim_log = (directory / f"sim-{label}.log").read_text()
    accepted, consumed = map(int, re.search(r"accepted_at_start (\d+) consumed_at_start (\d+)", sim_log).groups())
    start = sample["window_start_ps"]
    window = sample["window_ps"]
    end = start + window
    netlist = (route / "routed.v").read_text()
    gates = re.findall(r"^\s+(\w+_X\d+)\s+(\S+)\s*\((.*?)\);", netlist, re.M | re.S)
    flops = {name for kind, name, _ in gates if kind == "DFFR_X1"}
    connections = {f"{name}/{pin}": net.strip().lstrip("\\") for _, name, ports in gates
                   for pin, net in re.findall(r"\.(\w+)\(([^)]*)\)", ports)}
    require(flops, "Missing routed DFFR_X1 instances")
    annotation = (directory / f"{label}-annotation.txt").read_text().partition("Annotated pins:\n")[2]
    annotated = set(re.findall(r"^\s*vcd\s+(\S+)$", annotation, re.M))
    require(len(annotated) == sample["vcd_annotated_pins"], "VCD pin inventory does not match the annotation count")
    ports, events, pins, transitions, inventory = trace(
        directory / f"{label}.vcd", flops, start, end, annotated, connections)
    pin_transitions = {pin: count for pin, _, _, count in inventory}
    clocks = {side: Clock(ports[side], start, end, period, offset) for side, period, offset in (
        ("wclk", write_ps, 0), ("rclk", read_ps, phase))}
    for side, clk in clocks.items():
        require(pin_transitions[side] == len(clk.rises) + len(clk.falls),
                f"{side}: raw clock activity disagrees with settled edges")
    idle = label == "idle"
    require(consumed == (0 if idle else 1) and 0 <= accepted - consumed <= depth,
            "Unexpected initial endpoint occupancy")
    require(all(ports[pin] == [(start, value)] for pin, value in (
        ("wrst_n", 1), ("rrst_n", 1), ("rinc", 1))), "Reset or downstream ready changed")
    if idle:
        require(all(ports[pin] == [(start, value)] for pin, value in (
            ("winc", 0), ("wfull", 0), ("rempty", 1), ("wdata", 0), ("rdata", 0))),
            "Clocked idle must stay empty with held-zero data")
    else:
        require(ports["rempty"][-1][1] == 1, "Traffic capture does not finish drained")
    finish = consumed + sample["words"]
    full_toggle = label == "full_toggle"
    sample.update(accepted_writes=endpoint(ports, clocks["wclk"], "write", accepted, bits, finish, full_toggle),
                  consumed_reads=endpoint(ports, clocks["rclk"], "read", consumed, bits, finish, full_toggle),
                  initial_occupancy=accepted - consumed,
                  final_occupancy=0, signed_occupancy_change=consumed - accepted,
                  clocks={side: clk.summary() for side, clk in clocks.items()})

    sta_rows = dict((fields[0], fields[1:]) for fields in (
        line.split() for line in (directory / f"{label}-flops.tsv").read_text().splitlines()))
    require(set(sta_rows) == flops, "STA and routed flop inventory disagree")
    tables, leakage = clock_tables(liberty)
    ck_report = sta_clock_power(directory / f"{label}-detail.txt", flops)
    clock_ids, flop_domain, origins, totals = {}, defaultdict(int), defaultdict(int), defaultdict(float)
    ck_rows = []
    ck_bounds = []
    for name, (ck, *signals) in pins.items():
        if ck not in clock_ids:
            matches = [side for side in clocks if events[ck] == ports[side]]
            require(len(matches) == 1, f"{name}: flop clock is not a unique copy of a port clock")
            clock_ids[ck] = matches[0]
        side = clock_ids[ck]
        clk = clocks[side]
        flop_domain[side] += 1
        rise, fall, *activity = sta_rows[name]
        rise_slew, fall_slew = float(rise), float(fall)
        ck_bounds.append(clock_edge_power_bounds(clk, transitions[ck][0], rise_slew, fall_slew, tables, window, name))
        require(len(activity) == 3 * len(FLOP_PINS), f"{name}: incomplete effective STA pin activity")
        origin = activity[2]
        origins[origin] += 1
        expected_density, expected_duty = clk.density, clk.duty
        if origin == "clock":
            # SDC clocks can take precedence over annotated activity in power.
            expected_density = 2e12 / (write_ps if side == "wclk" else read_ps)
            expected_duty = 0.5
        check_activity(activity[:3], expected_density, expected_duty, {"clock", "vcd"}, f"{name}/CK")
        dwell, edges = flop_state(clk, [events[code] for code in signals], start, end)
        d_high = sum(t for (_, d, _), t in dwell.items() if d) / window
        q_high = sum(t for (_, _, q), t in dwell.items() if q) / window
        for index, (pin, code, high) in enumerate(zip(FLOP_PINS[1:], signals, (d_high, 1, q_high, 1 - q_high)), 1):
            pin_density = transitions[code][0] / (window * 1e-12)
            check_activity(activity[3*index:3*(index+1)], pin_density, high, {"vcd", "constant"}, f"{name}/{pin}")
        marginal_mass, marginal_power = 0.0, 0.0
        for d, q in product((0, 1), repeat=2):
            # The four CK conditions require Q and QN to disagree. Multiplying
            # their marginals leaves positive mass on the impossible equal states.
            q_prob = q_high if q else 1 - q_high
            weight = (d_high if d else 1 - d_high) * q_prob ** 2
            marginal_mass += weight
            rise_e = interpolate(tables[d, q][0], rise_slew)
            fall_e = interpolate(tables[d, q][1], fall_slew)
            average_e = (rise_e + fall_e) / 2
            joint = (dwell[0, d, q] + dwell[1, d, q]) / window
            marginal_power += 1e-15 * expected_density * weight * average_e
            totals["ck_joint_dwell_internal_w"] += 1e-15 * expected_density * joint * average_e
            totals["ck_joint_edge_internal_w"] += 1e-3 * (
                edges[0, d, q] * rise_e + edges[1, d, q] * fall_e) / window
            for clock_state in (0, 1):
                totals["flop_joint_leakage_w"] += 1e-9 * leakage[clock_state, d, q] * (
                    dwell[clock_state, d, q] / window)
        totals["marginal_uncovered_flop_fraction"] += (1 - marginal_mass) / len(flops)
        reported, resolution = ck_report[name]
        require(abs(reported - marginal_power) <= resolution + abs(marginal_power) * 2e-6,
                f"{name}: reconstructed CK subtotal {marginal_power:g} differs from STA {reported:g}")
        totals["ck_marginal_internal_w"] += marginal_power
        totals["sta_ck_internal_w"] += reported
        totals["sta_ck_print_resolution_w"] += resolution
        ck_rows.append([name, side, rise, fall, activity, reported, marginal_power, resolution])

    log = (directory / f"power-{label}.log").read_text()
    require(re.findall(r"^fifo_period_ps (\d+) (\d+)$", log, re.M) == [(str(write_ps), str(read_ps))],
            "STA power report does not use the declared directed periods")
    instances_path = directory / f"{label}-instances.json"
    instances = json.loads(instances_path.read_text())
    require({name for _, name, _ in gates} == {row["name"] for row in instances},
            "Reported instance power inventory differs from the routed leaf cells")
    check_power_table(log, sample, instances)
    sample.update(flop_clock_domains=dict(flop_domain), sta_flop_clock_origins=dict(origins), **totals)
    sample["ck_internal_w_bounds"] = [math.fsum(bound) for bound in zip(*ck_bounds)]
    sample["gross_energy_j"] = gross_energy_j(sample)
    sample["sample"] = label
    sample["identity"] = {
        "bits": bits, "storage_depth": depth, "write_period_ps": write_ps, "read_period_ps": read_ps,
        "phase_ps": phase, "capture_id": (directory / "capture-id.txt").read_text().strip(),
        "checkpoint_sha256": sha256((route / "checkpoint.sha256").read_bytes()).hexdigest(),
        "activity_inputs_sha256": sha256((route / "activity-inputs.sha256").read_bytes()).hexdigest(),
        "liberty_sha256": sha256(liberty.read_bytes()).hexdigest(),
    }
    sample["annotation_inventory_sha256"] = sha256("\n".join(sorted(annotated)).encode()).hexdigest()
    sample["raw_annotated_pin_transitions"] = sum(pin_transitions.values())
    pin_evidence = directory / f"{label}-pin-evidence.txt"
    pin_evidence.write_bytes(b64encode(compress(json.dumps({"pins": inventory, "clock_inputs": ck_rows},
                                                     separators=(",", ":")).encode(), mtime=0)) + b"\n")
    filenames = (f"{label}.vcd", f"{label}-flops.tsv", f"{label}-detail.txt", instances_path.name,
                 f"{label}-instance-power.txt",
                 f"{label}-annotation.txt", f"sim-{label}.log", f"power-{label}.log", pin_evidence.name)
    sample["raw_sha256"] = {name: sha256((directory / name).read_bytes()).hexdigest() for name in filenames}
    (directory / f"{label}-activity.json").write_text(json.dumps(sample, indent=2, allow_nan=False) + "\n")


def contrast(directory):
    rows = {label: checked_power_activity(directory, label) for label in ("idle", "busy")}
    idle, busy = rows["idle"], rows["busy"]
    require_matched_power(idle, busy)
    read_word_ps = busy["window_ps"] / busy["consumed_reads"]
    delta = (busy["dynamic_w"] - idle["dynamic_w"]) * read_word_ps
    leak_delta = (busy["leakage_w"] - idle["leakage_w"]) * read_word_ps
    result = {
        "samples": rows,
        "arm_sha256": {label: sha256((directory / f"{label}-activity.json").read_bytes()).hexdigest()
                        for label in rows},
        "energy_basis": "Per observed read in the measured window. Prefill energy precedes the window.",
        "signed_dynamic_pj_per_word": delta,
        "signed_leakage_delta_pj_per_word": leak_delta,
        "signed_total_delta_pj_per_word": delta + leak_delta,
        "positive_dynamic_increment": delta > 0,
    }
    for method in ("joint_dwell", "joint_edge"):
        ck_adjustment = (busy[f"ck_{method}_internal_w"] - busy["ck_marginal_internal_w"]
                         - idle[f"ck_{method}_internal_w"] + idle["ck_marginal_internal_w"])
        # This is a CK-only sensitivity of the estimator using the same tables.
        # The remaining internal/switching terms are still OpenSTA estimates.
        result[f"ck_{method}_sensitivity_pj_per_word"] = delta + ck_adjustment * read_word_ps
    (directory / "contrast.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        contrast(Path(sys.argv[1]))
    elif sys.argv[1] == "record-instances":
        record_instances(Path(sys.argv[2]), sys.argv[3])
    else:
        directory, label, liberty, route, *settings = sys.argv[1:]
        flop_power(Path(directory), label, Path(liberty), Path(route), *map(int, settings))
