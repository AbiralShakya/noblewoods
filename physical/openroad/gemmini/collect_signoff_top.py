"""Collect a hierarchically signed-off Gemmini mesh top into the macro-route record form.

A hierarchical top is implemented and signed off outside the OpenROAD flow: placement and routing in one tool,
extracted setup and hold timing per boundary, Calibre DRC and hierarchical LVS. This collector reads those
native reports, refuses any record that does not pass every check, and writes the same row form that
compare_macro_route.py writes for macro-routed tops, so both kinds of top land in one table.

Every input is bound by a manifest (see read_manifest) that records, per signoff job, the exact files it read
and wrote with their SHA-256 digests. Each report file given here must match its manifest entry, the DRC and
LVS jobs must have read the same layout, and the constraints, floorplan and every Liberty the timing analysis
loaded must come from the one implementation database.

Report inputs:
  --pe-source        elaborated PE Verilog; its fused multiply-add module sets the MAC pipeline depth
  --mesh-source      elaborated mesh Verilog; its top ports set rows, columns and inputs, and its inter-tile
                     activation registers set the tile latency
  --sdc              the routed design's constraints; the one clock on --clock-port sets the period
  --analysis-views   the timing tool's analysis view report, naming the Liberty files it loaded
  --floorplan        floorplan file with "Head Box:" (die) and "Core Box:" lines, in µm
  --boundary         boundary-summary.tsv: analysis, boundary, negative_endpoints, covered_endpoints, wns_ns
  --seam             seam-summary.tsv: analysis, negative_endpoints, covered_endpoints, dynamic_endpoints,
                     constant_nets, wns_ns
  --seam-constants   seam-constants.tsv: one row per constant seam net
  --baseline         boundary-summary.tsv of an earlier analysis of the same top interface
  --coverage         timing check coverage report; repeat for late and early checks
  --untested         one untested check per line: check type, pin, reason
  --ideal-inputs     every input port bit that the constraints leave without a driver, one per line
  --finite-drive     boundary-summary.tsv of the same top re-timed with a driver on those inputs
  --finite-drive-sdc the constraints of that re-timing
  --drc, --lvs       Calibre DRC summary and LVS report
  --power            activity record (see whole_design_power)
  --test-structure   the top is a circuit characterization test structure, not a product die

A die larger than one reticle field of the shared fabric catalog is refused unless it is declared a test
structure. Such a row characterizes the circuit only: it is not a manufacturable single die and claims no
stitching. Timing with ideal inputs is reported as such; physical input closure is stated only from a passing
finite-drive re-timing. Power is stated as whole-design power only when every net is annotated from the replay
and the input ports are driven; otherwise its scope says what it leaves out.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vlsr.backends import openroad
from vlsr.backends.mesh_assembly import compose
from vlsr.fabric import catalog
from vlsr.floorplan import reticle_dimensions

BOUNDARY_COLUMNS = ["analysis", "boundary", "negative_endpoints", "covered_endpoints", "wns_ns"]
SEAM_COLUMNS = ["analysis", "negative_endpoints", "covered_endpoints", "dynamic_endpoints", "constant_nets", "wns_ns"]
ANALYSES = ("setup", "hold")
# Timing scopes of a top over child macros. Scopes captured at a register or macro data pin are counted by the
# tool's sequential checks; scopes captured at an output port by its external-delay checks. The reset scope is
# the part of the external inputs that reaches the children's reset pins.
CAPTURE_SCOPES = {"external_input", "external_to_register", "register_to_register", "register_to_child",
                  "child_to_register"}
OUTPUT_SCOPES = {"external_output", "register_to_external"}
SUBSET_SCOPES = {"reset_to_child": "external_input"}
BOUNDARIES = CAPTURE_SCOPES | OUTPUT_SCOPES | set(SUBSET_SCOPES)
COVERAGE_CHECKS = {"setup": ("Setup", "ExternalDelay (Late)"), "hold": ("Hold", "ExternalDelay (Early)")}
# A finite driver changes every path launched from an input port.
DRIVEN_SCOPES = {"external_input", "external_to_register", "reset_to_child"}
ACTIVATION_BITS = {"bf16": 16, "int8": 8}
DRIVERS = re.compile(r"^\s*set_(driving_cell|drive)\b(.*)$", re.M)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _count(text, field):
    if not re.fullmatch(r"\d+", text):
        raise ValueError(f"{field}: {text!r} is not a count")
    return int(text)


def _slack(text, field):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{field}: slack {text!r} is not finite")
    return value


def _table(path, columns=None):
    lines = [line.split("\t") for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines or (columns is not None and lines[0] != columns):
        raise ValueError(f"{path}: expected header {columns}")
    if len(lines) < 2 or any(len(line) != len(lines[0]) for line in lines[1:]):
        raise ValueError(f"{path}: empty table or ragged rows")
    return [dict(zip(lines[0], line)) for line in lines[1:]]


def _lines(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def _module(text, name):
    match = re.search(rf"^module {name}\s*\((.*?)^endmodule", text, re.S | re.M)
    if not match:
        raise ValueError(f"no module {name}")
    return match.group(1)


def _top_module(text, path):
    names = re.findall(r"^module (\w+)", text, re.M)
    bodies = {n: _module(text, n) for n in names}
    tops = [n for n in names if not any(re.search(rf"^\s*{n}\s+\w+\s*\(", bodies[m], re.M) for m in names if m != n)]
    if len(tops) != 1:
        raise ValueError(f"{path}: expected one top module, found {tops}")
    return tops[0]


def read_manifest(path):
    """Signoff manifest, written from the cluster's own job records.

    {"database": implementation database, "pinned": {name: digest of a pinned child view},
     "files": {role: [{"path", "sha256"}]},
     "jobs": {"stream": {"database", "layout", "child_layouts"}, "drc": {"layout", "report"},
              "lvs": {"layout", "sources", "report"}, "timing": {"database", "run", "reports"},
              "coverage": [{"source", "reports"}], "finite_drive": {"source", "reports"}}}
    Report roles: sdc, latency_sdc, analysis_views, floorplan, boundary, seam, seam_constants, baseline, coverage,
    untested,
    ideal_inputs, finite_drive, finite_drive_sdc, drc, lvs, pe_source, mesh_source, power. View roles: layout,
    child_layout, lvs_source, liberty, lef, parasitics. "source" is the timing run a coverage or finite-drive job
    copied.
    """
    data = json.loads(Path(path).read_text())
    if data.get("problems"):
        raise ValueError(f"{path}: staging found {'; '.join(data['problems'])}")
    files = {}
    for role, entries in data["files"].items():
        for entry in entries:
            if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) or not PurePosixPath(entry["path"]).is_absolute():
                raise ValueError(f"{path}: {role} entry needs an absolute path and a SHA-256 digest")
        files[role] = {e["path"]: e["sha256"] for e in entries}
        if len(files[role]) != len(entries):
            raise ValueError(f"{path}: duplicate {role} path")
    pinned = data.get("pinned", {})
    if any(not re.fullmatch(r"[0-9a-f]{64}", d) for d in pinned.values()):
        raise ValueError(f"{path}: pinned views need SHA-256 digests")
    return {"database": PurePosixPath(data["database"]), "files": files, "jobs": data["jobs"], "pinned": pinned}


def _under(path, root):
    return PurePosixPath(path).is_relative_to(root)


def bind_inputs(manifest, given):
    """Each given file must equal a distinct manifest entry of its role; returns role → [recorded paths]."""
    bound = {}
    for role, paths in given.items():
        entries = dict(manifest["files"].get(role, {}))
        if len(paths) != len(entries):
            raise ValueError(f"manifest lists {len(entries)} {role} files, {len(paths)} given")
        bound[role] = []
        for local in paths:
            digest = _sha256(local)
            match = [p for p, d in entries.items() if d == digest]
            if not match:
                raise ValueError(f"{local}: does not match any recorded {role} file")
            bound[role].append(match[0])
            entries.pop(match[0])
    return bound


def bind_jobs(manifest, bound):
    """One design throughout: the timing database streamed the layout DRC and LVS read.

    Coverage and finite-drive jobs must have copied the timing run.

    Reports must be the ones their jobs wrote, the constraints, floorplan and Liberty must come from the timing
    database, and every pinned child view must match each recorded file of its name.
    """
    jobs, files, database = manifest["jobs"], manifest["files"], manifest["database"]
    layouts = list(files.get("layout", {}))
    if len(layouts) != 1 or {jobs["drc"]["layout"], jobs["lvs"]["layout"], jobs["stream"]["layout"]} != set(layouts):
        raise ValueError("stream-out, DRC and LVS must share the one recorded layout")
    if PurePosixPath(jobs["stream"]["database"]) != database or PurePosixPath(jobs["timing"]["database"]) != database:
        raise ValueError("the layout was streamed from, or timing ran on, a different database than the record")
    if sorted(jobs["stream"]["child_layouts"]) != sorted(files.get("child_layout", {})):
        raise ValueError("stream-out merged child layouts other than the recorded ones")
    if jobs["drc"]["report"] != bound["drc"][0] or jobs["lvs"]["report"] != bound["lvs"][0]:
        raise ValueError("DRC or LVS report is not the one its job wrote")
    if sorted(jobs["lvs"]["sources"]) != sorted(files.get("lvs_source", {})) or not jobs["lvs"]["sources"]:
        raise ValueError("LVS sources differ from the recorded source netlists")
    run, timing_reports = PurePosixPath(jobs["timing"]["run"]), set(jobs["timing"]["reports"])
    for role in ("analysis_views", "boundary", "seam", "seam_constants"):
        if bound[role][0] not in timing_reports or not _under(bound[role][0], run):
            raise ValueError(f"{role} report was not written by the recorded timing job")
    for role in ("sdc", "latency_sdc", "floorplan"):
        if not _under(bound[role][0], database):
            raise ValueError(f"{role} is not from the implementation database")
    liberty = files.get("liberty", {})
    if not liberty or any(not _under(p, database) for p in liberty):
        raise ValueError("Liberty files must be recorded from the implementation database")
    analyses = [("coverage", job) for job in jobs.get("coverage", [])] + (
        [("finite_drive", jobs["finite_drive"])] if "finite_drive" in jobs else [])
    for kind, job in analyses:
        if PurePosixPath(job["source"]) != run:
            raise ValueError(f"{kind} job copied {job['source']}, not the recorded timing run")
    roles = {"coverage": ("coverage", "untested", "ideal_inputs"),
             "finite_drive": ("finite_drive", "finite_drive_sdc", "drive_scenario")}
    for kind, names in roles.items():
        written = {p for k, job in analyses if k == kind for p in job["reports"]}
        for role in names:
            if any(p not in written for p in bound.get(role, [])):
                raise ValueError(f"{role} was not written by a recorded {kind.replace('_', '-')} job of this run")
    pinned = manifest["pinned"]
    required = ("layout", "child_layout", "lvs_source", "liberty", "lef", "parasitics", "latency_sdc")
    missing = [role for role in required if not files.get(role)]
    if missing or not pinned or not jobs["stream"]["child_layouts"]:
        raise ValueError(f"the record lacks {missing or 'pinned child views or merged child layouts'}")
    for role, need in (("child_layout", all), ("lef", all), ("liberty", any), ("lvs_source", any)):
        if not need(PurePosixPath(p).name in pinned for p in files[role]):
            raise ValueError(f"{role} views are not pinned child views")
    named = {}
    for role in ("liberty", "lvs_source", "lef", "child_layout"):
        for path, digest in files.get(role, {}).items():
            named.setdefault(PurePosixPath(path).name, []).append(digest)
    wrong = sorted(n for n, d in pinned.items() if not named.get(n) or any(x != d for x in named[n]))
    if wrong:
        raise ValueError(f"child views {wrong} are missing or differ from their pinned digests")
    return {"layout": layouts[0], "lvs_sources": sorted(jobs["lvs"]["sources"]), "liberty": liberty,
            "pinned": sorted(pinned)}


def elaborated_geometry(fmt, pe_source, mesh_source):
    """MAC stages, tile latency, rows, columns and input port bits read from the elaborated sources."""
    pe = Path(pe_source).read_text()
    pipes = set(re.findall(r"^module MulAddRecFNPipe_l(\d)_", pe, re.M))
    if fmt == "int8":
        stages = 0
    elif len(pipes) == 1:
        stages = int(pipes.pop())
    elif not pipes and re.search(r"^module MulAddRecFN_", pe, re.M):
        stages = 0
    else:
        raise ValueError(f"{pe_source}: no single fused multiply-add module")
    mesh = Path(mesh_source).read_text()
    top = _top_module(mesh, mesh_source)
    body = _module(mesh, top)
    rows = len(set(re.findall(r"\bio_in_a_(\d+)_", body)))
    columns = len(set(re.findall(r"\bio_in_b_(\d+)_", body)))
    inputs = []
    for high, low, name in re.findall(r"^\s*input\s+(?:\[(\d+):(\d+)\]\s+)?(\w+)\s*;", body, re.M):
        inputs += [f"{name}[{i}]" for i in range(int(low), int(high) + 1)] if high else [name]
    tile = re.compile(r"^\s*Tile\s+\w+\s*\(", re.M)
    holders = [m for m in re.findall(r"^module (\w+)", mesh, re.M) if tile.search(_module(mesh, m))]
    if len(holders) != 1:
        raise ValueError(f"{mesh_source}: tiles must be instantiated in exactly one module")
    holder = _module(mesh, holders[0])
    tiles = len(tile.findall(holder))
    bits = ACTIVATION_BITS[fmt]
    activation_regs = len(re.findall(rf"^\s*reg \[{bits - 1}:0\] r_\w*bits;", holder, re.M))
    if not rows or not columns or not inputs or not tiles or activation_regs < tiles or activation_regs % tiles:
        raise ValueError(f"{mesh_source}: {rows}×{columns} ports, {activation_regs} activation registers over "
                         f"{tiles} tiles")
    return {"rows": rows, "columns": columns, "mac_pipeline_stages": stages,
            "tile_latency": activation_regs // tiles - 1, "tiles_per_block": tiles, "block_module": holders[0],
            "pe_module": _top_module(pe, pe_source), "top_module": top, "input_bits": inputs}


def clock_period_ps(sdc, port):
    """Period of the one clock defined on ``port`` in the constraints."""
    periods = []
    for clock in re.findall(r"^\s*create_clock\s+(.*)$", Path(sdc).read_text(), re.M):
        if re.search(rf"get_ports\s+\{{?{re.escape(port)}\}}?\s*\]", clock):
            match = re.search(r"-period\s+([0-9.eE+-]+)", clock)
            periods.append(float(match.group(1)) * 1000 if match else float("nan"))
    if len(periods) != 1 or not math.isfinite(periods[0]) or periods[0] <= 0:
        raise ValueError(f"{sdc}: expected one clock with a positive period on port {port}, found {periods}")
    return periods[0]


EDGES = {(t, m) for t in ("rise", "fall") for m in ("min", "max")}


def _drivers(sdc, inputs, clocks):
    """Input bit → transition and analysis edges given a driver. Only exact ports, [all_inputs] or -no_clocks."""
    driven = {}
    for kind, command in DRIVERS.findall(Path(sdc).read_text()):
        if re.search(r"[*?]|remove_from_collection|-exclude|-filter|\bfilter_collection", command):
            raise ValueError(f"{sdc}: ambiguous driver target in {command.strip()!r}")
        words = command.split()
        if kind == "drive":
            values = [w for w in words if w not in ("-rise", "-fall", "-min", "-max")]
            try:
                resistance = float(values[0])
            except (IndexError, ValueError):
                raise ValueError(f"{sdc}: set_drive needs a resistance: {command.strip()!r}") from None
            if not math.isfinite(resistance) or resistance <= 0:
                raise ValueError(f"{sdc}: a zero drive resistance is an ideal source: {command.strip()!r}")
        elif not re.search(r"-(?:lib_)?cell\s+\S", command):
            raise ValueError(f"{sdc}: set_driving_cell needs a library cell: {command.strip()!r}")
        edges = {(t, m) for t in ([w[1:] for w in words if w in ("-rise", "-fall")] or ["rise", "fall"])
                 for m in ([w[1:] for w in words if w in ("-min", "-max")] or ["min", "max"])}
        if "[all_inputs -no_clocks]" in command:
            hit = set(inputs) - clocks
        elif "[all_inputs]" in command:
            hit = set(inputs)
        else:
            targets = re.findall(r"\[get_ports\s+(?:\{([^}]*)\}|(\S+?))\s*\]", command)
            if not targets:
                raise ValueError(f"{sdc}: driver without a port target: {command.strip()!r}")
            hit = set()
            for target in targets:
                for name in (target[0] or target[1]).split():
                    bits = {b for b in inputs if b == name or b.split("[")[0] == name}
                    if not bits:
                        raise ValueError(f"{sdc}: driver names {name}, which is not an input port")
                    hit |= bits
        for bit in hit:
            driven.setdefault(bit, set()).update(edges)
    return driven


def driven_inputs(sdc, inputs):
    """Input bits the constraints drive on every edge, the bits driven on only some, and the clock ports."""
    clocks = {port for port in inputs if re.search(rf"create_clock\s.*get_ports\s+\{{?{re.escape(port)}\}}?\s*\]",
                                                   Path(sdc).read_text())}
    edges = _drivers(sdc, inputs, clocks)
    return {b for b, e in edges.items() if e == EDGES}, clocks, {b for b, e in edges.items() if e != EDGES}


def drive_assertions(sdc):
    """The distinct driver assertions, without their transition and analysis flags or port targets."""
    found = set()
    for kind, command in DRIVERS.findall(Path(sdc).read_text()):
        words = [w for w in command.split("[", 1)[0].split() if w not in ("-rise", "-fall", "-min", "-max")]
        found.add(" ".join([f"set_{kind}", *words]))
    return sorted(found)


def input_delays_ns(sdc):
    """Distinct input arrival times the constraints assert at input ports, in ns."""
    return sorted({float(v) for v in re.findall(r"^\s*set_input_delay\s+(?:-\S+\s+)*?([0-9.]+)\s", Path(sdc).read_text(),
                                                   re.M)})


def _constraints_without_drivers(*sdcs):
    """Each file's commands other than input drivers, in order, without comments or spacing differences."""
    out = []
    for sdc in sdcs:
        lines = []
        for line in Path(sdc).read_text().splitlines():
            line = " ".join(line.split())
            if line and not line.startswith("#") and not DRIVERS.match(line):
                lines.append(line)
        out.append(lines)
    return out


def _subsequence(part, whole):
    it = iter(whole)
    return all(line in it for line in part)


def liberty_loaded(analysis_views, liberty):
    """Every Liberty the timing analysis loaded must be a recorded file, by its full path."""
    loaded = set(re.findall(r"(/\S+\.lib)\b", Path(analysis_views).read_text()))
    missing = sorted(loaded - set(liberty))
    if not loaded or missing:
        raise ValueError(f"{analysis_views}: timing loaded unrecorded Liberty {missing or 'none found'}")
    return sorted(PurePosixPath(p).name for p in loaded)


def _scopes(path, field):
    """Setup and hold rows of a boundary table, each scope once, counts and slacks checked."""
    scopes, failures = {a: {} for a in ANALYSES}, []
    for row in _table(path, BOUNDARY_COLUMNS):
        analysis, name = row["analysis"], row["boundary"]
        if analysis not in ANALYSES or name not in BOUNDARIES:
            raise ValueError(f"{path}: unknown scope {analysis} {name}")
        if name in scopes[analysis]:
            raise ValueError(f"{path}: duplicate scope {analysis} {name}")
        negative = _count(row["negative_endpoints"], f"{field} {analysis} {name}")
        covered = _count(row["covered_endpoints"], f"{field} {analysis} {name}")
        wns = _slack(row["wns_ns"], f"{field} {analysis} {name}")
        if covered <= 0 or negative > covered:
            raise ValueError(f"{path}: {analysis} {name}: {negative} negative of {covered} covered endpoints")
        if negative or wns < 0:
            failures.append(f"{field} {analysis} {name}: {negative} negative endpoints, WNS {wns:+.3f} ns")
        scopes[analysis][name] = {"covered_endpoints": covered, "wns_ns": wns}
    if set(scopes["setup"]) != set(scopes["hold"]):
        raise ValueError(f"{path}: setup and hold cover different scopes "
                         f"{sorted(set(scopes['setup']) ^ set(scopes['hold']))}")
    for name, setup in scopes["setup"].items():
        if setup["covered_endpoints"] != scopes["hold"][name]["covered_endpoints"]:
            raise ValueError(f"{path}: {name}: setup and hold cover different endpoint counts")
        parent = SUBSET_SCOPES.get(name)
        if parent and setup["covered_endpoints"] > scopes["setup"].get(parent, {}).get("covered_endpoints", 0):
            raise ValueError(f"{path}: {name} endpoints must be part of {parent}")
    return scopes, failures


def boundary_timing(boundary, seam, seam_constants, baseline):
    """Worst setup and hold slack over every boundary and the sibling seam, matched to the baseline interface."""
    scopes, failures = _scopes(boundary, "boundary")
    reference, _ = _scopes(baseline, "baseline")
    counts = {a: {n: s["covered_endpoints"] for n, s in scopes[a].items()} for a in ANALYSES}
    if counts != {a: {n: s["covered_endpoints"] for n, s in reference[a].items()} for a in ANALYSES}:
        raise ValueError(f"{boundary}: scopes or endpoint counts differ from the baseline interface")
    seam_rows = _table(seam, SEAM_COLUMNS)
    if sorted(r["analysis"] for r in seam_rows) != sorted(ANALYSES):
        raise ValueError(f"{seam}: needs exactly one setup and one hold row")
    constants = set()
    for row in seam_rows:
        field = f"seam {row['analysis']}"
        negative, covered = _count(row["negative_endpoints"], field), _count(row["covered_endpoints"], field)
        dynamic, wns = _count(row["dynamic_endpoints"], field), _slack(row["wns_ns"], field)
        constants.add(_count(row["constant_nets"], field))
        if covered <= 0 or covered != dynamic:
            failures.append(f"{field}: {covered} covered of {dynamic} dynamic endpoints")
        if negative or wns < 0:
            failures.append(f"{field}: {negative} negative endpoints, WNS {wns:+.3f} ns")
        scopes[row["analysis"]]["seam"] = {"covered_endpoints": covered, "wns_ns": wns}
    if scopes["setup"]["seam"]["covered_endpoints"] != scopes["hold"]["seam"]["covered_endpoints"]:
        raise ValueError(f"{seam}: setup and hold cover different seam endpoint counts")
    listed = len(_table(seam_constants))
    if constants != {listed}:
        raise ValueError(f"{seam_constants}: {listed} constant seam nets listed, summary says {sorted(constants)}")
    if failures:
        raise ValueError("timing fails signoff: " + "; ".join(failures))
    worst = {a: min(s["wns_ns"] for s in scopes[a].values()) for a in ANALYSES}
    return {"setup_slack_ns": worst["setup"], "hold_slack_ns": worst["hold"], "scopes": scopes,
            "seam_constant_nets": listed}


def timing_coverage(reports, untested, scopes):
    """Merged coverage tables. Tested checks must equal the scopes' endpoints; every untested check itemized."""
    found = {}
    for report in reports:
        for line in Path(report).read_text().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) != 5 or not re.fullmatch(r"\d+", cells[1]):
                continue
            counts = []
            for cell in cells[1:]:
                match = re.fullmatch(r"(\d+)(?:\s*\(\d+%\))?", cell)
                if not match:
                    raise ValueError(f"{report}: unreadable count {cell!r}")
                counts.append(int(match.group(1)))
            total, met, violated, untested_count = counts
            row = {"checks": total, "met": met, "violated": violated, "untested": untested_count}
            if met + violated + untested_count != total or found.get(cells[0], row) != row:
                raise ValueError(f"{report}: {cells[0]} counts do not add up or disagree between reports")
            found[cells[0]] = row
    for analysis, (sequential, external) in COVERAGE_CHECKS.items():
        expect = {sequential: sum(scopes[analysis][n]["covered_endpoints"] for n in scopes[analysis]
                                  if n in CAPTURE_SCOPES or n == "seam"),
                  external: sum(scopes[analysis][n]["covered_endpoints"] for n in scopes[analysis]
                                if n in OUTPUT_SCOPES)}
        for check, endpoints in expect.items():
            tested = found[check]["met"] + found[check]["violated"] if check in found else 0
            if tested != endpoints:
                raise ValueError(f"coverage: {tested} tested {check} checks, the {analysis} scopes cover "
                                 f"{endpoints} endpoints")
    violated = {k: v["violated"] for k, v in found.items() if v["violated"]}
    if violated:
        raise ValueError(f"coverage: violated checks {violated}")
    listed, reasons = {}, {}
    types = sorted(found, key=len, reverse=True)
    for line in _lines(untested) if untested is not None else []:
        check = next((t for t in types if line.startswith(t + " ")), None)
        rest = line[len(check):].split(None, 1) if check else []
        if len(rest) != 2:
            raise ValueError(f"{untested}: {line!r} needs a check type, a pin and a reason")
        key = (check, rest[0])
        if key in listed:
            raise ValueError(f"{untested}: duplicate {check} {rest[0]}")
        listed[key] = rest[1]
        reasons[f"{check}: {rest[1]}"] = reasons.get(f"{check}: {rest[1]}", 0) + 1
    for check, row in found.items():
        itemized = sum(1 for c, _ in listed if c == check)
        if itemized != row["untested"]:
            raise ValueError(f"coverage: {row['untested']} untested {check} checks, {itemized} itemized")
    return {"checks": found, "untested_reasons": reasons}


def drive_scenarios(paths, scopes, recorded):
    """Every re-timed input-source scenario of the finite-drive job, reported as measured, passing or not.

    Scenario names come from the file names the job wrote (finite-drive-<scenario>.tsv)."""
    found = {}
    for path, written in zip(paths, recorded):
        name = PurePosixPath(written).stem.removeprefix("finite-drive-")
        retimed, failures = _scopes(path, "scenario")
        for analysis in ANALYSES:
            for scope, values in retimed[analysis].items():
                if values["covered_endpoints"] != scopes[analysis][scope]["covered_endpoints"]:
                    raise ValueError(f"{path}: {analysis} {scope} covers different endpoints than the main analysis")
        kind = ("ideal reference" if name == "ideal" else "driving cell" if name.startswith("drv_")
                else "input transition" if name.startswith("slew_") else "other source")
        found[name] = {"kind": kind, "setup_wns_ns": min(v["wns_ns"] for v in retimed["setup"].values()),
                       "hold_wns_ns": min(v["wns_ns"] for v in retimed["hold"].values()),
                       "scopes": sorted(retimed["setup"]), "passes": not failures}
    return found


def input_drive(sdc, latency, ideal_inputs, inputs, scopes, finite_drive=None, finite_sdc=None):
    """Input bits left without a driver, checked against the elaboration, and their finite-drive re-timing.

    The finite-drive constraints, apart from driver commands, must be exactly the routed mode constraints and the
    analysis view's clock latency, each in its own order. They must drive every ideal data and reset input on
    rise and fall for min and max analysis. Clock ports keep the ideal source that starts the propagated tree.
    """
    driven, clocks, partial = driven_inputs(sdc, inputs)
    undriven = sorted(set(inputs) - driven)
    ideal = _lines(ideal_inputs)
    if partial or len(set(ideal)) != len(ideal) or sorted(ideal) != undriven:
        raise ValueError(f"{ideal_inputs}: lists {len(ideal)} ports; the constraints leave {len(undriven)} input "
                         f"bits without a driver ({len(partial)} driven on only some edges)")
    data = sorted(set(ideal) - clocks)
    result = {"ideal_input_bits": len(ideal), "ideal_clock_ports": sorted(set(ideal) & clocks),
              "input_delay_ns": input_delays_ns(sdc)}
    if not data:
        result["closure"] = "Every data and reset input is timed with its driver."
        return result
    if finite_drive is None or finite_sdc is None:
        result["closure"] = (f"{len(data)} data and reset input bits are timed with ideal sources. This is not a "
                             "physical input closure: no finite-drive timing is recorded.")
        return result
    mode, view, retimed_sdc = _constraints_without_drivers(sdc, latency, finite_sdc)
    if (sorted(retimed_sdc) != sorted(mode + view) or not _subsequence(mode, retimed_sdc)
            or not _subsequence(view, retimed_sdc)):
        raise ValueError(f"{finite_sdc}: constraints other than input drivers are not the routed mode and view "
                         "constraints")
    finite_driven, _, finite_partial = driven_inputs(finite_sdc, inputs)
    if set(data) & finite_partial:
        raise ValueError(f"{finite_sdc}: {len(set(data) & finite_partial)} inputs are driven on only some edges")
    still = set(data) - finite_driven
    if still:
        raise ValueError(f"{finite_sdc}: {len(still)} ideal inputs still undriven")
    retimed, failures = _scopes(finite_drive, "finite-drive")
    needed = DRIVEN_SCOPES & set(scopes["setup"])
    if not needed <= set(retimed["setup"]):
        raise ValueError(f"{finite_drive}: finite-drive timing misses {sorted(needed - set(retimed['setup']))}")
    for analysis in ANALYSES:
        for name in needed:
            if retimed[analysis][name]["covered_endpoints"] != scopes[analysis][name]["covered_endpoints"]:
                raise ValueError(f"{finite_drive}: {analysis} {name} covers different endpoints than the main "
                                 "analysis")
    if failures:
        raise ValueError("finite-drive timing fails: " + "; ".join(failures))
    result["finite_drive"] = {a: {n: retimed[a][n] for n in sorted(needed)} for a in ANALYSES}
    result["finite_drivers"] = drive_assertions(finite_sdc)
    kept = sorted(clocks & set(ideal))
    clock_note = (f" The clock port{'s' if len(kept) > 1 else ''} {', '.join(kept)} "
                  f"keep{'' if len(kept) > 1 else 's'} an ideal source at the start of the propagated tree."
                  if kept else "")
    result["closure"] = (f"{len(data)} data and reset input bits are ideal in the main analysis and re-timed with "
                         f"{'; '.join(result['finite_drivers'])} on {', '.join(sorted(needed))}, with non-negative "
                         f"slack on those paths.{clock_note}")
    return result


def calibre_drc(summary, top):
    """Every executed rule check, antenna rules among them, must report zero results on the top cell."""
    text = Path(summary).read_text()
    cell = re.search(r"^Layout Primary Cell:\s+(\S+)", text, re.M)
    if not cell or cell.group(1) != top:
        raise ValueError(f"{summary}: DRC ran on {cell.group(1) if cell else 'no'} top cell, not {top}")
    total = re.search(r"TOTAL DRC Results Generated:\s+(\d+)\s+\((\d+)\)", text)
    checks = re.search(r"TOTAL DRC RuleChecks Executed:\s+(\d+)", text)
    if not total or not checks:
        raise ValueError(f"{summary}: no DRC totals")
    rules = re.findall(r"^RULECHECK (\S+) \.+ TOTAL Result Count = (\d+) \((\d+)\)", text, re.M)
    names = [name for name, _, _ in rules]
    if not rules or len(rules) != int(checks.group(1)) or len(set(names)) != len(names):
        raise ValueError(f"{summary}: {len(rules)} distinct rule checks listed, {checks.group(1)} executed")
    antenna = sum(name.startswith("Antenna") for name in names)
    if not antenna:
        raise ValueError(f"{summary}: no antenna rule checks executed")
    failing = {name: int(count) for name, count, flat in rules if int(count) or int(flat)}
    results, expanded = map(int, total.groups())
    if results or expanded or failing:
        raise ValueError(f"{summary}: {results} DRC results ({expanded} expanded) {failing}")
    return {"rule_checks": len(rules), "antenna_checks": antenna, "results": 0}


def calibre_lvs(report, pe_module, block_module, top_module):
    """Hierarchy levels as LVS compared them, bottom to top. Each must be CORRECT and bind to the elaboration."""
    text = Path(report).read_text()
    names = {side: re.search(rf"^{side} NAME:\s+\S+\s+\('(\S+)'\)", text, re.M) for side in ("LAYOUT", "SOURCE")}
    if any(not m or m.group(1) != top_module for m in names.values()):
        raise ValueError(f"{report}: LVS did not compare the {top_module} top")
    overall = re.search(r"OVERALL COMPARISON RESULTS\s+.*?#\s+(CORRECT|INCORRECT|NOT COMPARED)\s+#", text, re.S)
    if not overall or overall.group(1) != "CORRECT":
        raise ValueError(f"{report}: overall comparison is not CORRECT")
    cells = re.findall(r"^\s+(CORRECT|INCORRECT|NOT COMPARED)\s+(\S+)\s+(\S+)\s*$", text, re.M)
    wrong = [(layout, verdict) for verdict, layout, source in cells if verdict != "CORRECT" or layout != source]
    order = [layout for _, layout, _ in cells]
    if not cells or wrong or len(set(order)) != len(order):
        raise ValueError(f"{report}: cells not compared CORRECT against the same source cell: {wrong}")
    if order[0] != pe_module or order[-1] != top_module or block_module not in order:
        raise ValueError(f"{report}: hierarchy {order} does not run from {pe_module} through {block_module} "
                         f"to {top_module}")
    return {"cells_correct": order}


def die_and_core(floorplan, test_structure=False):
    """Die and core rectangles in mm. A product die must fit one reticle field of the shared fabric catalog."""
    text = Path(floorplan).read_text()
    boxes = {}
    for name in ("Head", "Core"):
        match = re.search(rf"^{name} Box:\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", text, re.M)
        if not match:
            raise ValueError(f"{floorplan}: no {name} Box")
        x0, y0, x1, y1 = map(float, match.groups())
        if not all(map(math.isfinite, (x0, y0, x1, y1))) or x1 <= x0 or y1 <= y0:
            raise ValueError(f"{floorplan}: empty {name} Box")
        boxes[name] = ((x1 - x0) / 1000, (y1 - y0) / 1000)
    (die_w, die_h), (core_w, core_h) = boxes["Head"], boxes["Core"]
    if core_w > die_w or core_h > die_h:
        raise ValueError(f"{floorplan}: core larger than die")
    field_w, field_h = reticle_dimensions(catalog()["layout"])
    fits = min(die_w, die_h) <= field_w and max(die_w, die_h) <= field_h
    if not fits and not test_structure:
        raise ValueError(f"{floorplan}: {die_w:g} × {die_h:g} mm die exceeds the {field_w:g} × {field_h:g} mm "
                         "reticle field")
    return {"die_mm": [die_w, die_h], "core_mm": [core_w, core_h], "core_area_mm2": core_w * core_h,
            "fits_reticle_field": fits, "reticle_field_mm": [field_w, field_h]}


def _watts(value, field, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value <= 0):
        raise ValueError(f"{field}: {value!r} is not a finite {'positive' if positive else 'non-negative'} power")
    return float(value)


def whole_design_power(record, period_ps, matched, recorded):
    """Power with and without the top input-port nets over clean captured-operand windows.

    The record holds:
      views_sha256   name → digest of exactly the matched views: every Liberty the top timing loaded and the
                     checked layout
      inputs_sha256  name → digest of every other file the replay and power analysis read; any name that is also
                     a recorded signoff file (the top parasitics, the LVS source netlist) must carry its digest,
                     and the top parasitics must be among them
      activity       {"annotated_nets", "total_nets"}
      input_ports    "driven": the top input-port nets are charged from their extracted capacitance
      limitations    what the model leaves out, one entry each
      real           windows: period_ps, mismatches, outputs_checked, power_w.total.total_w (input-port nets
                     included), power_w.core.total_w (without them) and power_w.input_port_nets_w (the difference)
    """
    data = json.loads(Path(record).read_text())
    expect = {PurePosixPath(p).name: d for p, d in matched.items()}
    if data["views_sha256"] != expect:
        raise ValueError(f"{record}: matched views {sorted(data['views_sha256'])} are not exactly the checked "
                         f"views {sorted(expect)} with their digests")
    inputs = data["inputs_sha256"]
    if any(name in expect or not re.fullmatch(r"[0-9a-f]{64}", str(d)) for name, d in inputs.items()):
        raise ValueError(f"{record}: each input view needs its own name and a digest")
    known = {}
    for role, entries in recorded.items():
        for path, digest in entries.items():
            known.setdefault(PurePosixPath(path).name, set()).add(digest)
    clash = sorted(n for n, d in inputs.items() if n in known and d not in known[n])
    if clash:
        raise ValueError(f"{record}: input views {clash} differ from the recorded signoff files")
    missing = sorted(PurePosixPath(p).name for p in recorded.get("parasitics", {})
                     if inputs.get(PurePosixPath(p).name) != recorded["parasitics"][p])
    if missing:
        raise ValueError(f"{record}: power did not read the recorded top parasitics {missing}")
    annotated, nets = data["activity"]["annotated_nets"], data["activity"]["total_nets"]
    if type(annotated) is not int or type(nets) is not int or not 0 < annotated <= nets:
        raise ValueError(f"{record}: annotated nets must be a positive count no larger than the net count")
    if data["input_ports"] not in ("driven", "ideal"):
        raise ValueError(f"{record}: input_ports must say whether the input-port nets are charged")
    if not isinstance(data["limitations"], list) or not data["limitations"] or not all(
            isinstance(item, str) and item.strip() for item in data["limitations"]):
        raise ValueError(f"{record}: list the modeled limitations")
    windows = data["real"]
    if not windows:
        raise ValueError(f"{record}: no captured-operand windows")
    totals, cores, ports = [], [], []
    for k, w in enumerate(windows):
        field = f"{record} window {k}"
        if w["mismatches"] != 0 or type(w["outputs_checked"]) is not int or w["outputs_checked"] <= 0:
            raise ValueError(f"{field}: activity lacks clean captured-operand windows")
        if "pe_replay" in w and (w["pe_replay"]["mismatches"] != 0 or w["pe_replay"]["samples"] <= 0):
            raise ValueError(f"{field}: the PE replay has mismatches or no samples")
        if w["period_ps"] != period_ps:
            raise ValueError(f"{field}: not at the {period_ps:g} ps constrained period")
        total = _watts(w["power_w"]["total"]["total_w"], f"{field} total", positive=True)
        core = _watts(w["power_w"]["core"]["total_w"], f"{field} core", positive=True)
        port = _watts(w["power_w"]["input_port_nets_w"], f"{field} input-port nets")
        if not math.isclose(total, core + port, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(f"{field}: total {total} W is not core {core} W + input-port nets {port} W")
        if data["input_ports"] == "ideal" and port:
            raise ValueError(f"{field}: ideal input ports cannot carry input-port net power")
        totals.append(total)
        cores.append(core)
        ports.append(port)
    gaps = [f"{nets - annotated} of {nets} nets not annotated from the replay"] if annotated < nets else []
    if data["input_ports"] == "ideal":
        gaps.append("input-port nets driven by ideal sources, their switching charge left out")
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    return {"total_w": mean(totals), "core_w": mean(cores), "input_port_nets_w": mean(ports),
            "complete": not gaps, "gaps": gaps, "limitations": data["limitations"], "inputs": inputs,
            "annotated_nets": annotated, "total_nets": nets, "windows": len(windows)}


def collect(args):
    fmt = args.format
    manifest = read_manifest(args.manifest)
    given = {role.replace("-", "_"): [getattr(args, role.replace("-", "_"))] for role in (
        "pe-source", "mesh-source", "sdc", "latency-sdc", "analysis-views", "floorplan", "boundary", "seam",
        "seam-constants", "baseline", "ideal-inputs", "drc", "lvs")}
    given["coverage"] = list(args.coverage)
    for role in ("untested", "finite_drive", "finite_drive_sdc", "power"):
        if getattr(args, role):
            given[role] = [getattr(args, role)]
    if args.drive_scenario:
        given["drive_scenario"] = list(args.drive_scenario)
    bound = bind_inputs(manifest, given)
    rtl = elaborated_geometry(fmt, args.pe_source, args.mesh_source)
    views = bind_jobs(manifest, bound)
    rows, cols = rtl["rows"], rtl["columns"]
    period_ps = clock_period_ps(args.sdc, args.clock_port)
    loaded = liberty_loaded(args.analysis_views, views["liberty"])
    timing = boundary_timing(args.boundary, args.seam, args.seam_constants, args.baseline)
    drive = input_drive(args.sdc, args.latency_sdc, args.ideal_inputs, rtl["input_bits"], timing["scopes"],
                        args.finite_drive, args.finite_drive_sdc)
    if args.drive_scenario:
        drive["scenarios"] = drive_scenarios(args.drive_scenario, timing["scopes"], bound["drive_scenario"])
        drive["scenarios_scope"] = ("Re-timed input paths only, for each source the finite-drive job ran. The ideal "
                                    "entry is the signoff analysis's own ideal-source reference, not a driver. Only the "
                                    "recorded finite driver is the closure; other entries are measured sensitivity "
                                    "and pass only where marked.")
    coverage = timing_coverage(args.coverage, args.untested, timing["scopes"])
    drc = calibre_drc(args.drc, rtl["top_module"])
    lvs = calibre_lvs(args.lvs, rtl["pe_module"], rtl["block_module"], rtl["top_module"])
    geometry = die_and_core(args.floorplan, args.test_structure)
    routed = {"core_area_mm2": geometry["core_area_mm2"], "period_ps": period_ps,
              "setup_slack_ns": timing["setup_slack_ns"], "hold_slack_ns": timing["hold_slack_ns"]}
    matched = {**views["liberty"], views["layout"]: manifest["files"]["layout"][views["layout"]]}
    power = whole_design_power(args.power, period_ps, matched, manifest["files"]) if args.power else None
    limits = (" Model limitations: " + " ".join(power["limitations"])) if power else ""
    if power and power["complete"]:
        routed["active_power_w"] = power["total_w"]
        routed["core_power_w"] = power["core_w"]
        routed["input_port_nets_w"] = power["input_port_nets_w"]
        power_scope = ("Whole mesh at the constrained period, every net annotated from captured-operand replay, "
                       "including the top input-port nets charged from their extracted capacitance; the core "
                       "figure leaves those nets out." + limits)
    elif power:
        routed["partial_power_w"] = power["total_w"]
        routed["partial_core_power_w"] = power["core_w"]
        power_scope = "Partial, not a whole-design power: " + "; ".join(power["gaps"]) + "." + limits
    else:
        power_scope = "Not measured: the record carries no routed power analysis."
    row = {
        "format": fmt, "mesh": [rows, cols], "tile_latency": rtl["tile_latency"],
        "mac_pipeline_stages": rtl["mac_pipeline_stages"], "implementation": "hierarchical",
        "structure": ("circuit characterization test structure: not a manufacturable single die, no stitching "
                      "validated" if args.test_structure else "die"),
        "hierarchy": lvs["cells_correct"], "die_mm": geometry["die_mm"], "core_mm": geometry["core_mm"],
        "fits_reticle_field": geometry["fits_reticle_field"], "reticle_field_mm": geometry["reticle_field_mm"],
        "routed": routed, "timing_scopes": timing["scopes"], "seam_constant_nets": timing["seam_constant_nets"],
        "input_drive": drive, "timing_coverage": coverage, "drc": drc, "lvs": lvs, "timing_liberty": loaded,
        "power_scope": power_scope, "pinned_child_views": views["pinned"],
        "views_sha256": {PurePosixPath(p).name: d for role in ("layout", "lvs_source", "liberty", "parasitics", "lef",
                                                                   "child_layout")
                         for p, d in manifest["files"].get(role, {}).items()},
    }
    if power:
        row["activity"] = {k: power[k] for k in ("annotated_nets", "total_nets", "windows", "limitations")}
        row["power_inputs_sha256"] = power["inputs"]
    blocks = [b for b in openroad.block_library()["blocks"]
              if (b["format"], b["tile_latency"], b["mac_pipeline_stages"])
              == (fmt, rtl["tile_latency"], rtl["mac_pipeline_stages"])
              and rows % b["rows"] == 0 and cols % b["columns"] == 0]
    if len(blocks) == 1:
        array = compose(blocks[0], rows, cols)
        composed = {"core_area_mm2": array["area_mm2"], "period_ps": 1000 / array["fmax_ghz"]}
        if "core_power_w" in routed:
            composed["core_power_w"] = array["leakage_w"] + 1e-3 * (1000 / period_ps) * (
                array["idle_pj_per_cycle"] + rows * cols * array["energy_pj_per_mac"])
        row["block"] = [blocks[0]["rows"], blocks[0]["columns"]]
        reasons = {
            "core_area_mm2": ("The composed figure assumes the library block's compact grid and routing channels; "
                              "the hierarchical floorplan sets its own arrangement, rims and seams."),
            "period_ps": ("The composed figure is a minimum-period estimate; the routed figure is the constrained "
                          "period the signoff checked, not a minimum."),
            "core_power_w": ("The composed figure prices the library block's characterized activity; the routed "
                             "figure is a separate implementation's own replayed activity."),
        }
        row["composed_comparison"] = {
            q: {"composed": composed[q], "routed": routed[q], "use": "descriptive only", "reason": reasons[q]}
            for q in composed}
        row["composed_scope"] = ("Library block composition beside a hierarchically implemented top. The figures "
                                 "are raw values for description, not an error measurement of the composed model.")
    row["sources_sha256"] = {f"{role}:{PurePosixPath(p).name}": manifest["files"][role][p]
                             for role, paths in bound.items() for p in paths}
    return row


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", choices=sorted(openroad.FORMATS), required=True)
    p.add_argument("--clock-port", default="clock")
    for name in ("manifest", "pe-source", "mesh-source", "sdc", "latency-sdc", "analysis-views", "floorplan",
                 "boundary", "seam",
                 "seam-constants", "baseline", "ideal-inputs", "drc", "lvs"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--coverage", type=Path, action="append", required=True)
    for name in ("untested", "finite-drive", "finite-drive-sdc", "power"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--drive-scenario", type=Path, action="append", default=[],
                   help="finite-drive-<scenario>.tsv of every source the finite-drive job re-timed")
    p.add_argument("--test-structure", action="store_true")
    return p


if __name__ == "__main__":
    cli = parser()
    arguments = cli.parse_args()
    try:
        print(json.dumps(collect(arguments), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        cli.error(f"{type(error).__name__}: {error}")
