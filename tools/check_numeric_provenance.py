"""Fail builds when a distributed numeric site lacks applicable evidence."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import operator
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from zipfile import is_zipfile

if __package__:
    from . import provenance_sites
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import provenance_sites

LEDGER = "tools/numeric_provenance.json"
TRUST = "tools/numeric_provenance_evidence.json"
RECORD_CLASSES = {"standard", "derived", "product_baseline", "published_derivation", "observation", "explicit_design",
                  "structural", "test_only"}
STANDARD_ORIGINS = {
    "BIPM": {"bipm.org", "www.bipm.org"},
    "IEEE": {"standards.ieee.org", "ieeexplore.ieee.org"},
    "ISO": {"iso.org", "www.iso.org"},
    "JEDEC": {"jedec.org", "www.jedec.org"},
    "OIF": {"oiforum.com", "www.oiforum.com"},
    "PCI-SIG": {"pcisig.com", "www.pcisig.com"},
}
PRECISE_LOCATOR = re.compile(r"^(?:§\s*|(?:clause|section|table|equation|figure)\s+)\S", re.IGNORECASE)
HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
WHEEL_DATA = PurePosixPath("noblewoods/_data")
ROUTED_CAPTURES = {
    "data/openroad/nangate45_fpnew_characterization.json": ("banks", "fpnew_bank"),
    "data/openroad/nangate45_characterization.json": ("formats", "systolic"),
    "data/openroad/nangate45_gemmini_characterization.json": ("meshes", "Mesh"),
}
ROUTED_METRICS = {
    "core_area_um2": ("area_um2", "core"),
    "cell_area_um2": ("area_um2", "std_cells"),
    "certified_period_ps": ("certified_period_ps",),
    "setup_slack_ns": ("certified_setup_slack_ns",),
    "hold_slack_ns": ("certified_hold_slack_ns",),
}

POINTER_PART = re.compile(r"~[01]")
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class EvidenceError(ValueError):
    """A provenance claim cannot be reconciled with its evidence."""


def _require(condition, message):
    if not condition:
        raise EvidenceError(message)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=provenance_sites.reject_json_constant)


def _relative(root, name):
    location = PurePosixPath(name)
    _require(not location.is_absolute() and ".." not in location.parts, f"unsafe evidence path {name!r}")
    path = root.joinpath(*location.parts)
    _require(path.resolve().is_relative_to(root), f"evidence leaves the build tree: {name}")
    return path


def _verify_content(root, pin):
    name, digest = pin["path"], pin["sha256"]
    _require(bool(HEX_DIGEST.fullmatch(digest)), f"{name}: invalid SHA-256")
    raw = _relative(root, name).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == digest, f"{name}: SHA-256 differs from evidence")
    return raw


def _member(document, pointer):
    _require(pointer == "" or pointer.startswith("/"), f"invalid JSON pointer {pointer!r}")
    for part in pointer.split("/")[1:]:
        key = POINTER_PART.sub(lambda match: {"~0": "~", "~1": "/"}[match[0]], part)
        if isinstance(document, list):
            _require(key.isdecimal(), f"invalid array index in JSON pointer {pointer!r}")
            document = document[int(key)]
        else:
            document = document[key]
    return document


def _published_claim(record, site, root, documents, reference, unit):
    _require(reference["document"] in documents, "published document is absent from the evidence index")
    document = documents[reference["document"]]
    source = document["claims"].get(reference["claim"])
    _require(source is not None, "published claim is absent from the approved document")
    _require((source["path"], source["key"]) == site.identity and source["scope"] == record["scope"]
             and source["unit"] == unit, "published claim names a different parameter, unit or scope")
    url = urlparse(document["url"])
    _require(url.scheme == "https" and bool(url.hostname) and not url.username, "expected an issuer HTTPS URL")
    _require(bool(document["revision"].strip()) and bool(HEX_DIGEST.fullmatch(document["publication_sha256"])),
             "missing pinned published revision")
    if record["classification"] == "standard":
        _require(url.hostname in STANDARD_ORIGINS.get(document["issuer"], ()), "URL is outside the standards issuer")
    else:
        _require(bool(document["product"].strip()) and document["product"] == record["scope"],
                 "product evidence must apply to its own named product")
        _require(source["profile"] == site.path, "product evidence applies to a different profile")
    locator = source["locator"]
    _require(bool(PRECISE_LOCATOR.match(locator)), "expected a precise published clause, table, equation or figure")

    # The source snapshot provides the actual published heading and the selected
    # row, rather than treating a locator string in the model as sufficient.
    lines = _verify_content(root, document["snapshot"]).decode("utf-8").splitlines()
    heading, row = source["heading_line"], source["row_line"]
    _require(1 <= heading <= row <= len(lines), "published evidence lines are outside the pinned snapshot")
    _require(lines[heading - 1].strip() == locator, "published locator differs from the pinned snapshot")
    quote = source["quote"]
    _require(bool(quote.strip()) and quote in lines[row - 1], "published quote absent on the cited row")
    if row > heading:
        _require(not any(PRECISE_LOCATOR.match(line.strip()) for line in lines[heading:row - 1]),
                 "published row belongs to a different clause or table")
    return source


def _proof_value(expression, inputs):
    if isinstance(expression, ast.Name):
        return inputs[expression.id]
    if isinstance(expression, ast.BinOp) and type(expression.op) in ARITHMETIC:
        return ARITHMETIC[type(expression.op)](_proof_value(expression.left, inputs),
                                              _proof_value(expression.right, inputs))
    raise EvidenceError("producer proof must compute from pinned inputs with exact arithmetic")


def _own_result(record, site, file, root, receipts):
    # A producer receipt binds a runnable source entry point, each input, and
    # the native output. Selecting a value from an arbitrary JSON file cannot
    # establish that it was generated by that procedure.
    _require(record["receipt"] in receipts, "producer receipt is absent from the evidence index")
    accepted = receipts[record["receipt"]]
    matching_claim = {"path": site.path, "key": site.key, "unit": record["unit"], "selector": record["selector"]}
    _require(matching_claim in accepted["claims"], "producer receipt applies to a different parameter or unit")
    replay = _json(_verify_content(root, accepted))
    _require(replay["scope"] == record["scope"], "producer scope differs from the site scope")
    result_value = _replay_result(root, replay, record["selector"], site=site, file=file)
    _require(record["result"] == result_value if site.expression else site.value == repr(result_value),
             "site does not match the producer output")


def _replay_result(root, replay, selector, *, site=None, file=None, verify_snapshots=False):
    _require(replay["format"] == "noblewoods.physical_receipt/1", "unknown producer receipt format")
    producer = replay["producer"]
    producer_text = _verify_content(root, producer).decode("utf-8")
    _require(Path(producer["path"]).suffix == ".py", "unsupported producer entry point")
    module = ast.parse(producer_text, filename=producer["path"])
    definitions = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == producer["entrypoint"]]
    _require(bool(definitions), "producer entry point is absent")
    _require(len(definitions) == 1 and isinstance(definitions[0], ast.FunctionDef)
             and not definitions[0].decorator_list, "producer entry point is ambiguous")
    function, = definitions
    arguments = function.args
    _require(not (arguments.posonlyargs or arguments.kwonlyargs or arguments.vararg or arguments.kwarg
                  or arguments.defaults or function.returns or getattr(function, "type_params", ()))
             and all(arg.annotation is None for arg in arguments.args),
             "producer proof must have a plain positional signature")
    _require(bool(replay["procedure"].strip()) and bool(replay["inputs"]) and bool(replay["tools"]),
             "producer receipt needs a procedure, inputs and pinned tools")
    for dependency in replay["tools"]:
        _require(all(dependency[field].strip() for field in ("name", "version", "license")),
                 "producer tool needs its identity, version and license")
        _verify_content(root, dependency["identity"])
    result = _json(_verify_content(root, replay["output"]))
    result_value = _member(result, selector)
    inputs = {}
    for name, pin in replay["inputs"].items():
        document = _json(_verify_content(root, pin))
        value = _member(document, pin["selector"])
        _require(type(value) in (int, float), f"producer input {name} is not numeric")
        if verify_snapshots:
            source = _member(document, pin["selector"].rpartition("/")[0])
            if isinstance(source, dict) and "snapshot" in source:
                _verify_content(root, source["snapshot"])
        inputs[name] = Fraction(str(value))
    body = function.body
    if ast.get_docstring(function) is not None:
        body = body[1:]
    _require(len(body) == 1 and isinstance(body[0], ast.Return)
             and set(inputs) == {arg.arg for arg in arguments.args},
             "producer proof must return an expression of the pinned inputs")
    direct_call = None
    expr = None if site is None else site.expression
    if expr is not None:
        _require(producer["path"] == site.path and file.read_bytes() == producer_text.encode("utf-8"),
                 "computed site does not run the pinned producer")
        _require(isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                 and expr.func.id == function.name and not expr.keywords
                 and len(expr.args) == len(arguments.args),
                 "computed site cannot be reconciled with the producer call")
        for argument, parameter in zip(expr.args, arguments.args, strict=True):
            _require(isinstance(argument, ast.Constant) and type(argument.value) in (int, float)
                     and Fraction(str(argument.value)) == inputs[parameter.arg],
                     "actual producer argument differs from its pinned input")
    defined = False
    for index, statement in enumerate(module.body):
        if statement is function:
            defined = True
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        else:
            _require(isinstance(statement, ast.Assign), "producer module executes another statement")
            _require(all(isinstance(name, ast.Name) and name.id != function.name
                         for name in statement.targets), "producer entry point can be rebound")
            if isinstance(statement.value, ast.Constant):
                continue
            _require(defined and expr is not None and site.key == f"/body/{index}/value/@fallback"
                     and provenance_sites._dump_python_site(statement.value) == site.value,
                     "producer module executes another expression")
            direct_call = statement.value
    _require(expr is None or direct_call is not None, "computed site is not a direct producer assignment")
    reproduced = _proof_value(body[0].value, inputs)
    _require(type(result_value) in (int, float) and reproduced == Fraction(str(result_value)),
             "producer proof does not reproduce the pinned output")
    return result_value


def _supplemental_receipt(tree, name, proof):
    """Verify shipped replay evidence independently of any runtime parameter claim."""
    replay = _json(_verify_content(tree, {"path": name, "sha256": proof["sha256"]}))
    _replay_result(tree, replay, proof["selector"], verify_snapshots=True)
    return {
        name,
        replay["output"]["path"],
        *(source["path"] for source in replay["inputs"].values()),
        *(tool["identity"]["path"] for tool in replay["tools"]),
    }


def _verify(record, site, file, root, trust):
    kind = record["classification"]
    _require(kind in RECORD_CLASSES, f"unresolved classification {kind!r}")
    _require(record["fingerprint"] == site.fingerprint and record["value"] == site.value,
             "value or surrounding structure changed")
    _require(bool(record["scope"].strip()) and bool(record["basis"].strip()),
             "missing evidence scope or explanation")
    if kind in {"standard", "product_baseline"}:
        _published(record, site, root, trust["documents"])
    elif kind == "published_derivation":
        _published_derivation(record, site, root, trust)
    elif kind in {"derived", "observation"}:
        if kind == "observation":
            _require(not site.expression, "an observation cannot supply a computed or inherited default")
        _own_result(record, site, file, root, trust["receipts"])
    elif kind == "test_only":
        _require(PurePosixPath(site.path).parts[0] in {"tests", "tests_nightly"}, "test site ships in product code")
    else:
        _require(site.fingerprint in trust["nonparameters"], "site is absent from the non-parameter evidence index")
        disposition = trust["nonparameters"][site.fingerprint]
        _require(disposition["classification"] == kind and disposition["scope"] == record["scope"],
                 "site interpretation or scope differs from the evidence index")
        usage = disposition["usage"]
        _require(usage["path"] == site.path and usage["key"] == site.key,
                 "non-parameter evidence names a different site")
        source_bytes = file.read_bytes()
        _require(hashlib.sha256(source_bytes).hexdigest() == usage["sha256"],
                 "consuming source differs from the evidence index")
        _require(usage["value"] == site.value and usage["context"] == site.context,
                 "approved non-parameter evidence does not describe this exact expression or field")


def _check_payload_format(file, name):
    with file.open("rb") as stream:
        signature = stream.read(6)
    _require(
        provenance_sites.format_suffix(name).lower() not in {".npy", ".npz", ".zip"}
        and signature != b"\x93NUMPY"
        and not signature.startswith((b"PK\x03\x04", b"PK\x05\x06"))
        and not is_zipfile(file),
        "NumPy or ZIP payload needs numeric provenance coverage before distribution",
    )


def _check_noninput(file, name, trust):
    proof = trust["noninputs"].get(name)
    if proof is None:
        snapshots = [document["snapshot"] for document in trust["documents"].values()
                     if document.get("snapshot", {}).get("path") == name]
        if snapshots:
            _require(all(snapshot["sha256"] == snapshots[0]["sha256"] for snapshot in snapshots),
                     "published source snapshot has conflicting digests")
            proof = {**snapshots[0], "use": "Published evidence snapshot"}
    _require(proof is not None, "unrecognized shipped format has no approved non-input disposition")
    _require(bool(proof["use"].strip()) and hashlib.sha256(file.read_bytes()).hexdigest() == proof["sha256"],
             "non-input proof conflicts with the shipped artifact")


MODEL_FIXTURES = PurePosixPath("tests/fixtures/hf_configs")


def _upstream_model_config(file, name, tree, proof):
    """Reconcile shipped upstream JSON with its approved release and sidecar."""
    folder = file.parent.relative_to(tree)

    def verify(filename, digest):
        return _verify_content(tree, {"path": (folder / filename).as_posix(), "sha256": digest})

    sidecar = _json(verify("_source.json", proof["sidecar_sha256"]))
    repository = proof["repository"]
    revision = proof["revision"]
    _require(bool(re.fullmatch(r"[\w.-]+/[\w.-]+", repository))
             and bool(re.fullmatch(r"[0-9a-f]{40}", revision))
             and proof["license"] == "Apache-2.0",
             "upstream model config needs a repository, commit and redistribution license")
    base = f"https://huggingface.co/{repository}/resolve/{revision}/"
    inputs = proof["files"]
    _require(sidecar["repo_id"] == repository and sidecar["revision"] == revision
             and sidecar["files_sha256"] == {key: pin["sha256"] for key, pin in inputs.items()},
             "model config sidecar conflicts with the approved upstream files")
    affected = inputs if name == "_source.json" else {name: inputs[name]}
    for key, pin in affected.items():
        _require(key in {"config.json", "hf_quant_config.json"} and pin["source"] == base + key,
                 "invalid upstream model config filename or source")
        verify(key, pin["sha256"])


ASTRA_SWEEP = "noblewoods/backends/astrasim_data/collectives_sweep.json"
OPENRAM_CATALOG = "data/openram/freepdk45.json"
STOCK_W64_TOP = "freepdk45_w64_d512_b1_1rw"
STOCK_W64_TABLE = f"data/openram/{STOCK_W64_TOP}_temperature.json"
STOCK_W64_LIBRARIES = {
    corner: f"data/openram/{STOCK_W64_TOP}_TT_1p0V_{corner}C.lib" for corner in (0, 25, 45, 65, 85, 105, 125)
}


def _stock_w64_payload(file, name, tree, resource_root, proof):
    expected = resource_root / name
    _require(file == tree / expected, f"stock SRAM payload must be shipped at {expected}")
    data = _verify_content(tree, {"path": expected.as_posix(), "sha256": proof["files"][name]})
    if name == STOCK_W64_TABLE:
        table = _json(data)
        _require(table["macro_top"] == STOCK_W64_TOP and table["schema"] == "openram-1.2.48-stock-composite-v1",
                 "stock SRAM payload identity differs")
        for key in ("native_manifest_sha256", "native_receipt_sha256"):
            _require(table["provenance"][key] == proof[key], f"stock SRAM campaign pin differs for {key}")
        _require([point["temperature_c"] for point in table["points"]] == list(STOCK_W64_LIBRARIES),
                 "stock SRAM temperature inventory differs")
        for point in table["points"]:
            library = STOCK_W64_LIBRARIES[point["temperature_c"]]
            _require(point["evidence"]["liberty"] == {"name": PurePosixPath(library).name,
                                                     "sha256": proof["files"][library]},
                     f"stock SRAM table does not bind {library}")
LIBERTY_DOUT = re.compile(
    r'pin\(dout0\[[^\]]+\]\)\{\s*timing\(\)\{\s*timing_sense\s*:\s*non_unate;'
    r'\s*related_pin\s*:\s*"clk0";\s*timing_type\s*:\s*falling_edge;'
    r'\s*cell_rise\(CELL_TABLE\)\s*\{\s*values\("([\d.eE+-]+)"\);\s*\}'
    r'\s*cell_fall\(CELL_TABLE\)\s*\{\s*values\("([\d.eE+-]+)"\);\s*\}'
)
LIBERTY_PERIOD = re.compile(
    r'timing_type\s*:\s*"minimum_period";\s*related_pin\s*:\s*clk0;'
    r'\s*rise_constraint\(scalar\)\s*\{\s*values\("([\d.eE+-]+)"\);\s*\}'
    r'\s*fall_constraint\(scalar\)\s*\{\s*values\("([\d.eE+-]+)"\);\s*\}'
)


def _openram_timing_sites(file, evidence_root, proof):
    """Project the approved native scalar timing arcs onto the matching catalog rows."""
    catalog = _json(file.read_bytes())
    _require(catalog["tech"] == "freepdk45" and catalog["conditions"] == proof["conditions"],
             "OpenRAM timing evidence applies to a different technology or corner")
    sources = proof["runs"]
    covered = {}
    matched_runs = set()
    for index, macro in enumerate(catalog["macros"]):
        run = macro["runs"].get("spice")
        if not run or run["name"] not in sources:
            continue
        _require(run["name"] not in matched_runs, "OpenRAM catalog repeats an approved run")
        matched_runs.add(run["name"])
        source = sources[run["name"]]
        geometry = [macro[key] for key in ("word_bits", "words", "banks", "ports")]
        _require(macro["name"] == source["macro"] and geometry == source["geometry"]
                 and run["status"] == "ok" and run["record_sha256"] == source["record_sha256"],
                 "OpenRAM native timing evidence identifies a different run or macro")
        liberty = source["liberty"]
        # The approved index records verbatim arcs for isolated builds. Check those
        # arcs against the archived native output whenever the archive is present.
        if _relative(evidence_root, liberty["path"]).is_file():
            original = gzip.decompress(_verify_content(evidence_root, liberty)).decode("utf-8")
            _require(original.count(source["dout"]) == 1 and original.count(source["period"]) == 1,
                     "OpenRAM excerpts differ from the pinned Liberty output")
        for field, pattern, excerpt in (
            ("clk_to_dout_ns", LIBERTY_DOUT, source["dout"]),
            ("min_period_ns", LIBERTY_PERIOD, source["period"]),
        ):
            match = pattern.fullmatch(excerpt)
            _require(match is not None, "OpenRAM Liberty proof lacks a native scalar clock arc")
            value = max(match.groups(), key=Fraction)
            _require(macro["best"][field]["basis"] == "spice",
                     "OpenRAM timing evidence cannot cover a modeled or fitted value")
            covered[f"/macros/{index}/spice/{field}"] = value
            covered[f"/macros/{index}/best/{field}/value"] = value
    _require(matched_runs == sources.keys(), "OpenRAM catalog is missing approved native timing runs")
    return covered


def _check_astra_sweep(file, proof, records, seen):
    """Bind a fixed sweep projection to its independently reviewed field inventory."""
    _require(hashlib.sha256(file.read_bytes()).hexdigest() == proof["sha256"],
             "ASTRA-sim replay differs from the approved capture projection")
    fields = proof["fields"]
    patterns = [(name, re.compile(field["pointer"])) for name, field in fields.items()]
    counts = Counter()
    for site in provenance_sites.scan(file, ASTRA_SWEEP):
        _require(site.identity not in seen and site.identity not in records,
                 f"duplicate ASTRA-sim site binding {site.key}")
        matches = [name for name, pattern in patterns if pattern.fullmatch(site.key)]
        _require(len(matches) == 1, f"ambiguous or missing ASTRA-sim field disposition for {site.key}")
        seen.add(site.identity)
        counts[matches.pop()] += 1
    _require(counts == {name: field["sites"] for name, field in fields.items()},
             f"ASTRA-sim field inventory differs from the approved capture: {dict(counts)}")


def _files(tree):
    for path in sorted(tree.rglob("*")):
        if not path.is_file():
            continue
        relative = PurePosixPath(path.relative_to(tree).as_posix())
        if str(relative) in {LEDGER, TRUST}:
            continue
        if relative.is_relative_to(WHEEL_DATA):
            relative = relative.relative_to(WHEEL_DATA)
        yield path, relative.as_posix()


def _sdist_test_module(file, name, tree, distribution):
    """Identify uninstalled pytest modules, not data carried by the wheel."""
    relative = PurePosixPath(name)
    return (distribution == "sdist" and file == tree / name and bool(relative.parts)
            and relative.parts[0] in {"tests", "tests_nightly"}
            and relative.name.startswith("test_") and relative.suffix == ".py")


def check(tree, evidence_root, *, approved_evidence=None, distribution="sdist"):
    """Yield findings discovered in the build tree, independent of ledger coverage."""
    tree = Path(tree).resolve()
    evidence_root = Path(evidence_root).resolve()
    if not tree.is_dir():
        yield str(tree), "build tree is missing"
        return
    records = {}
    try:
        trust_bytes = (evidence_root / TRUST).read_bytes()
        if approved_evidence is not None:
            _require(hashlib.sha256(trust_bytes).hexdigest() == approved_evidence,
                     "evidence index differs from the independently accepted build input")
        trust = _json(trust_bytes)
        resource_root = {"sdist": PurePosixPath(), "wheel": WHEEL_DATA}[distribution]
        stock_w64 = trust.get("openram_stock_w64_composite")
        if stock_w64 is not None:
            _require(set(stock_w64["files"]) == {STOCK_W64_TABLE, *STOCK_W64_LIBRARIES.values()},
                     "stock SRAM characterization proof does not cover the exact eight payloads")
        historical_replays = {}
        if "historical_replay_inputs" in trust:
            historical_replays = trust["historical_replay_inputs"]
        fastercap_captures = {}
        if "fastercap_captures" in trust:
            fastercap_captures = trust["fastercap_captures"]
        routed_captures = trust.get("routed_logic_captures", {})
        _require(isinstance(routed_captures, dict) and routed_captures.keys() <= ROUTED_CAPTURES.keys(),
                 "invalid routed logic capture index")
        supplemental = trust.get("supplemental_receipts", {})
        _require(isinstance(supplemental, dict), "invalid supplemental receipt index")
        model_inputs = {
            (MODEL_FIXTURES / model / filename).as_posix(): proof
            for model, proof in trust.get("upstream_model_configs", {}).items()
            for filename in ("_source.json", *proof["files"])
        }
        ledger = _json((evidence_root / LEDGER).read_bytes())
        for entry in ledger["sites"]:
            identity = entry["path"], entry["key"]
            _require(identity not in records, f"duplicate provenance site {identity}")
            records[identity] = entry
    except (OSError, TypeError, ValueError, KeyError) as error:
        yield "provenance evidence inputs", str(error)
        return

    files = list(_files(tree))
    packaging_metadata = set()
    if distribution == "wheel":
        packaging_metadata = _generated_wheel_metadata(tree)
    present = {name for _, name in files}
    replay_files, seen = set(), set()
    if distribution == "sdist" and (tree == evidence_root or supplemental.keys() & present):
        for name, proof in supplemental.items():
            try:
                _require(approved_evidence is not None, "supplemental receipts require the approved evidence digest")
                replay_files.update(_supplemental_receipt(tree, name, proof))
            except (ArithmeticError, IndexError, KeyError, OSError, SyntaxError, TypeError, ValueError) as error:
                yield name, f"cannot verify supplemental receipt: {error}"
    missing_models = set(model_inputs)
    missing_stock_w64 = set() if stock_w64 is None else set(stock_w64["files"])
    build_tools = {"tools/check_numeric_provenance.py", "tools/provenance_sites.py"}
    excluded = set()
    for file, name in files:
        try:
            _require(file.resolve().is_relative_to(tree), "file leaves the build tree")
            _check_payload_format(file, name)
            if file in packaging_metadata:
                continue
            if _sdist_test_module(file, name, tree, distribution):
                excluded.add(name)
                continue
            if distribution == "sdist" and file == tree / name and name in build_tools:
                _require(file.read_bytes() == _relative(evidence_root, name).read_bytes(),
                         "packaged source checker differs from the one used to build the release")
                excluded.add(name)
                continue
            controller_recipe = trust.get("controller_recipe")
            if controller_recipe and name == controller_recipe["path"]:
                _require(approved_evidence is not None, "controller archive requires approved evidence")
                _verify_content(tree, controller_recipe)
                continue
            if name in historical_replays:
                _require(approved_evidence is not None, "historical replay requires the approved evidence digest")
                _check_historical_replay(tree, resource_root, name, historical_replays[name], records, seen)
                continue
            if not provenance_sites.supported(name):
                if name not in replay_files or file != tree / name:
                    _check_noninput(file, name, trust)
                continue
            if name == ASTRA_SWEEP and "astrasim_sweep" in trust:
                _require(file == tree / ASTRA_SWEEP,
                         "ASTRA-sim sweep is outside its runtime package path")
                _require(approved_evidence is not None,
                         "ASTRA-sim field coverage requires the approved evidence digest")
                _check_astra_sweep(file, trust["astrasim_sweep"], records, seen)
                continue
            published_card = name == provenance_sites.FREEPDK45_CARD and "freepdk45_nominal_card" in trust
            if published_card:
                _require(approved_evidence is not None,
                         "FreePDK45 model provenance requires the approved evidence digest")
                _require(trust["freepdk45_nominal_card"]["sha256"] == provenance_sites.FREEPDK45_CARD_SHA256,
                         "FreePDK45 source pin differs from the scanner pin")
            published_model = name in model_inputs
            if published_model:
                expected = resource_root / name
                _require(file == tree / expected, f"upstream model config must be shipped at {expected}")
                missing_models.discard(name)
                _require(approved_evidence is not None,
                         "upstream model configs require the approved evidence digest")
                _upstream_model_config(file, file.name, tree, model_inputs[name])
            measured_stock_w64 = stock_w64 is not None and name in stock_w64["files"]
            if measured_stock_w64:
                _require(approved_evidence is not None, "stock SRAM characterization requires the approved evidence digest")
                _stock_w64_payload(file, name, tree, resource_root, stock_w64)
                missing_stock_w64.discard(name)
            native_timing = {}
            if name == OPENRAM_CATALOG and "openram_catalog_timing" in trust:
                _require(approved_evidence is not None,
                         "OpenRAM native timing requires the approved evidence digest")
                native_timing = _openram_timing_sites(file, evidence_root, trust["openram_catalog_timing"])
            measured_capacitance = set()
            if name in fastercap_captures:
                _require(approved_evidence is not None, "FasterCap observations require the approved evidence digest")
                measured_capacitance = _check_fastercap_capture(file, name, tree, evidence_root, fastercap_captures[name])
            routed_sites = set()
            if name in routed_captures:
                _require(approved_evidence is not None, "routed logic observations require approved evidence")
                routed_sites = _check_routed_capture(file, name, evidence_root, routed_captures[name])
            derived_outputs = set()
            if name in trust.get("replayed_derivation_tables", {}):
                _require(approved_evidence is not None, "derived tables require the approved evidence digest")
                derived_outputs = _check_replayed_derivation(
                    file, name, tree, resource_root, evidence_root, trust["replayed_derivation_tables"][name])
            if name in trust.get("openrcx_wire_tables", {}):
                _require(approved_evidence is not None, "OpenRCX wire tables require approved evidence")
                derived_outputs |= _check_openrcx_wire_table(
                    file, name, tree, resource_root, evidence_root, trust["openrcx_wire_tables"][name])
            if name == OPENRAM_CATALOG and "openram_catalog_records" in trust:
                _require(approved_evidence is not None, "OpenRAM record projections require approved evidence")
                derived_outputs |= _check_openram_catalog_records(file, evidence_root, trust["openram_catalog_records"])
            if name == CONTROLLER_TABLE and "controller_recipe" in trust:
                _require(approved_evidence is not None, "controller recipe requires approved evidence")
                derived_outputs |= _controller_recipe_sites(file, evidence_root, trust["controller_recipe"])
            for site in provenance_sites.scan(file, name):
                location = f"{site.path}:{site.line} {site.key}"
                try:
                    _require(site.identity not in seen, "duplicate numeric site in build tree")
                    seen.add(site.identity)
                    if published_card or published_model or measured_stock_w64:
                        _require(site.identity not in records, "multiple provenance claims cover this numeric site")
                    elif site.key in measured_capacitance:
                        _require(site.identity not in records, "duplicate FasterCap observation evidence")
                    elif site.key in routed_sites:
                        _require(site.identity not in records, "duplicate routed observation evidence")
                    elif site.key in derived_outputs:
                        _require(site.identity not in records, "duplicate derived-table evidence")
                    elif site.key in native_timing:
                        _require(site.identity not in records, "multiple provenance claims cover this numeric site")
                        _require(site.value == native_timing.pop(site.key),
                                 "OpenRAM timing differs from the native Liberty token")
                    else:
                        if site.identity not in records and provenance_sites.is_non_numeric_metadata(site):
                            continue
                        _require(site.identity in records, "missing numeric provenance")
                        _verify(records[site.identity], site, file, evidence_root, trust)
                except (ArithmeticError, OSError, IndexError, TypeError, ValueError, KeyError) as error:
                    yield location, str(error)
            if native_timing:
                yield name, "OpenRAM catalog is missing fields from the approved native timing projection"
        except (EOFError, KeyError, OSError, SyntaxError, TypeError, ValueError, provenance_sites.yaml.YAMLError) as error:
            yield name, f"cannot inspect build input: {error}"
    if "astrasim_sweep" in trust and not (tree / ASTRA_SWEEP).is_file():
        yield ASTRA_SWEEP, "required ASTRA-sim replay is absent from the build tree"
    for name in sorted(missing_models):
        yield (resource_root / name).as_posix(), "required upstream model config is absent from the build tree"
    if present.intersection({STOCK_W64_TABLE, *STOCK_W64_LIBRARIES.values()}):
        for name in sorted(missing_stock_w64):
            yield (resource_root / name).as_posix(), "required stock SRAM payload is absent from the build tree"
    for identity in sorted(records.keys() - seen):
        if identity[0] in present and identity[0] not in excluded:
            yield ":".join(identity), "provenance site is absent from a shipped file"
    if not seen:
        yield str(tree), "build tree contains no numeric sites"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, default=Path.cwd())
    parser.add_argument("--approved-evidence-sha256", required=True)
    parser.add_argument("--distribution", choices=("sdist", "wheel"), default="sdist")
    args = parser.parse_args(argv)
    counts = Counter()
    shown = 0
    for location, finding in check(args.tree, args.evidence_root, approved_evidence=args.approved_evidence_sha256,
                                   distribution=args.distribution):
        counts[finding] += 1
        if shown < 30:
            print(f"{location}: {finding}")
            shown += 1
    total = sum(counts.values())
    print(f"Numeric provenance: {total} findings in {args.tree}")
    return bool(total)


def _published_value(record, site, root, documents, reference, unit):
    source = _published_claim(record, site, root, documents, reference, unit)
    expected = source["value"]
    token = source["token"]
    claim = re.compile(r"(?<![\w.])" + re.escape(token) + r"(?![\w.])")
    suffix = source.get("numeric_suffix", "") if record["classification"] == "published_derivation" else ""
    normalized = token.replace(" ", "").replace("\u202f", "")
    if record["classification"] == "published_derivation" and normalized == "single":
        normalized = "1"
    _require(claim.search(source["quote"]) and normalized == str(expected) + suffix,
             "site does not match the published claim")
    for applicability in source.get("applicability", ()):
        _published_claim(record, site, root, documents, applicability, unit)
    return expected


def _published(record, site, root, documents):
    reference = record["source"]
    expected = _published_value(record, site, root, documents, reference, record["unit"])
    source = documents[reference["document"]]["claims"][reference["claim"]]
    for corroboration in source.get("corroboration", ()):
        _require(_published_value(record, site, root, documents, corroboration, record["unit"]) == expected,
                 "independent published claims disagree")
    _require(site.expression is None and site.value == repr(expected), "site does not match the published claim")


def _published_derivation(record, site, root, trust):
    proof = trust["published_derivations"][record["derivation"]]
    _require((proof["path"], proof["key"]) == site.identity
             and (proof["scope"], proof["unit"]) == (record["scope"], record["unit"]),
             "published derivation names a different parameter, unit or scope")
    inputs = {}
    for name, reference in proof["operands"].items():
        value = _published_value(record, site, root, trust["documents"], reference, reference["unit"])
        _require(type(value) in (int, float), "published derivation operands must be numeric")
        inputs[name] = Fraction(str(value))
    expression = ast.parse(proof["formula"], mode="eval").body
    _require({node.id for node in ast.walk(expression) if isinstance(node, ast.Name)} == inputs.keys(),
             "published derivation formula must use all its pinned operands")
    result = _proof_value(expression, inputs)
    representation = proof["representation"]
    _require(representation == "float" or (representation == "integer" and result.denominator == 1),
             "published derivation result does not fit its declared representation")
    expected = float(result) if representation == "float" else result.numerator
    _require(site.expression is None and site.value == repr(expected),
             "site does not match the published derivation")


def _check_historical_replay(tree, resource_root, name, proof, records, seen):
    """Bind an exact historical analysis input without supplying model defaults."""
    report_pin = proof["prediction"]
    report_path = (resource_root / report_pin["path"]).as_posix()
    report = _json(_verify_content(tree, {**report_pin, "path": report_path}))
    _verify_content(tree, proof["consumer"])
    _require(report["input"] == name and report["input_scope"] == proof["scope"],
             "historical prediction names a different replay input or scope")
    path = resource_root / name
    raw = _verify_content(tree, {"path": path.as_posix(), "sha256": proof["sha256"]})
    _require(hashlib.sha256(gzip.decompress(raw)).hexdigest() == report["inspect_sha256"],
             "historical inspection differs from the prediction input")
    sites = list(provenance_sites.scan(tree / path, name))
    identities = {site.identity for site in sites}
    _require(len(identities) == len(sites) == proof["sites"] and not (identities & (seen | records.keys())),
             "historical inspection has an unexpected numeric inventory")
    seen.update(identities)


def _fastercap_projection(table, proof):
    groups = {"": table}
    if "families" in table:
        groups = table["families"]
    projection = {}
    for family, group in sorted(groups.items()):
        if not group.get("points"):
            continue
        provenance = group["provenance"]
        tool = provenance["tool"]
        settings = provenance["settings"]
        _require(tool["tool"] == "FasterCap" and tool["version"] == proof["version"]
                 and tool["build"]["fastercap_commit"] == proof["revision"],
                 "capacitance capture uses a different FasterCap build")
        has_command = "command" in provenance
        has_recipe = proof["recipe_key"] in settings
        _require(has_command == has_recipe, "capacitance capture has incomplete generator metadata")
        if has_command:
            command, _, _arguments = provenance["command"].partition(" ")
            _require(command == proof["producer"]["path"]
                     and settings[proof["recipe_key"]] == proof["recipe"]["path"],
                     "capacitance capture names a different generator or recipe")
        points = []
        for row in group["points"]:
            _require(bool(HEX_DIGEST.fullmatch(row["input_sha256"])),
                     "capacitance capture needs an exact solver input digest")
            points.append({key: row[key] for key in ("params", "input_sha256", "matrix", "summary")})
        projection[family] = {"settings": settings, "builder": group.get("builder"), "points": points}
    return projection


def _check_fastercap_capture(file, name, tree, evidence_root, proof):
    """Validate solver results without marking sweep settings as sourced defaults."""
    _verify_content(tree, proof["geometry_builder"])
    for key in ("producer", "recipe"):
        pin = proof[key]
        if _relative(evidence_root, pin["path"]).is_file():
            _verify_content(evidence_root, pin)
    table = _json(file.read_bytes())
    projection = _fastercap_projection(table, proof)
    payload = json.dumps(projection, sort_keys=True, separators=(",", ":")).encode()
    digests = {proof["projection_sha256"]}
    if "export_projection_sha256" in proof:
        digests.add(proof["export_projection_sha256"])
    _require(hashlib.sha256(payload).hexdigest() in digests,
             "capacitance capture differs from the approved solver results")
    measured = r"(?:/families/[^/]+)?/points/\d+/(?:matrix|summary)(?:/.*)?"
    coordinate = re.compile(r"(?:/families/[^/]+)?/points/\d+/params/([^/]+)")
    geometry_fields = set(proof.get("sweep_geometry_fields", ()))
    covered = set()
    for site in provenance_sites.scan(file, name):
        match = coordinate.fullmatch(site.key)
        if re.fullmatch(measured, site.key) or (match and match[1] in geometry_fields):
            covered.add(site.key)
    return covered


def _check_routed_capture(file, name, evidence_root, proof):
    """Bind recorded post-route observations without covering design defaults."""
    _require(hashlib.sha256(file.read_bytes()).hexdigest() == proof["sha256"],
             "routed logic table differs from the approved capture")
    for pin in proof["sources"]:
        _require(HEX_DIGEST.fullmatch(pin["sha256"]), "invalid routed capture source digest")
        if _relative(evidence_root, pin["path"]).is_file():
            _verify_content(evidence_root, pin)
    table = _json(file.read_bytes())
    collection, design = ROUTED_CAPTURES[name]
    if collection == "formats":
        return _check_systolic_capture(file, name, table, proof)
    _require(table["platform"] == "nangate45" and table["upstream"] == proof["upstream"],
             "routed logic table uses different technology or RTL")
    rows = table[collection]
    _require(len(rows) == proof["row_count"], "incomplete routed logic capture")
    timing_outputs = {
        "openroad_version", "wns_ns", "tns_ns", "worst_hold_slack_ns", "achieved_period_ns",
        "area_um2", "core_um", "cells", "certified_period_ps", "certified_setup_slack_ns",
        "certified_hold_slack_ns", "activity", "power",
    }
    measured = {
        "retired", "accepted_in_window", "retired_in_window", "issue_cycles", "result_latency_cycles",
        "dynamic_pj_per_cycle", "leakage_w", "power_w", "vcd_annotation", "outputs_checked", "mismatches",
        "incremental_pj_per_op", "incremental_pj_per_mac", "stock_equivalence",
        "period_ps", "dynamic_pj_per_mac", "shift_pj_per_write", "useful_macs_per_cycle",
    }
    for row in rows:
        timing = row["timing"]
        hashes = row["sha256"]
        _require(timing["design"] == design and timing["stage"] == "final"
                 and "OpenRCX SPEF" in timing["parasitics"] and not row["route_violations"]
                 and row["certified_period_ps"] > 0
                 and min(row["setup_slack_ns"], row["hold_slack_ns"]) >= 0,
                 "routed logic capture lacks detailed-route timing signoff")
        _require({"NangateOpenCellLibrary_typical.lib", "6_final.spef", "6_final.sdc",
                  "6_final.v"} <= hashes.keys()
                 and all(HEX_DIGEST.fullmatch(digest) for digest in hashes.values()),
                 "routed logic capture lacks a physical-input digest")
        for metric, path in ROUTED_METRICS.items():
            observed = timing
            for field in path:
                observed = observed[field]
            _require(row[metric] == observed, f"{metric} differs from the routed timing report")
        if collection == "banks":
            _verify_fpnew_measurements(row)
        else:
            _verify_gemmini_measurements(row)

    def observed(key):
        parts = key.split("/")
        if len(parts) < 4 or parts[1] != collection or not parts[2].isdigit():
            return False
        field, *nested = parts[3:]
        if field in ROUTED_METRICS or field == "route_violations":
            return not nested
        if field == "timing":
            return bool(nested) and nested[0] in timing_outputs
        if collection == "banks":
            if field in {"leakage_w", "idle_pj_per_cycle"}:
                return not nested
            if field in {"idle", "mixed", "equivalence"}:
                return bool(nested) and nested[0] in measured
            if field == "instructions":
                return len(nested) >= 2 and nested[1] in {"issue_cycles", "result_latency_cycles", "dynamic_pj"}
            if field == "activity":
                return len(nested) >= 3 and nested[0] in {"real", "random"} and nested[2] in measured
        if collection == "meshes" and field in {"activity", "rtl_equivalence"}:
            if len(nested) < 3 or nested[0] not in {"real", "random"} or not nested[1].isdigit():
                return False
            if field == "activity" and nested[2] in {"idle", "shift", "mixed"}:
                return len(nested) >= 4 and nested[3] in measured
            return nested[2] in measured
        return False

    return {site.key for site in provenance_sites.scan(file, name) if observed(site.key)}


def _check_systolic_capture(file, name, table, proof):
    provenance = table["provenance"]
    _require(table["platform"] == "nangate45"
             and all(provenance[key] == value for key, value in proof["flow"].items()),
             "systolic capture uses a different ORFS toolchain or RTL revision")
    observations = {
        "wns_ns", "tns_ns", "worst_hold_slack_ns", "achieved_period_ns", "fmax_ghz",
        "area_um2", "cells", "vectorless_power_at_target", "flow_cpu_seconds_logged",
    }
    activity_metrics = {
        "energy_pj_per_mac", "energy_pj_per_mac_min", "energy_pj_per_mac_max",
        "energy_pj_per_mac_dynamic", "energy_pj_per_mac_by_group", "power_w_split", "leakage_w",
        "dynamic_energy_pj_per_cycle", "weight_shift",
    }
    normalized_fields = {}
    for fmt, capture in table["formats"].items():
        for row in (capture["pe"], *capture["arrays"].values()):
            if row is None:
                continue
            _require(row["achieved_period_ns"] > 0
                     and row["fmax_ghz"] == 1 / row["achieved_period_ns"]
                     and ((row["stage"] == "final" and "OpenRCX SPEF" in row["parasitics"])
                          or (row["stage"] == "grt" and "placement-based" in row["parasitics"])),
                     "systolic timing or extraction stage differs from its capture")
        for mode, value in capture["per_pe"].items():
            rows, columns = value["array"]
            captured = capture["arrays"][f"{rows}x{columns}"]
            active = captured["activity"][mode]
            pes = rows * columns
            _require(pes > 0 and active["period_ns"] > 0, "systolic activity has no valid sampling interval")
            expected = {
                "energy_pj_per_mac": active["energy_pj_per_mac"],
                "energy_pj_per_mac_dynamic": active["energy_pj_per_mac_dynamic"],
                "energy_pj_per_mac_range": [active["energy_pj_per_mac_min"], active["energy_pj_per_mac_max"]],
                "leakage_uw_per_pe": active["leakage_w"] / pes * 1e6,
                "area_um2_per_pe": captured["area_um2"]["core"] / pes,
                "area_um2_per_pe_cells": captured["area_um2"]["std_cells"] / pes,
                "fmax_ghz": captured["fmax_ghz"],
                "freq_ghz": 1 / active["period_ns"],
            }
            if "weight_shift" in active:
                expected["weight_shift_pj_per_pe"] = active["weight_shift"]["energy_pj_per_pe_per_shift"]
            _require(all(value.get(k) == observed for k, observed in expected.items()),
                     "per-PE estimate differs from its cited activity and timing measurements")
            normalized_fields[(fmt, mode)] = expected.keys()

    def observed(key):
        path = key.split("/")
        if len(path) < 5 or path[1] != "formats":
            return False
        fmt, group, *tail = path[2:]
        if group == "per_pe" and len(tail) >= 2:
            return tail[1] in normalized_fields.get((fmt, tail[0]), ())
        if group == "arrays" and len(tail) >= 2:
            tail = tail[1:]
        elif group != "pe":
            return False
        if tail[0] in observations:
            return True
        return tail[0] == "activity" and len(tail) >= 3 and tail[2] in activity_metrics

    return {site.key for site in provenance_sites.scan(file, name) if observed(site.key)}


def _verify_fpnew_measurements(row):
    idle = row["idle"]
    equivalence = row["equivalence"]
    instructions = row["instructions"]
    _require(idle["period_ps"] == row["certified_period_ps"] and not idle["retired_in_window"]
             and row["leakage_w"] == idle["leakage_w"]
             and row["idle_pj_per_cycle"] == idle["dynamic_pj_per_cycle"],
             "FPnew idle estimates differ from the certified idle capture")
    real = row["activity"]["real"]
    _require(bool(real) and set(instructions) == {*real, "reduce"}
             and instructions["reduce"] == instructions["add"], "FPnew instruction coverage differs")
    for family in ("real", "random"):
        for sample in row["activity"][family].values():
            _require(sample["period_ps"] == row["certified_period_ps"]
                     and HEX_DIGEST.fullmatch(sample["stimulus_sha256"])
                     and sample["accepted_in_window"] == sample["retired_in_window"] > 0,
                     "FPnew activity does not bind matched retired operations at the routed period")
    for opcode, sample in real.items():
        interval = max(equivalence["issue_cycles"].get(opcode, 0), sample["issue_cycles"].get(opcode, 0))
        latency = max(equivalence["result_latency_cycles"][opcode],
                      sample["result_latency_cycles"][opcode])
        _require(interval > 0 and instructions[opcode]["issue_cycles"] == interval
                 and instructions[opcode]["result_latency_cycles"] == latency
                 and instructions[opcode]["dynamic_pj"] == sample["incremental_pj_per_op"],
                 "FPnew instruction metrics differ from the activity and equivalence reports")


def _verify_gemmini_measurements(row):
    for family in ("real", "random"):
        samples = row["activity"][family]
        rtl = row["rtl_equivalence"][family]
        _require(bool(samples) and len(samples) == len(rtl),
                 "Gemmini activity and RTL reports differ in length")
        for gate, reference in zip(samples, rtl, strict=True):
            _require(gate["period_ps"] == reference["period_ps"] == row["certified_period_ps"]
                     and HEX_DIGEST.fullmatch(gate["stimulus_sha256"])
                     and gate["stimulus_sha256"] == reference["stimulus_sha256"]
                     and gate["outputs_checked"] == reference["outputs_checked"] > 0
                     and gate["mismatches"] == reference["mismatches"] == 0,
                     "Gemmini activity does not match the certified RTL stimulus and output comparison")
            windows = [gate[mode] for mode in ("idle", "shift", "mixed")]
            _require(all(window["period_ps"] == gate["period_ps"]
                         and HEX_DIGEST.fullmatch(window["stimulus_sha256"]) for window in windows),
                     "Gemmini power windows do not share the certified period")
            macs = row["rows"] * row["columns"]
            idle, shift, _mixed = (window["dynamic_pj_per_cycle"] for window in windows)
            _require(reference["useful_macs_per_cycle"] == gate["useful_macs_per_cycle"] == macs
                     and gate["dynamic_pj_per_mac"] == (gate["dynamic_pj_per_cycle"] - idle) / macs
                     and gate["shift_pj_per_write"] == (shift - idle) / macs,
                     "Gemmini derived power metrics differ from the matched windows")
            if row["mac_pipeline_stages"]:
                stock = gate["stock_equivalence"]
                _require(stock == reference["stock_equivalence"] and stock["outputs_checked"] > 0
                         and stock["bubble_slots"] > 0
                         and HEX_DIGEST.fullmatch(stock["stock_retired_sha256"])
                         and stock["stock_retired_sha256"] == stock["candidate_retired_sha256"],
                         "pipelined Gemmini retired outputs differ from the stock trace")


_DERIVATION_RESULT_SITES = {
    "data/openroad/nangate45_buffers.json": (
        r"/source", r"/(?:nom_voltage_v|default_max_transition_ns)",
        r"/cells/BUF_X(?:1|2|4|8|16|32)/.*",
    ),
    "data/derivations/link_power_split.json": (
        r"/driver_iv/\d+/(?:v|i_pu|i_pd)/\d+",
        r"/spice_check/[^/]+/spice_pj_per_cycle(?:/.*)?",
        r"/spice_check/[^/]+/spice_total_pj",
        r"/spice_check/[^/]+/(?:channel_share|end_shares/[^/]+)/spice",
    ),
    "data/derivations/link_coupling.json": (
        r"/(?:detail|delay)(?:/.*)?", r"/evaluator/by_class_fmt_topology(?:/.*)?",
    ),
    "data/derivations/pdn.json": (
        r"/grid/sheet_ohm_sq_tt/\d+",
        r"/reference_tile/(?:array_area_mm2|array_leakage_w|array_clock_w|local_sram_w_per_array|"
        r"local_sram_area_mm2_per_array|design_w_per_mm2|formats(?:/.*)?)",
        r"/options/\d+/(?:sites_per_pad_cell|pad_spacing_um|pg_site_fraction|signal_site_fraction_max|"
        r"static_collapse_v|grid_drop_v|bond_drop_v|r_bond_ohm|sheet_ohm_sq|current_per_pad_a|"
        r"loss_w_per_mm2|loss_fraction|sites_per_mm2|pg_sites_per_mm2|signal_sites_per_mm2_max|"
        r"loss_by_die|signal_bumps_lost_per_mm_shoreline)(?:/.*)?",
        r"/bandwidth_density/[^/]+/(?:declared_gbps_per_mm2|pdn_data_fraction_max|pdn_gbps_per_mm2_max)",
        r"/maps/[^/]+/\d+/(?:cell_um|points_um|one_net_drop_mv|max_one_net_mv|bond_drop_mv|"
        r"supply_collapse_mv|cell_centre_one_net_mv)(?:/.*)?",
        r"/sensitivity/[^/]+/[^/]+/\d+/(?:pad_spacing_um|pg_site_fraction|static_collapse_v)",
    ),
}


def _check_replayed_derivation(file, name, tree, resource_root, evidence_root, proof):
    """Bind derived results without approving design inputs in the same table."""
    expected = resource_root / name
    _require(file == tree / expected, f"derived table must be shipped at {expected}")
    _verify_content(tree, {"path": expected.as_posix(), "sha256": proof["sha256"]})
    if name == "data/openroad/nangate45_buffers.json":
        library = proof["inputs"][0]
        data = _json(file.read_bytes())
        _require(library["sha256"] in data["source"]
                 and library["url"].startswith("https://raw.githubusercontent.com/The-OpenROAD-Project/"),
                 "buffer table does not identify the approved upstream Liberty input")
        for root in {tree, evidence_root}:
            if _relative(root, proof["producer"]["path"]).is_file():
                _verify_content(root, proof["producer"])
    else:
        _verify_content(tree, proof["producer"])
    _require(bool(proof["replay"].strip()) and bool(proof["inputs"]), "derived table lacks replay inputs")
    for pin in proof["inputs"]:
        _require(bool(HEX_DIGEST.fullmatch(pin["sha256"])), "invalid derivation input digest")
        # Diagnostic captures may live only in the source repository. Keep their
        # exact pins in the approved evidence index for reproduction.
        if _relative(evidence_root, pin["path"]).is_file():
            _verify_content(evidence_root, pin)
        candidate = resource_root / pin["path"]
        if _relative(tree, candidate.as_posix()).is_file():
            _verify_content(tree, {**pin, "path": candidate.as_posix()})
    if name == "data/derivations/link_power_split.json":
        original = proof["original_producer"]
        archived = _json(file.read_bytes())["provenance"]
        _require(bool(re.fullmatch(r"[a-f0-9]{40}", original["revision"]))
                 and bool(HEX_DIGEST.fullmatch(original["sha256"]))
                 and archived["noblewoods_commit"] == original["revision"]
                 and archived["generator"] == "python -m noblewoods.derivations.link_power_split all",
                 "link power table does not identify the approved generator revision")
        raw_pin = next(pin for pin in proof["inputs"] if pin["path"].endswith("/link_power_split_raw.json"))
        if _relative(evidence_root, raw_pin["path"]).is_file():
            raw = _json(_verify_content(evidence_root, raw_pin))
            published = _json(file.read_bytes())
            _require(published["driver_iv"] == raw["driver_iv"]
                     and published["spice_check"] == raw["spice"],
                     "published measurements differ from the archived raw capture")
    patterns = _DERIVATION_RESULT_SITES[name]
    keys = {site.key for site in provenance_sites.scan(file, name)
            if any(re.fullmatch(pattern, site.key) for pattern in patterns)}
    _require(len(keys) == proof["sites"], "derived result inventory differs from evidence")
    return keys


CONTROLLER_TABLE = "noblewoods/presets/fabric/controller_characterization.yaml"


def _controller_recipe_sites(file, evidence_root, proof):
    """Verify shared LPDDR5 circuit inputs against the archived collector output."""
    archive = _json(_verify_content(evidence_root, proof))
    prefix = "/lpddr5_active_2ck/compact"
    row = _member(_json(file.read_bytes()), prefix)
    _require(row["interface"] == archive["interface"] == "lpddr5_active_2ck",
             "controller recipe uses a different interface")
    _require(row["clock_ns"] == archive["clock_ns"] and row["geometry"] == archive["geometry"],
             "controller recipe differs from the archived clock or geometry")
    return {f"/document/0{prefix}/clock_ns",
            *(f"/document/0{prefix}/geometry/{key}" for key in archive["geometry"])}


def _check_openram_catalog_records(file, evidence_root, proof):
    catalog = _json(file.read_bytes())
    _require(catalog["conditions"] == proof["conditions"], "OpenRAM archive corner differs")
    macros = {macro["name"]: (index, macro) for index, macro in enumerate(catalog["macros"])}
    _require(len(macros) == len(catalog["macros"]), "duplicate OpenRAM macro")
    sites = {site.key: site.value for site in provenance_sites.scan(file, OPENRAM_CATALOG)}
    covered = set()
    for row in proof["records"]:
        index, macro = macros[row["macro"]]
        archived = macro["runs"][row["mode"]]
        _require(archived["name"] == row["name"] and archived["status"] == "ok"
                 and archived["record_sha256"] == row["record_sha256"],
                 "OpenRAM archive proof names a different source run")
        pin = row["archive"]
        if _relative(evidence_root, pin["path"]).is_file():
            raw = gzip.decompress(_verify_content(evidence_root, pin))
            _require(hashlib.sha256(raw).hexdigest() == row["record_sha256"], "OpenRAM source record changed")
        for key, value in row["fields"].items():
            pointer = f"/macros/{index}/{key}"
            _require(pointer not in covered and sites.get(pointer) == value,
                     "OpenRAM value differs from the archived run projection")
            covered.add(pointer)
    return covered


def _check_openrcx_wire_table(file, name, tree, resource_root, evidence_root, proof):
    """Check geometry and RC data reproduced by the pinned OpenRCX run."""
    _require(file == tree / resource_root / name, "wire table is outside the runtime data path")
    receipt = _verify_content(evidence_root, proof["receipt"]).decode().splitlines()
    _require(f"{file.name}\t{proof['spef_sha256']}" in receipt, "wire table lacks its replay SPEF digest")
    for pin in proof["producer"]:
        if _relative(evidence_root, pin["path"]).is_file():
            _verify_content(evidence_root, pin)
    record = _json(file.read_bytes())
    tool = record.pop("provenance")
    _require(tool["openroad_version"] == proof["openroad_version"]
             and tool["orfs_image"] == proof["orfs_image"], "wire table names a different OpenRCX build")
    payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    _require(hashlib.sha256(payload).hexdigest() == proof["projection_sha256"],
             "wire geometry or parasitics differ from the replayed result")
    return {site.key for site in provenance_sites.scan(file, name)
            if not site.key.startswith("/provenance/")}


def _generated_wheel_metadata(tree):
    """Recognize wheel-envelope metadata at its physical archive location."""
    import csv
    from email.parser import BytesParser

    candidates = list(tree.glob("noblewoods-*.dist-info/METADATA"))
    if len(candidates) != 1:
        return set()
    metadata, = candidates
    if not metadata.resolve().is_relative_to(tree):
        return set()
    try:
        headers = BytesParser().parsebytes(metadata.read_bytes())
    except (OSError, ValueError):
        return set()
    version = headers["Version"]
    if (headers.defects or headers["Name"] != "noblewoods" or not version
            or metadata.parent.name != f"noblewoods-{version}.dist-info"
            or not headers["Metadata-Version"]):
        return set()
    approved = {metadata}
    wheel = metadata.with_name("WHEEL")
    record = metadata.with_name("RECORD")
    try:
        if wheel.resolve().is_relative_to(tree):
            wheel_headers = BytesParser().parsebytes(wheel.read_bytes())
            if (not wheel_headers.defects and wheel_headers["Wheel-Version"]
                    and wheel_headers["Root-Is-Purelib"] in {"true", "false"}
                    and wheel_headers["Tag"]):
                approved.add(wheel)
        if record.resolve().is_relative_to(tree):
            with record.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream, strict=True))
            names = set()
            for path, digest, size in rows:
                candidate = _relative(tree, path)
                _require(path not in names and candidate.is_file(), "invalid wheel manifest row")
                if candidate == record:
                    _require(not digest and not size, "wheel manifest must omit its own digest")
                else:
                    _require(digest and size.isdecimal(), "wheel manifest row needs digest and size")
                names.add(path)
            if record.relative_to(tree).as_posix() in names:
                approved.add(record)
    except (OSError, ValueError, csv.Error):
        pass
    return approved


if __name__ == "__main__":
    raise SystemExit(main())
