"""Print the AccelForge problem behind one decode QK^T and the records Noble Woods writes for it.

Runs ``noblewoods design CONFIG --detail --json-out OUT``, records every
AccelForge problem the attention planner evaluates, keeps the one that matches
the selected attention tile of the requested layer, and prints:

1. the AccelForge workload, architecture and mapping of that problem
   (the QK einsum and the loop nest that feeds it),
2. what AccelForge returns for the QK einsum
   (``Mappings.actions(per_einsum=True, per_tensor=True)`` and
   ``Mappings.resource_usage()``),
3. the matching records of the Noble Woods JSON.

Usage: python docs/examples/accelforge_qkt.py [CONFIG] [--layer L0] [--json-out OUT]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent


def _section(title, payload):
    print(f"===== {title}")
    if isinstance(payload, list):
        # One record per line keeps action ledgers readable.
        for item in payload:
            print(json.dumps(item, default=str))
    else:
        print(json.dumps(payload, indent=1, default=str))


def _extent(expression):
    # AccelForge stores ranks as "0 <= k < 1024".
    return int(re.fullmatch(r"\s*0\s*<=\s*\w+\s*<\s*(\d+)\s*", expression).group(1))


def _node(node):
    kind = type(node).__name__
    record = {"node": kind}
    for field in ("name", "component", "einsum", "rank_variable", "tile_shape", "size"):
        value = getattr(node, field, None)
        if value is not None:
            record[field] = value
    if kind == "Storage":
        record["tensors"] = list(node.tensors)
    if kind == "Memory":
        record["bits_per_action"] = {action.name: action.bits_per_action for action in node.actions}
        if node.bits_per_value:
            record["bits_per_value"] = dict(node.bits_per_value)
    if kind == "Container":
        record["spatial"] = [{"name": s.name, "fanout": s.fanout} for s in node.spatial]
    if kind in ("Sequential", "Nested"):
        record["nodes"] = [_node(child) for child in node.nodes]
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", default=str(HERE / "accelforge_qkt.yaml"))
    parser.add_argument("--layer", default="L0", help="layer prefix of the attention group (default L0)")
    parser.add_argument("--json-out", default=None, help="keep the Noble Woods JSON here")
    args = parser.parse_args(argv)

    from accelforge.frontend.spec import Spec

    problems = []
    evaluate = Spec.evaluate_mapping

    def recording(spec):
        result = evaluate(spec)
        if any(einsum.name == "QK" for einsum in spec.workload.einsums):
            problems.append((spec, result))
        return result

    Spec.evaluate_mapping = recording
    from noblewoods.cli import main as noblewoods

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(args.json_out or Path(scratch) / "design.json")
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            status = noblewoods(["design", args.config, "--detail", "--json-out", str(out)])
        if status:
            sys.stdout.write(console.getvalue())
            return status
        design = json.loads(out.read_text())
    Spec.evaluate_mapping = evaluate

    qk_name = f"{args.layer}.qk"
    group = next(op for op in design["report"]["ops"] if qk_name in op.get("ops", ()))
    plan = next(iter(group["tile_plans"].values()))
    split = plan["grid"].get("key_shards", 1) > 1
    rows, keys = plan["tile"]["head"] * plan["tile"]["query"], plan["tile"]["key"]

    def selected(problem):
        spec, _ = problem
        shape = spec.workload.iteration_space_shape
        names = {einsum.name for einsum in spec.workload.einsums}
        return (_extent(shape["m"]), _extent(shape["k"])) == (rows, keys) and split == any(
            name.startswith("Export") for name in names)

    spec, result = next(filter(selected, problems))
    workload = spec.workload
    qk = workload.einsums["QK"]
    qk_tensors = [access.name for access in qk.tensor_accesses]

    print(f"# {design['results']['workload']} | {design['workload']['phase']} | batch {design['workload']['batch']}"
          f" | context {design['workload']['context']} | tp {design['workload']['parallelism']['tp']}"
          f" | hardware {design['results']['hardware']}")
    print(f"# {len(problems)} AccelForge attention problems evaluated; showing the one behind {group['name']}")
    _section("AccelForge workload: einsums, ranks, QK tensors", {
        "einsums": [einsum.name for einsum in workload.einsums],
        "iteration_space_shape": dict(workload.iteration_space_shape),
        "QK": [{"tensor": access.name, "projection": dict(access.projection), "output": access.output,
                "bits_per_value": workload.bits_per_value[access.name]} for access in qk.tensor_accesses],
    })
    _section("AccelForge architecture (outermost first; capacities in bits)", [_node(node) for node in spec.arch.nodes])
    shared = [_node(node) for node in spec.mapping.nodes if type(node).__name__ == "Storage"]
    branches = next(node for node in spec.mapping.nodes if type(node).__name__ == "Sequential").nodes
    qk_branch = next(branch for branch in branches
                     if any(getattr(child, "einsum", None) == "QK" for child in branch.nodes))
    _section("AccelForge mapping: shared storage nodes, outermost first", shared)
    _section("AccelForge mapping: the QK branch of the Sequential node, outermost first", _node(qk_branch)["nodes"])
    actions = result.actions(per_einsum=True, per_tensor=True)
    _section("AccelForge return: Mappings.actions(per_einsum=True, per_tensor=True), QK keys "
             "(einsum, component, tensor, action) -> count", [
                 [list(key), float(count)] for key, count in actions.items() if key[0] == "QK"])
    _section("AccelForge return: Mappings.resource_usage() (fraction of capacity or fanout)",
             {name: float(value) for name, value in result.resource_usage().items()})

    _section("Noble Woods JSON: top-level keys", list(design))
    _section(f"Noble Woods JSON: report.ops[name={group['name']}] summary", {
        key: group[key] for key in ("name", "kind", "ops", "mapper", "units", "compute_fmt", "flops", "time_s",
                                    "energy_j", "bound_by", "terms_s", "bytes_by_level", "energy_by_component")
    })
    _section(f"Noble Woods JSON: report.ops[name={group['name']}].tile_plans: tile, grid, QK operands", {
        "tile": plan["tile"], "grid": plan["grid"],
        "operands": {role: plan["operands"][role] for role in qk_tensors if role in plan["operands"]},
    })
    _section(f"Noble Woods JSON: report.ops[name={group['name']}].tile_plans.native_actions with stage {qk_name}",
             [action for action in plan["native_actions"] if action["stage"] == qk_name])
    floor = group["physical_floor"]["members"][qk_name]
    _section(f"Noble Woods JSON: report.ops[name={group['name']}].physical_floor.members[{qk_name}]", {
        "seconds": floor["seconds"], "limiting_resource": floor["limiting_resource"],
        "resources": {name: {key: item[key] for key in ("required_work", "work_unit", "ceiling_per_s", "seconds")}
                      for name, item in floor["resources"].items()},
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
