"""Build a bank from whole routed circuits and their checked activity windows."""

from math import floor

from vlsr.backends.openroad_vector import FMA_SOURCE_OPERANDS
from vlsr.backends.openroad import STOCK_MAC_STAGES
from vlsr.evaluate import BITS_PER_BYTE, HZ_PER_GHZ
from vlsr.ir import FORMAT_BITS
from vlsr.mappers.base import FLOPS_PER_ELEMENT_OP
from vlsr.process_nodes import process_evidence


def routed_logic_profile(process, name, design, formats, count, area_budget, tiles=1, vector_copies=1,
                         vector_dividers=None, exact_vector=False, fold_pipelining=None,
                         partial_sum_unit="vpu"):
    """Banks of the process's routed matrix and vector cores. ``tiles`` > 1 builds each matrix as a tiles × tiles grid
    of the routed mesh: per-MAC, weight-load and idle energy, leakage and area per routed mesh, the routed clock, and
    no price for the wires and clock tree between meshes (the 45 nm assembly prices them; this is a lower bound), and
    the weight-load shift chain of the routed mesh running through the whole grid.
    ``vector_copies`` replicates the routed vector bank (area, leakage, idle, lane width). ``exact_vector`` gives the
    bank its full routed instruction set (its own issue cycles and energies, with the cycle latencies and resources of
    the same FPnew RTL configuration characterized at 45 nm: a cycle count is a property of the RTL, not the process)
    instead of the composed recipe rates. ``fold_pipelining`` None pipelines the folds of the single routed mesh and
    serializes those of a grid, like the 45 nm assembled mesh."""
    if type(tiles) is not int or tiles < 1:
        raise ValueError("tiles must be a positive integer")
    binding = process.routed_compute
    evidence = process_evidence(process.name)
    matrix_data = {fmt: evidence[binding["matrix"][fmt]] for fmt in formats}
    vector_data = evidence[binding["vector"]]
    rows, cols = binding["rows"] * tiles, binding["cols"] * tiles
    # The grid loads weights as one shift chain through all its rows, as the 45 nm assembled mesh does, not one chain per
    # routed mesh (which would be a 16x wider weight port than the 45 nm design has).
    load_rows = binding["load_rows_per_cycle"]
    grid = tiles * tiles
    ceilings = {f"Gemmini {fmt.upper()}": row["route"]["period_ns"] ** -1 for fmt, row in matrix_data.items()}
    ceilings["FPnew vector bank"] = vector_data["route"]["period_ns"] ** -1
    clock = min(ceilings.values())
    matrix_area = grid * sum(row["route"]["core_um2"] for row in matrix_data.values()) / 1e6
    vector_area = vector_copies * vector_data["route"]["core_um2"] / 1e6
    bank_area = matrix_area + vector_area
    if area_budget is not None:
        count = floor(area_budget / bank_area)
        if not count:
            raise ValueError(f"logic.compute_area_budget_mm2 must fit one {bank_area:g} mm² routed bank")
    count = count or design["default_banks"]

    def largest(fmt, field):
        return max(window[field] for window in matrix_data[fmt]["activity"])

    source = binding["source"]
    if tiles > 1:
        source += (f" Matrix: {tiles}×{tiles} grid of the routed {binding['rows']}×{binding['cols']} mesh; "
                   "inter-mesh wires and clock tree not priced.")
    component_manifest = f"data/process_nodes/{process.name}.json"
    vector_capture = f"{component_manifest}#components.{binding['vector']}"
    matrix_captures = [f"{component_manifest}#components.{binding['matrix'][fmt]}" for fmt in formats]
    replay_manifest = f"data/process_nodes/{vector_data['provenance']['replay_manifest']}"
    matrix_manifests = sorted({f"data/process_nodes/{row['provenance']['replay_manifest']}"
                               for row in matrix_data.values()})
    matrix = {
        "name": "mxu", "kind": "systolic", "count": count, "shape": [rows, cols],
        "freq_ghz": clock, "rate_ceiling_ghz": clock, "executes": ["matmul"],
        "mapper": "analytic", "dataflow": "weight_stationary",
        # By default a grid folds like the 45 nm assembled mesh (no overlap of the next fold's weight load with this fold).
        "fold_pipelining": fold_pipelining or ("pipelined" if tiles == 1 else "none"),
        "macs_per_pe_per_cycle": {f: grid * largest(f, "useful_macs_per_cycle") / (rows * cols) for f in formats},
        "accumulator_fmt": {f: "int32" if f == "int8" else "fp32" for f in formats},
        "energy_pj_per_mac": {f: largest(f, "incremental_energy_pj_per_mac") for f in formats},
        "weight_load_pj_per_pe": {f: largest(f, "incremental_weight_load_pj_per_word") for f in formats},
        "stationary_write_energy_pj": {f: largest(f, "incremental_weight_load_pj_per_word") for f in formats},
        "weight_load_rows_per_cycle": load_rows, "weight_load_mode": "shift_chain",
        "area_mm2": count * matrix_area,
        "leakage_w": count * grid * sum(largest(f, "active_leakage_w") for f in formats),
        "source": f"{source} Capture records: {', '.join(matrix_captures)}. "
                  f"Replay manifests: {', '.join(matrix_manifests)}.",
        "assumptions": {
            "clock": "All installed blocks run at the slowest demonstrated period.",
            "energy_pj_per_mac": "Routed weight-stationary mesh capture for the installed input "
            "and accumulator precision. Active energy is measured above clocked idle.",
            "leakage_w": "Highest routed active-window cell leakage per installed mesh at the "
            "capture voltage and temperature.",
        },
    }

    if "bf16" in formats:
        # The same FP32-by-three-BF16-terms emulation the 45 nm bank declares (vlsr.logic).
        from vlsr.logic import _EXECUTION
        from vlsr.spec import load_yaml

        matrix["emulates"] = load_yaml(_EXECUTION)["matrix_emulation"]["emulates"]

    op_data = vector_data["activity"]
    evidence_energy = {op: max(group[op][1] for group in op_data.values()) for op in op_data["real"]}
    issue = vector_data["issue_cycles"]
    recipes = binding["vector_operations"]
    rates = {op: 1 / sum(issue[part] for part in parts) for op, parts in recipes.items()}
    costs = {op: sum(evidence_energy[part] for part in parts) for op, parts in recipes.items()}
    native_arithmetic = {}
    for fmt, operations in binding["vector_native_arithmetic"].items():
        instructions = {}
        for operation, opcode in operations.items():
            key = f"{operation}:{fmt}"
            rates[key] = 1 / issue[opcode]
            costs[key] = evidence_energy[opcode]
            instructions[operation] = {"opcode": opcode, "operations_per_cycle_per_bank": rates[key],
                                       "incremental_pj_per_op": costs[key]}
        costs[f"flop:{fmt}"] = max(evidence_energy[opcode] / FLOPS_PER_ELEMENT_OP[operation]
                                   for operation, opcode in operations.items())
        native_arithmetic[fmt] = {"instructions": instructions, "incremental_pj_per_flop": costs[f"flop:{fmt}"]}
    vector = {
        "name": "vpu", "kind": "vector", "count": count, "freq_ghz": clock, "rate_ceiling_ghz": clock,
        "executes": ["vector", "gather"], "flops_per_cycle": 2 * rates["fma"], "vector_rates": rates,
        "energy_pj_per_vector_op": costs, "energy_pj_per_flop": costs["fma"] / 2,
        "area_mm2": count * vector_area, "leakage_w": count * vector_copies * vector_data["idle_leakage_w"],
        "source": f"{source} Capture record: {vector_capture}. Replay manifest: {replay_manifest}.",
        "assumptions": {
            "vector_rates.exp": binding["vector_recipe_source"],
            "energy_pj_per_vector_op": "Routed FPnew vector-bank capture above clocked idle.",
            "leakage_w": "Routed idle-window cell leakage per installed vector bank at the "
            "capture voltage and temperature.",
        },
    }
    recipe_rates = {op: vector_copies * rate for op, rate in rates.items()}
    if exact_vector:
        rates = _exact_vector(vector, binding["vector_geometry"], evidence_energy, issue, vector_copies,
                              vector_dividers)
        if partial_sum_unit == "vpu":
            # Partial sums of folded reductions merge on the vector unit's int32/fp32 adds, as at 45 nm.
            matrix["partial_sum_unit"] = vector["name"]
    if partial_sum_unit == "accumulator":
        # Gemmini can accumulate K-fold partial sums in its accumulator SRAM adders (vlsr.logic.GEMMINI_EVIDENCE),
        # each add at this process's routed lane add energy (int32 for int8, fp32 for bf16), an upper bound.
        energies = vector["energy_pj_per_vector_op"]
        matrix["accumulator_add_energy_pj"] = {f: energies["int_add" if f == "int8" else "add"] for f in formats
                                               if ("int_add" if f == "int8" else "add") in energies}
    ingress = {f: load_rows * cols * FORMAT_BITS[f] / BITS_PER_BYTE * clock * HZ_PER_GHZ for f in formats}
    matrix["operand_ingress_bytes_per_s"] = count * max(ingress.values())
    return {
        "name": name, "organization": source, "node": process.name, "logic_library": process.logic_library,
        "requires_region_routing": design.get("requires_region_routing", False), "die_area_mm2": None,
        "logic_area_estimate_mm2": count * bank_area, "compute_area_per_array_mm2": bank_area,
        "compute": [matrix, vector], "array_count": count, "formats": list(formats),
        # The routed vector bank issues at its own vector_rates; an FMA reads three source operands.
        "vector_ingress": {
            "unit": vector["name"], "operation": "fma", "operands_per_operation": FMA_SOURCE_OPERANDS,
            "element_bits": FORMAT_BITS["fp32"],
            "peak_bytes_per_s": count * rates["fma"] * FMA_SOURCE_OPERANDS * FORMAT_BITS["fp32"] / BITS_PER_BYTE
            * clock * HZ_PER_GHZ,
            "derivation": "vector_rates.fma per bank × FMA source operands × FP32 element width × logic clock × banks",
            "scope": vector_data["scope"]},
        "routed_compute_clock": {"clock_ghz": clock, "ceilings_ghz": ceilings,
                                 "binding": [unit for unit, ceiling in ceilings.items() if ceiling == clock],
                                 "mac_pipeline_stages": STOCK_MAC_STAGES},
        "routed_vector_arithmetic": {"precisions": native_arithmetic, "source": vector["source"],
                                     "capture": vector_capture, "replay_manifest": replay_manifest},
        "peak_macs_per_s": {f: count * grid * largest(f, "useful_macs_per_cycle") * clock * HZ_PER_GHZ
                            for f in formats},
        "powered_idle_w": {
            matrix["name"]: count * grid * clock / 1000 * sum(largest(f, "idle_dynamic_pj_per_cycle") for f in formats),
            vector["name"]: count * vector_copies * clock / 1000 * vector_data["idle_dynamic_pj_per_cycle"],
        },
        "arithmetic_recipes": {"exp": {"instructions": recipes["exp"], "operations_per_cycle_per_bank": recipe_rates["exp"],
                                        "source": binding["vector_recipe_source"]}},
        "ingress": {"rows_per_cycle": load_rows, "tile_load_cycles": rows // load_rows, "per_array_bytes_per_s": ingress,
                    "peak_bytes_per_s": {f: count * rate for f, rate in ingress.items()},
                    "scope": "One shifted weight row per routed bank per cycle.",
                    "derivation": "row width in bytes × installed bank clock"},
        "sources": [source, *matrix_captures, vector_capture, *dict.fromkeys([*matrix_manifests, replay_manifest]),
                    binding["vector_recipe_source"]],
        "assumptions": {"memory": "Controller delivery and memory service are accounted for separately.",
                        "logic_area": "Count complete placed matrix and vector cores.",
                        "powered_idle": "Measured idle dynamic energy per clock is scaled to the selected clock."},
    }


def _exact_vector(vector, geometry, energy, issue, copies, dividers):
    """Replace the composed recipe rates with the routed bank's instruction set (see routed_logic_profile)."""
    from vlsr.backends import openroad_vector

    reference, _ = openroad_vector.vector_bank(geometry["vector_lanes"], geometry["vector_dividers"],
                                               geometry["vector_pipeline_registers"], geometry["vector_arithmetic"])
    widths = {"lanes": copies * geometry["vector_lanes"],
              "divider": dividers if dividers is not None else copies * geometry["vector_dividers"]}
    if set(openroad_vector.RESOURCE_FIELDS) != set(widths):
        raise ValueError("routed vector bank: unexpected FPnew resource classes")
    instructions, energies, resources, rates = {}, {}, {}, {}
    for op, entry in reference["instructions"].items():
        # The routed collector prices a reduction step with the add measurement, as at 45 nm.
        own = op if op in energy else "add" if op == "reduce" else None
        if own is None:
            raise ValueError(f"routed vector bank: no measured energy for instruction {op!r}")
        cycles = issue.get(own, entry["issue_cycles"])
        instructions[op] = entry["result_latency_cycles"]
        resources[op] = entry["resource"]
        energies[op] = energy[own]
        rates[op] = widths[entry["resource"]] / cycles
    vector.update({"vector_rates": rates, "energy_pj_per_vector_op": energies, "vector_instructions": instructions,
                   "vector_resources": resources, "vector_resource_width": widths,
                   "flops_per_cycle": 2 * rates["fma"], "energy_pj_per_flop": energies["fma"] / 2})
    vector["assumptions"] = {"vector_instructions": "Cycle latencies and issue resources of the same FPnew RTL "
                             "configuration characterized on Nangate45; issue cycles and energies routed here."}
    return rates
