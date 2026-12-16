"""Build a bank from whole routed circuits and their checked activity windows."""

from math import floor

from noblewoods.backends.openroad_vector import FMA_SOURCE_OPERANDS
from noblewoods.backends.openroad import STOCK_MAC_STAGES
from noblewoods.evaluate import BITS_PER_BYTE, HZ_PER_GHZ
from noblewoods.ir import FORMAT_BITS
from noblewoods.process_nodes import process_evidence


def routed_logic_profile(process, name, design, formats, count, area_budget):
    binding = process.routed_compute
    evidence = process_evidence(process.name)
    matrix_data = {fmt: evidence[binding["matrix"][fmt]] for fmt in formats}
    vector_data = evidence[binding["vector"]]
    rows, cols = binding["rows"], binding["cols"]
    load_rows = binding["load_rows_per_cycle"]
    ceilings = {f"Gemmini {fmt.upper()}": row["route"]["period_ns"] ** -1 for fmt, row in matrix_data.items()}
    ceilings["FPnew vector bank"] = vector_data["route"]["period_ns"] ** -1
    clock = min(ceilings.values())
    matrix_area = sum(row["route"]["core_um2"] for row in matrix_data.values()) / 1e6
    vector_area = vector_data["route"]["core_um2"] / 1e6
    bank_area = matrix_area + vector_area
    if area_budget is not None:
        count = floor(area_budget / bank_area)
        if not count:
            raise ValueError(f"logic.compute_area_budget_mm2 must fit one {bank_area:g} mm² routed bank")
    count = count or design["default_banks"]

    def largest(fmt, field):
        return max(window[field] for window in matrix_data[fmt]["activity"])

    source = binding["source"]
    matrix = {
        "name": "mxu", "kind": "systolic", "count": count, "shape": [rows, cols],
        "freq_ghz": clock, "rate_ceiling_ghz": clock, "executes": ["matmul"],
        "mapper": "analytic", "dataflow": "weight_stationary", "fold_pipelining": "pipelined",
        "macs_per_pe_per_cycle": {f: largest(f, "useful_macs_per_cycle") / (rows * cols) for f in formats},
        "accumulator_fmt": {f: "int32" if f == "int8" else "fp32" for f in formats},
        "energy_pj_per_mac": {f: largest(f, "incremental_energy_pj_per_mac") for f in formats},
        "weight_load_pj_per_pe": {f: largest(f, "incremental_weight_load_pj_per_word") for f in formats},
        "stationary_write_energy_pj": {f: largest(f, "incremental_weight_load_pj_per_word") for f in formats},
        "weight_load_rows_per_cycle": load_rows, "weight_load_mode": "shift_chain",
        "area_mm2": count * matrix_area,
        "leakage_w": count * sum(largest(f, "active_leakage_w") for f in formats),
        "source": source, "assumptions": {"clock": "All installed blocks run at the slowest demonstrated period."},
    }

    op_data = vector_data["activity"]
    evidence_energy = {op: max(group[op][1] for group in op_data.values()) for op in op_data["real"]}
    issue = vector_data["issue_cycles"]
    recipes = binding["vector_operations"]
    rates = {op: 1 / sum(issue[part] for part in parts) for op, parts in recipes.items()}
    costs = {op: sum(evidence_energy[part] for part in parts) for op, parts in recipes.items()}
    vector = {
        "name": "vpu", "kind": "vector", "count": count, "freq_ghz": clock, "rate_ceiling_ghz": clock,
        "executes": ["vector", "gather"], "flops_per_cycle": 2 * rates["fma"], "vector_rates": rates,
        "energy_pj_per_vector_op": costs, "energy_pj_per_flop": costs["fma"] / 2,
        "area_mm2": count * vector_area, "leakage_w": count * vector_data["idle_leakage_w"],
        "source": source, "assumptions": {"vector_rates.exp": binding["vector_recipe_source"]},
    }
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
        "peak_macs_per_s": {f: count * largest(f, "useful_macs_per_cycle") * clock * HZ_PER_GHZ for f in formats},
        "powered_idle_w": {
            matrix["name"]: count * clock / 1000 * sum(largest(f, "idle_dynamic_pj_per_cycle") for f in formats),
            vector["name"]: count * clock / 1000 * vector_data["idle_dynamic_pj_per_cycle"],
        },
        "arithmetic_recipes": {"exp": {"instructions": recipes["exp"], "operations_per_cycle_per_bank": rates["exp"],
                                        "source": binding["vector_recipe_source"]}},
        "ingress": {"rows_per_cycle": load_rows, "tile_load_cycles": rows // load_rows, "per_array_bytes_per_s": ingress,
                    "peak_bytes_per_s": {f: count * rate for f, rate in ingress.items()},
                    "scope": "One shifted weight row per routed bank per cycle.",
                    "derivation": "row width in bytes × installed bank clock"},
        "sources": [source, binding["vector_recipe_source"]],
        "assumptions": {"memory": "Controller delivery and memory service are accounted for separately.",
                        "logic_area": "Count complete placed matrix and vector cores.",
                        "powered_idle": "Measured idle dynamic energy per clock is scaled to the selected clock."},
    }
