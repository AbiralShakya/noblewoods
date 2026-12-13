"""45 nm compute organizations for the design-space study.

Published accelerators anchor the organization. The clock, matrix area and energy come from
this repository's Nangate45 characterization. A physical package supplies a separate memory
hierarchy and fabric. None of these profiles describes a commercial chip's performance.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math
from typing import Any

from noblewoods.backends import openroad, openroad_vector
from noblewoods.ir import FORMAT_BITS
from noblewoods.expert_study import study_catalog
from noblewoods.presets import HW_DIR
from noblewoods.process_nodes import process_node
from noblewoods.spec import load_yaml
from noblewoods.evaluate import BITS_PER_BYTE, HZ_PER_GHZ

_GROQ_PIPELINE = "https://arxiv.org/abs/2206.11062"
_EXECUTION = HW_DIR.parent / "fabric" / "execution.yaml"
_DEFAULT_EXPONENTIAL_ISSUE = "software_fp32"


@lru_cache
def _profile_catalog():
    return load_yaml(HW_DIR.parent / "fabric" / "logic.yaml")


def logic_profile_inputs():
    """Authored architecture choices and their implementation assumptions."""
    catalog = _profile_catalog()
    return {**catalog["profiles"], "geometry": catalog["geometry"]}


def logic_profiles():
    """Names and citations for the available local compute organizations."""
    return {name: {"description": profile["organization"], "source": profile["source"]}
            for name, profile in _profile_catalog()["profiles"].items()}


def exponential_issue_profiles():
    """Declared software lowering for vector exponential operations."""
    profiles = {**load_yaml(_EXECUTION)["exponential_issue"], **study_catalog()["exponential_issue"]}
    return {
        name: {**issue, "results_per_lane_per_cycle": _exp_per_lane(issue)}
        for name, issue in profiles.items()
    }


def _exp_per_lane(issue):
    if "sequence" in issue:
        return 1 / sum(issue["sequence"].values())
    return issue["exp_results_per_cycle"] / issue["fp32_results_per_cycle"]


def logic_profile(name: str, *, array_count: int | None = None,
                  compute_area_budget_mm2: float | None = None,
                  formats: Sequence[str] = ("int8", "bf16"),
                  exponential_issue: str = _DEFAULT_EXPONENTIAL_ISSUE,
                  process=None) -> dict[str, Any]:
    """Build raw ``HardwareSpec.compute`` mappings and an auditable per-chip intake budget.

    ``array_count`` overrides the number of independent banks. ``compute_area_budget_mm2``
    selects the largest whole number of banks fitting the supplied compute-only silicon area.
    The accumulator, bulk SRAM, interface circuitry, and NoC require additional area. The
    default mixed precision tile reserves independent INT8 and BF16 MAC paths, sized for
    half-rate BF16. Both paths use the same modeled clock and never execute concurrently.
    """
    catalog = _profile_catalog()
    profiles, geometry = catalog["profiles"], catalog["geometry"]
    if not isinstance(name, str) or name not in profiles:
        raise ValueError(f"unknown logic profile {name!r}; choose from {sorted(profiles)}")
    execution = load_yaml(_EXECUTION)
    issue_profiles = {**execution["exponential_issue"], **study_catalog()["exponential_issue"]}
    if not isinstance(exponential_issue, str) or exponential_issue not in issue_profiles:
        raise ValueError(f"unknown logic.exponential_issue {exponential_issue!r}; choose from {sorted(issue_profiles)}")
    issue = issue_profiles[exponential_issue]
    design = profiles[name]
    rows, default_count = design["rows"], design["default_banks"]
    organization, source = design["organization"], design["source"]
    if (not isinstance(formats, Sequence) or isinstance(formats, (str, bytes)) or not formats
            or any(f not in ("int8", "bf16") for f in formats) or len(set(formats)) != len(formats)):
        raise ValueError("logic.formats must be a nonempty list of distinct int8 and/or bf16 formats")
    formats = tuple(formats)
    if array_count is not None and (type(array_count) is not int or array_count < 1):
        raise ValueError("array_count must be a positive integer")
    if array_count is not None and compute_area_budget_mm2 is not None:
        raise ValueError("give either array_count or compute_area_budget_mm2")

    if compute_area_budget_mm2 is not None and (
            type(compute_area_budget_mm2) not in (int, float) or not 0 < compute_area_budget_mm2 < math.inf):
        raise ValueError("logic.compute_area_budget_mm2 must be a finite positive number")

    process = process or process_node("freepdk45", "hardware.dies.node")
    if process.routed_compute:
        from noblewoods.process_routed_logic import routed_logic_profile

        return routed_logic_profile(process, name, design, formats, array_count, compute_area_budget_mm2)
    platform = process.openroad_platform
    cols = rows
    nominal_clock = geometry["mixed_clock_ghz"] if "bf16" in formats else geometry["int8_clock_ghz"]
    bank, energy_source = openroad_vector.vector_bank()
    clock = min(nominal_clock, 1000 / bank["certified_period_ps"])
    rows_per_cycle = rows // geometry["load_cycles"]
    format_columns = {"int8": cols, "bf16": cols // 2}
    pe_variants = {"int8": "single_cycle", "bf16": "pipelined"}
    estimates = {f: openroad.array_estimate(platform, f, rows, format_columns[f], clock, pe=pe_variants[f])
                 for f in formats}
    lanes_per_bank = bank["vector_lanes"]
    vector_banks = math.ceil(cols / geometry["columns_per_vector_lane"] / lanes_per_bank)
    vector_lanes = vector_banks * lanes_per_bank
    vector_area = vector_banks * bank["core_area_um2"] / 1e6
    vector_leakage = vector_banks * bank["leakage_w"]
    matrix_area = sum(e["area_mm2"] for e in estimates.values())
    bank_area = matrix_area + vector_area
    if compute_area_budget_mm2 is not None:
        if compute_area_budget_mm2 < bank_area:
            raise ValueError(f"compute_area_budget_mm2 must fit at least one {bank_area:.5g} mm² compute bank")
        count = math.floor(compute_area_budget_mm2 / bank_area)
    else:
        count = array_count or default_count

    matrix_assumptions = {
        "rate_ceiling_ghz": "All execution routes share the specified clock. This design allocates no higher clock mode.",
        "freq_ghz": ("The shared tile clock is bounded by the selected matrix rate and the routed vector bank. "
                     "Clock closure of the full tile and its broadcast input ports requires a placed design."),
        "weight_load_rows_per_cycle": (
            f"Design allocates {rows_per_cycle} independent {cols * 8}-bit bank broadcasts per cycle, for four "
            "cycles per stationary tile. Bank taps, double buffering and the local crossbar are architectural "
            "provisions with a finite port width. OpenROAD characterized the smaller shift-chain slices."),
        "weight_load_pj_per_pe": (
            "Routed register/one pitch shift energy per stored weight is a broadcast-write proxy. The BF16 value "
            "is normalized to the array's INT8 column count because there are half as many physical BF16 lanes. "
            "Additional row-broadcast routing, clock loading and fanout could increase this term."),
        "area_mm2": ("Sum of the routed or extrapolated INT8 and BF16 path areas. Extra row broadcast, weight "
                     "buffering, clock, NoC, accumulation SRAM and link area are outside this fitted matrix area."),
    }
    register_write_pj = {
        fmt: openroad.load_pe_characterization(platform, fmt, pe=pe_variants[fmt])["weight_shift_pj_per_pe"]
        for fmt in formats
    }
    matrix_assumptions["stationary_write_energy_pj"] = (
        "Routed register and one pitch shift energy per actual write. Use it with the written operand values "
        "in a mapped tile. Additional row broadcast fanout and clock loading could increase this term."
    )
    matrix = {
        "name": "mxu", "kind": "systolic", "count": count, "shape": [rows, cols], "freq_ghz": clock,
        "rate_ceiling_ghz": clock,
        "macs_per_pe_per_cycle": {f: format_columns[f] / cols for f in formats},
        "accumulator_fmt": {f: "int32" if f == "int8" else "fp32" for f in formats},
        "energy_pj_per_mac": {f: estimates[f]["energy_pj_per_mac_dynamic"] for f in formats},
        "weight_load_pj_per_pe": {fmt: register_write_pj[fmt] * format_columns[fmt] / cols for fmt in formats},
        "stationary_write_energy_pj": register_write_pj,
        "area_mm2": count * matrix_area,
        "leakage_w": count * sum(e["leakage_w"] for e in estimates.values()),
        "executes": ["matmul"], "mapper": "analytic", "dataflow": "weight_stationary",
        "fold_pipelining": "pipelined", "split_reduction": False,
        "weight_load_rows_per_cycle": rows_per_cycle, "weight_load_mode": "broadcast",
        "source": f"{organization} ({source}). " + " ".join(e["source"] for e in estimates.values()),
        "assumptions": matrix_assumptions,
    }
    reference_matrix, vector = execution["matrix_emulation"], execution["reference_vector"]
    instructions = bank["instructions"]
    vector_energy = {op: instructions[op]["dynamic_pj"]
                     for op in ("fma", "add", "mul", "compare", "reduce", "div")}
    vector_energy["convert"] = instructions["float_to_bf16"]["dynamic_pj"]
    vector_energy.update({op: bank["recipes"][op]["dynamic_pj"] for op in ("exp", "rotate", "rsqrt")})
    energy_basis = (f"{energy_source} Incremental dynamic energy per result of the characterized four-lane bank. "
                    "Reduction uses the routed add instruction; generic conversion uses FP32 to BF16. "
                    "Exponential, rotation and reciprocal square root sum their characterized instruction recipes.")
    vector["energy_pj_per_vector_op"] = vector_energy
    vector["energy_pj_per_flop"] = vector_energy["fma"] / 2
    if "bf16" in formats:
        matrix["emulates"] = reference_matrix["emulates"]
        matrix["energy_pj_per_vector_op"] = {op: vector_energy[op] for op in ("convert", "add")}
        matrix_assumptions["emulates"] = reference_matrix["assumptions"]["emulates"]
        matrix_assumptions["energy_pj_per_vector_op"] = energy_basis
    rates = {}
    for op in ("fma", "add", "mul", "compare", "reduce", "div", "convert"):
        instruction = instructions["float_to_bf16" if op == "convert" else op]
        width = bank[openroad_vector.RESOURCE_FIELDS[instruction["resource"]]]
        rates[op] = vector_banks * width / instruction["issue_cycles"]
    rates.update({op: vector_banks * bank["recipes"][op]["ideal_results_per_cycle"]
                  for op in ("exp", "rotate", "rsqrt")})
    rates["exp"] = min(rates["exp"], vector_lanes * _exp_per_lane(issue))
    vector.update(count=count, freq_ghz=clock, rate_ceiling_ghz=clock,
                  area_mm2=vector_area * count, leakage_w=vector_leakage * count,
                  flops_per_cycle=2 * rates["fma"], vector_rates=rates)
    exp_per_lane = rates["exp"] / vector_lanes
    vector["source"] = f"Design: replicate {vector_banks} routed vector banks per tile. {energy_source}"
    vector["assumptions"] = {}
    vector["assumptions"].update(
        area_mm2="Sum of the routed vector bank core footprints.",
        leakage_w="Sum of the characterized vector bank static leakage.",
        freq_ghz="The shared tile clock is limited by the characterized vector-bank period and selected matrix clock.",
        rate_ceiling_ghz="The vector lanes share the fixed clock domain of the matrix arrays, without a boost mode.",
        energy_pj_per_vector_op=energy_basis,
    )
    vector["assumptions"]["vector_rates.exp"] = (
        f"{issue['source']} The installed routed FPnew recipe also bounds independent issue."
    )

    clock_hz = clock * HZ_PER_GHZ
    per_array_ingress = {f: rows_per_cycle * format_columns[f] * FORMAT_BITS[f] / BITS_PER_BYTE * clock_hz
                         for f in formats}
    # Matrix input is the sum of occupied bank ports; the mapper can reduce it for sparse/output-limited waves.
    matrix["operand_ingress_bytes_per_s"] = count * max(per_array_ingress.values())
    matrix_assumptions["operand_ingress_bytes_per_s"] = (
        "Aggregate lane rate from the configured load rows, active format width and clock. Only uncapped bank traffic "
        "can use the whole array port; the physical controller fabrics are modeled separately.")

    return {
        "name": name, "organization": organization, "requires_region_routing": design.get("requires_region_routing", False), "node": process.name, "logic_library": process.logic_library,
        "die_area_mm2": None, "logic_area_estimate_mm2": count * bank_area,
        "compute_area_per_array_mm2": bank_area, "array_count": count, "formats": list(formats),
        "compute": [matrix, vector],
        "powered_idle_w": {vector["name"]: count * vector_banks * clock / 1000 * bank["idle_pj_per_cycle"]},
        "peak_macs_per_s": {f: count * rows * format_columns[f] * clock_hz for f in formats},
        "exponential_issue": {
            "profile": exponential_issue, "unit": vector["name"], "banks_per_rank": count, "clock_ghz": clock,
            "kind": issue["kind"],
            "operations_per_cycle_per_vector_lane": exp_per_lane,
            "operations_per_cycle_per_bank": vector["vector_rates"]["exp"],
            "operations_per_s_per_rank": count * vector["vector_rates"]["exp"] * clock_hz,
            "scope": "Nominal installed ceiling across all vector banks.",
            "source": vector["assumptions"]["vector_rates.exp"],
        },
        "vector_ingress": {
            "unit": vector["name"], "operation": "fma",
            "operands_per_operation": openroad_vector.FMA_SOURCE_OPERANDS, "element_bits": FORMAT_BITS["fp32"],
            "peak_bytes_per_s": count * vector["vector_rates"]["fma"] * openroad_vector.FMA_SOURCE_OPERANDS
            * FORMAT_BITS["fp32"] / BITS_PER_BYTE * clock_hz,
            "derivation": "vector_rates.fma per tile × FMA source operands × FP32 element width × logic clock × tiles",
            "scope": "Each issuing FPnew FMA lane reads its three FP32 source operands per cycle, the rate the "
                     "vector compute model issues at."},
        "ingress": {"rows_per_cycle": rows_per_cycle, "tile_load_cycles": rows // rows_per_cycle,
                    "per_array_bytes_per_s": per_array_ingress,
                    "peak_bytes_per_s": {f: count * rate for f, rate in per_array_ingress.items()},
                    "scope": "Local stationary weight input. Peak is the sum of occupied arrays' ports.",
                    "derivation": "rows per cycle × effective columns × format bytes × logic clock × active arrays"},
        "sources": [source, geometry["source"], _GROQ_PIPELINE],
        "assumptions": {
            **geometry["assumptions"],
            "memory": "Each array consumes the weights for its own output tile. A placement must provide local "
                      "SRAM banks and stage or distribute tensors across tiles before claiming aggregate bandwidth.",
            "logic_area": "Matrix paths and replicated routed vector cores. Add accumulator, SRAM and fabric area separately.",
            "powered_idle": "Characterized vector idle energy per cycle at the installed shared clock.",
        },
    }
