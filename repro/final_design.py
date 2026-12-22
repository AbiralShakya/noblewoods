"""Final design (Chapter 4.7 redesign + weight prefetch + pipelined divider + port converters), Qwen4-35B-A3B decode, context as the packaging example, batch 1 and 16.

Self-contained port of the study runners (dossier/scripts/mbu_run.py, qwen4_circuits/scripts/qc_run.py,
chapters/scripts/ch4_sim_022.py): the redesign's die edits are applied to the design mapping and to the logic
generator exactly as there. Inputs in repro/inputs. usage: python final_design.py OUT.json [batches...]"""
import copy, json, sys, time
from pathlib import Path
import vlsr
import vlsr.logic as lg
import vlsr.packaging_compare as pc
import vlsr.design as design_mod

REPO = Path(__file__).resolve().parents[1]
IN = Path(__file__).resolve().parent / "inputs"
HAND = json.loads((IN / "ch4_hand_022.json").read_text())
EXP_UNIT = json.loads((IN / "ch4_exp_unit.json").read_text())["simulator_inputs"]
CIRC = json.loads((IN / "circuits.json").read_text())
MODEL = str(IN / "model_qwen4_redesign" / "config.json")
P = dict(arrays=8, vl=1, div=64, cvt=128)

_vb = lg.vector_bank
def vb(*a, **k):
    row, src = _vb(*a, **k)
    row = copy.deepcopy(row)
    banks = 32 * P["vl"] // P["arrays"]
    for f in ("vector_lanes", "vector_dividers"):
        row[f] *= banks
    for f in ("core_area_um2", "cell_area_um2", "leakage_w", "idle_pj_per_cycle", "idle_internal_pj_per_cycle"):
        row[f] *= banks
    for rec in row["recipes"].values():
        rec["ideal_results_per_cycle"] *= banks
    u = EXP_UNIT; lanes = row["vector_lanes"]
    row["instructions"]["exp"] = {"resource": "lanes", "issue_cycles": 1,
                                  "result_latency_cycles": u["latency_cycles"], "dynamic_pj": u["energy_pj_per_result"]}
    row["recipes"].pop("exp", None)
    row["core_area_um2"] += lanes * u["area_um2"]; row["cell_area_um2"] += lanes * u["area_um2"]
    row["leakage_w"] += lanes * u["leakage_w"]
    return row, src
lg.vector_bank = vb

_lp = lg.logic_profile
def lp(*a, **k):
    p = _lp(*a, **k)
    m = p["compute"][0]
    m["fold_pipelining"] = "pipelined"; m["partial_sum_unit"] = None
    m["area_mm2"] += m["count"] * HAND["accumulator"]["area_mm2_per_array"]
    p["logic_area_estimate_mm2"] += m["count"] * HAND["accumulator"]["area_mm2_per_array"]
    n = 16; clk = p["matrix"]["clock_ghz"] * 1e9; rows = m["shape"][0]
    m["weight_load_rows_per_cycle"] = n; m["weight_load_mode"] = "broadcast"
    ing = p["ingress"]; ing["rows_per_cycle"] = n; ing["tile_load_cycles"] = rows // n
    ing["per_array_bytes_per_s"] = {f: v * n for f, v in ing["per_array_bytes_per_s"].items()}
    ing["peak_bytes_per_s"] = {f: v * n for f, v in ing["peak_bytes_per_s"].items()}
    cnt = m["count"]
    byfmt = {f: cnt * (ing["per_array_bytes_per_s"][f] + rows * {"int8": 1, "bf16": 2}[f] * clk) for f in ing["per_array_bytes_per_s"]}
    m["operand_ingress_bytes_per_s_by_format"] = byfmt; m["operand_ingress_bytes_per_s"] = max(byfmt.values())
    bc = HAND["broadcast"]
    w = {f: bc["write_pj_per_weight"][f] for f in m["stationary_write_energy_pj"]}
    m["stationary_write_energy_pj"] = dict(w); m["weight_load_pj_per_pe"] = dict(w)
    m["area_mm2"] += cnt * bc["area_mm2_per_array"][str(n)]
    p["logic_area_estimate_mm2"] += cnt * bc["area_mm2_per_array"][str(n)]
    return p
lg.logic_profile = lp

def mutate(d):
    d["workload"]["model"] = MODEL
    hw = d["hardware"]
    next(t for t in hw["tiers"] if t["name"] == "hbm")["instances"] = 2
    hw["dies"][0]["controller_length_mm"] = 7.25
    hw["logic"]["array_count"] = P["arrays"]
    d.setdefault("options", {})["weight_prefetch"] = {"source": "hbm", "staging": "sram"}
    hw["logic"]["vector_circuits"] = {"pipelined_divider": dict(CIRC["pipelined_divider"], count=P["div"]),
                                      "port_converters": dict(CIRC["port_converters"], count=P["cvt"])}

_orig = pc._design
def _design(*a, **k):
    d = _orig(*a, **k); mutate(d); return d
pc._design = _design

def run(batch):
    t = time.time()
    row = pc.evaluate_point(str(REPO / "examples/design/packaging/interposer_25d.yaml"), "decode", "shared", None, batch)
    return {"batch": batch, "contraction_mapper": row.get("contraction_mapper"), "feasible": row.get("feasible"),
            "tokens_per_s": row.get("tokens_per_s"), "energy_j_per_token": row.get("energy_j_per_token"),
            "error": row.get("error"), "wall_s": time.time() - t, "vlsr": vlsr.__file__}

if __name__ == "__main__":
    out = Path(sys.argv[1]); batches = [int(x) for x in sys.argv[2:]] or [1, 16]
    rows = [run(b) for b in batches]
    out.write_text(json.dumps(rows, indent=1, default=str)); print(json.dumps(rows, default=str))
