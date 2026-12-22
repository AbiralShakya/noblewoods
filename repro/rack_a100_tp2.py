"""The A100 rack sweep, from the simulator's own tensor-parallel run on the four-GPU NVLink board.

usage (from the repository root, with AccelForge):    python repro/rack_a100_tp2.py

One 80 GB A100 does not hold Qwen4-35B-A3B, so the one-chip step of the sweep comes from a run on two:

    vlsr run --hw examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml --model examples/chips/qwen4_35b_a3b_config.json \\
        --phase decode --batch 16 --seq 4096 --tp 2 --mapper accelforge --exclude-terms launch \\
        --build sampling_implementation=gumbel_max

The launch term is left out and the sampler is one Gumbel-max pass because the run stands for vLLM with CUDA graphs
(examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml). Each GPU's compute is the step less its interconnect time, and the one-chip equivalent is twice that: the ideal split the
rack model applies, in reverse. Writes data/rack/sim_a100_hgx4_tp2.json (the run's step and collectives, which
tests/test_rack.py compares with the rack model), one entry of data/rack/one_chip.json and
data/rack/sweep_a100_hgx4_tp2_decode.json. The preset's NV4 board states no link energy, so the rows have none."""
import collections
import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

from rack_sweep import CONTEXT, MODELS, ROOT, plan_rows, write_rows

from vlsr import cli, rack, strict_json
from vlsr.engine_behaviour import tag

CHIP, LABEL, TP, BATCH, MAPPER = "a100_hgx4_tp2", "Qwen4-35B-A3B", 2, 16, "accelforge"
SYSTEM = "examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml"
RUN = ["run", "--hw", SYSTEM, "--model", f"examples/chips/{MODELS[LABEL]}", "--phase", "decode", "--batch", str(BATCH),
       "--seq", str(CONTEXT), "--tp", str(TP), "--mapper", MAPPER, "--exclude-terms", "launch",
       "--build", "sampling_implementation=gumbel_max"]


def simulate():
    """The evaluator's report of the run."""
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(ROOT):
        out = Path(folder) / "run.json"
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main([*RUN, "--json-out", str(out)])
        if code:
            raise SystemExit(f"vlsr {' '.join(RUN)}: exit code {code}")
        return json.loads(out.read_text())["results"][0]["report"]


def main():
    report = simulate()
    groups = collections.defaultdict(lambda: [0, 0.0])
    for op in report["ops"]:
        if op.get("kind") == "collective":
            group = groups[re.sub(r"^L\d+\.", "", op["name"])]
            group[0] += 1
            group[1] += op["time_s"]
    step, network = report["step_time_s"], report["time_by_component"]["interconnect"]
    folder = ROOT / "data" / "rack"
    rack.write_atomic(folder / f"sim_{CHIP}.json", strict_json.dumps(
        {"command": "vlsr " + " ".join(RUN), "tp": TP, "chips": report["chips"], "step_s": step, "interconnect_s": network,
         "time_by_component": report["time_by_component"],
         "collectives": {name: {"count": count, "seconds": seconds} for name, (count, seconds) in sorted(groups.items())},
         "mapper": MAPPER}, indent=1) + "\n")

    one = {"chip": CHIP, "feasible": True, "infeasible": None, "phase": "decode", "step_s": TP * (step - network),
           "tokens_per_step": BATCH, "energy_j_per_step": None, "static_w": None, "power_w": None, "mapper": MAPPER,
           "derived_from": f"simulator TP={TP} run: per-chip compute (step - interconnect) x {TP}"}
    model = ROOT / "examples" / "chips" / MODELS[LABEL]
    path = folder / "one_chip.json"
    key = (f"{CHIP}@{rack._identity(ROOT / SYSTEM).split('@')[1]}|{rack._identity(model)}|decode|b{BATCH}|c{CONTEXT}|"
           f"{MAPPER}{tag()}-b{rack.BASELINE_VERSION}")
    store = rack._read_store(path) if path.is_file() else {}
    store = {name: row for name, row in store.items() if row["chip"] != CHIP} | {key: one}
    rack.write_atomic(path, json.dumps(store, indent=1, sort_keys=True))
    print(f"{CHIP}: step {step * 1e3:.3f} ms, network {network * 1e3:.3f} ms, one-chip equivalent {one['step_s'] * 1e3:.3f} ms")
    write_rows(f"sweep_{CHIP}_decode.json", plan_rows(LABEL, rack.model_shape(str(model)), one))


if __name__ == "__main__":
    sys.exit(main())
