"""Which part to double on nw45_vlsr, per token mixer: the classic roofline's answer, a three-limit answer by hand, and VLSR's.
python chip_levers.py OUT.json LEVER MIXER:BATCH [MIXER:BATCH ...]     LEVER: base, arrays2, vector2, hbm4, a4v128, a6v96, a4v64

One layer of docs/results/arch_models/configs/<mixer>, decode, 4,096 tokens of context; only the mixer's own kernels are counted. Dies at 25 C, no HotSpot.
"""
import json
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "docs/results/arch_models")]
import run as study  # noqa: E402  (docs/results/arch_models/run.py)

LEVERS = {"base": (), "arrays2": (("compute", "arrays", "count", 16), ("compute", "vector", "banks_per_array", 4)),     # the die keeps its vector lanes
          "vector2": (("compute", "vector", "banks_per_array", 16),), "hbm4": (("memory", "hbm", "stacks", 4),),
          # inside one die: fewer arrays, more vector banks (base is 8 arrays x 8 banks = 64 banks)
          "a4v128": (("compute", "arrays", "count", 4), ("compute", "vector", "banks_per_array", 32)),
          "a6v96": (("compute", "arrays", "count", 6), ("compute", "vector", "banks_per_array", 16)),
          "a4v64": (("compute", "arrays", "count", 4), ("compute", "vector", "banks_per_array", 16))}


def chip(lever):
    from vlsr.chipspec import compile_chip
    spec = yaml.safe_load((REPO / "examples/chips/nw45_vlsr.yaml").read_text())
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    spec["choices"]["attention_folds"] = "overlapped"
    for *path, key, value in LEVERS[lever]:
        node = spec
        for p in path:
            node = node[p]
        node[key] = value
    return compiled(spec)


def compiled(spec):
    from vlsr.chipspec import compile_chip
    path = Path(tempfile.mkdtemp(prefix="vlsr-mixers-")) / "chip.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    out = study.Chip.__new__(study.Chip)
    out.name, out.options, out.compiled = "nw45", {"estimate_range": False}, compile_chip(path)
    study.vlsr.asserted.sensitivities = lambda *a, **k: {}
    return out


def one_layer(mixer):
    config = json.loads((study.HERE / "configs" / mixer / "config.json").read_text())
    config["text_config"].update(num_hidden_layers=1, layer_types=["full_attention"])
    path = Path(tempfile.mkdtemp(prefix="vlsr-mixers-")) / mixer / "config.json"
    path.parent.mkdir()
    path.write_text(json.dumps(config))
    return str(path)


def main(out, lever, points):
    result, c = {}, chip(lever)
    for point in points:
        mixer, batch = point.split(":")
        s = study.summary(c.evaluate(one_layer(mixer), "decode", int(batch), 4096))
        m = s["mixer"]
        result[f"{lever}/{mixer}/{batch}"] = {"mixer_us": m["time_s"] * 1e6, "by_boundary_us": {k: v * 1e6 for k, v in m["time_s_by_boundary"].items()},
                                              "error": s["error"], "feasible": s["feasible"]}
        print(lever, mixer, batch, round(m["time_s"] * 1e6, 1), {k: round(v * 1e6, 1) for k, v in m["time_s_by_boundary"].items()}, s["error"] or "", flush=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
