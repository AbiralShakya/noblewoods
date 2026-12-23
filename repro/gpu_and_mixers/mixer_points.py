"""The prototype mixers on a chip. python mixer_points.py OUT.json h100|nw45 BATCH MIXER [MIXER ...]    One layer, decode at 4,096 tokens, fp32 state, mixer kernels only."""
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import new_mixers  # noqa: E402
from gpu_points import config, point  # noqa: E402

new_mixers.install()


def main(out, where, batch, names):
    folder, result = tempfile.mkdtemp(prefix="vlsr-mixers-"), {}
    if where == "nw45":
        import chip_levers
        chip = chip_levers.chip("base")
    for name in names:
        kind = name.split("_r")[0] if name.startswith("mamba3") else name
        args = new_mixers.SIZES["mamba3 rank " + name.split("_r")[1] if name.startswith("mamba3") else name]
        model = config(folder, name, num_hidden_layers=1, intermediate_size=2048, vlsr_swap={"mixer": {"type": kind, **args}})
        if where == "h100":
            r = point("nvidia_h100_sxm", model, "decode", batch, 4096, {"state": "fp32"}, overrides={"fusion.patterns": ["attention", "gemm_epilogue", "norm", "open_core"],
                      "fusion.overlap.open_core": True})
            ops = [] if "error" in r else [(k["name"], k["s"], k["bound"], k["hbm"]) for k in r["kernels"]]
        else:
            r = chip.evaluate(model, "decode", batch, 4096)
            ops = [(o["name"], o["time_s"], o["bound_by"], (o.get("bytes_by_level") or {}).get("hbm", 0)) for o in r.get("ops") or []]
        rows = [o for o in ops if o[0].startswith("L0.") and not any(x in o[0] for x in ("mlp", "input_norm", "post_attn", "residual_add"))]
        by = defaultdict(float)
        for n, s, bound, _ in rows:
            by[bound] += s * 1e6
        core = [o for o in rows if "_proj" not in o[0]]
        result[name] = {"mixer_us": sum(o[1] for o in rows) * 1e6, "core_us": sum(o[1] for o in core) * 1e6, "bound_us": dict(by), "core": [(o[0], o[1] * 1e6, o[2]) for o in core],
                        "error": r.get("error")}
        print(where, batch, name, "mixer", round(result[name]["mixer_us"], 1), "core", round(result[name]["core_us"], 1), [(c[0][3:], round(c[1], 1), c[2]) for c in result[name]["core"]], str(r.get("error") or "")[:300], flush=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:])
