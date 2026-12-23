"""Mamba-3, RWKV-7 and ReplaySSM as the engine now has them. python engine_mixers.py OUT.json h100|nw45 USERS CASE [CASE ...]

One layer 2,048 wide, decode at 4,096 tokens, fp32 state, the mixer's kernels only. CASE is a key of CASES."""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import yaml  # noqa: E402
from gpu_points import REPO, config, point  # noqa: E402

M3 = dict(type="mamba3", heads=64, width=64, state=128)
M2 = dict(type="mamba2", n_heads=64, head_dim=64, state_size=128, n_groups=1, conv_kernel=4, chunk_size=128)
GDN = dict(type="gdn", n_qk_heads=16, n_v_heads=16, k_head_dim=128, v_head_dim=128, conv_kernel=4)
REPLAY = {"recurrent_replay_window": 16}
MATRIX = {**REPLAY, "recurrent_replay_products": "matrix"}
CASES = {"mamba3_r1": ({**M3, "rank": 1}, {}), "mamba3_r4": ({**M3, "rank": 4}, {}), "mamba3_r4_matrix": ({**M3, "rank": 4, "products": "matrix"}, {}),
         "mamba3_r1_matrix": ({**M3, "rank": 1, "products": "matrix"}, {}), "rwkv7": (dict(type="rwkv7", heads=32, width=64), {}),
         "mamba2": (M2, {}), "mamba2_replay": (M2, REPLAY), "mamba2_replay_matrix": (M2, MATRIX), "gdn": (GDN, {}), "gdn_replay": (GDN, REPLAY), "gdn_replay_matrix": (GDN, MATRIX)}
STATE = ("open_", "ssm", "ssm_step", "ssm_update", "ssm_replayed", "ssm_flush", "gdn", "state_", "replay_", "qk_gates")


def main(out, where, users, names):
    folder, result = tempfile.mkdtemp(prefix="vlsr-mixers-"), {}
    for name in names:
        mixer, build = CASES[name]
        model = config(folder, name, num_hidden_layers=1, intermediate_size=2048, vlsr_swap={"mixer": mixer})
        if where == "h100":
            r = point("nvidia_h100_sxm", model, "decode", users, 4096, {"state": "fp32"}, overrides={"fusion.patterns": ["attention", "gemm_epilogue", "norm", "open_core", "gdn_recurrent", "ssm"],
                      "fusion.overlap.open_core": True, "fusion.overlap.gdn_recurrent": True, "fusion.overlap.ssm": True}, mapper="analytic", **build)
            ops = [] if "error" in r else [(k["name"], k["s"], k["bound"]) for k in r["kernels"]]
        else:
            import chip_levers
            spec = yaml.safe_load((REPO / "examples/chips/nw45_vlsr.yaml").read_text())
            spec["thermal"], spec["choices"] = {"mode": "fixed", "junction_c": 25}, {**spec["choices"], **build}
            chip = chip_levers.compiled(spec)
            r = chip.evaluate(model, "decode", users, 4096)
            ops = [(o["name"], o["time_s"], o["bound_by"]) for o in r.get("ops") or []]
        rows = [o for o in ops if o[0].startswith("L0.") and not any(x in o[0] for x in ("mlp", "input_norm", "post_attn", "residual_add"))]
        core = [o for o in rows if o[0][3:].startswith(STATE) and "_proj" not in o[0]]
        result[name] = {"mixer_us": sum(o[1] for o in rows) * 1e6, "state_kernels_us": sum(o[1] for o in core) * 1e6, "kernels": [(o[0][3:], round(o[1] * 1e6, 2), o[2]) for o in rows], "error": r.get("error")}
        print(where, users, name, f"mixer {result[name]['mixer_us']:.1f} us, state {result[name]['state_kernels_us']:.1f} us", [(c[0][3:], round(c[1] * 1e6, 1), c[2]) for c in core], str(r.get("error") or "")[:300], flush=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:])
