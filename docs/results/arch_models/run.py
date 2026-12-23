"""Run points of the mixer study: python run.py CHIP OUT_DIR PHASE:BATCH:CONTEXT:MODEL ...

CHIP is nw45_vlsr, nw7_vlsr or a100. MODEL is a name under configs/ or data/models/. One file a point; a point whose file
exists is skipped. Dies are held at 25 C. Two reports beside the answer are left out, the uncertainty range and the
sensitivity to each stated constant: they rerun the step many times and change no result (tests/test_arch_models.py).
"""
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
import vlsr.asserted  # noqa: E402

A100 = REPO / "examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml"
MIXER = ("attention", "attn", "q_proj", "k_proj", "v_proj", "o_proj", "qk_norm", "rope", "kv_", "k_concat", "q_a", "q_b", "k_b",
         "v_b", "q_absorb", "v_absorb", "indexer", "in_proj", "out_proj", "beta_proj", "forget", "gate_a", "gate_b", "conv1d",
         "gdn", "gated_norm", "state_", "ssm", "qk_", "chunk", "out_gate", "gate_proj", "q_norm")


# Released models that fit neither chip: priced on one chip with its HBM enlarged (vlsr.roofline does the same before it splits
# a step over a rack). A per-token cost of the architecture, not a machine.
TOO_LARGE = ("glm5_3_flash", "kimi_k3_1_pro", "deepseek_v4_1_flash", "deepseek_v4_pro")


def boundary_of_energy(k):
    for boundary, starts in (("compute", ("compute:",)), ("clock", ("clock:",)), ("static", ("static",)),
                             ("hbm", ("memory:hbm", "memory_controller", "link:hbm_attachment", "link:hbm_phy")),
                             ("sram", ("memory:",)), ("on-die links", ("link:", "logic_ingress"))):
        if k.startswith(starts):
            return boundary
    return "other"


def boundary_of_time(k):
    """The boundary behind the engine's per-kernel ``bound_by``."""
    for boundary, starts in (("arrays", ("compute:mxu", "compute:sm_tensor", "attention_blocks", "gemm_tiles", "logic_ingress:mxu")),
                             ("vector", ("compute:", "logic_ingress:", "vector_")),
                             ("hbm", ("memory:hbm", "link:hbm", "gemm_stream", "memory_controller")),
                             ("bus", ("link:",)), ("sram", ("memory:",)), ("memory tail", ("memory_completion",)),
                             ("kernel start", ("kernel_fixed", "launch"))):
        if k.startswith(starts):
            return boundary
    return k


def model_path(name):
    own = HERE / "configs" / name / "config.json"
    return own if own.is_file() else REPO / "data/models" / name / "config.json" if (REPO / "data/models" / name).is_dir() \
        else REPO / "tests/fixtures/hf_configs" / name / "config.json"


def fast_chip(name):
    """The chip spec as shipped with its dies held at 25 C; NAME+folds adds ``choices: {attention_folds: overlapped}``."""
    import yaml
    base, _, folds = name.partition("+")
    spec = yaml.safe_load((REPO / "examples/chips" / f"{base}.yaml").read_text())
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    if folds:
        spec.setdefault("choices", {})["attention_folds"] = "overlapped"
    text = yaml.safe_dump(spec, sort_keys=False)
    path = Path(tempfile.mkdtemp(prefix="arch-models-")) / f"{name}.yaml"
    path.write_text(text)
    return path


class Chip:
    def __init__(self, name, diagnostics=False):
        self.name = name
        self.options = {} if diagnostics else {"estimate_range": False}
        if not diagnostics:
            vlsr.asserted.sensitivities = lambda *a, **k: {}
        if name != "a100":
            from vlsr.chipspec import compile_chip
            self.compiled = compile_chip(fast_chip(name))

    def evaluate(self, model, phase, batch, context):
        if Path(model).parent.name in TOO_LARGE:
            from vlsr.roofline import _enlarged_memory
            with _enlarged_memory():
                return self._evaluate(model, phase, batch, context)
        return self._evaluate(model, phase, batch, context)

    def _evaluate(self, model, phase, batch, context):
        from vlsr.chipspec import runner
        if self.name != "a100":
            return runner.evaluate(self.compiled, model, batch, context, phase, keep_ops=True, options=self.options)
        # As examples/chips/a100_vllm_graph.yaml runs it, with vLLM's sampler and the chunk length a recurrent prefill needs.
        import yaml
        from vlsr.design import evaluate_config
        from vlsr.mappers.base import EvaluationError
        config = {"hardware": yaml.safe_load(A100.read_text()),
                  "workload": {"model": str(model), "phase": phase, "batch": batch, "context": context,
                               "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"),
                               "build": {"gdn_chunk_size": 64, "sampling_implementation": "gumbel_max"}},
                  "options": {"exclude_terms": ["launch"], **self.options}}
        try:
            r = evaluate_config(config, detail="operation_times", config_dir=A100.parent)
        except (EvaluationError, ValueError) as e:
            return {"feasible": False, "error": f"{type(e).__name__}: {e}"}
        res = r["results"]
        tokens = batch * (context if phase == "prefill" else 1)
        per = {k: v * int(res.get("chips") or 1) / tokens for k, v in (res.get("energy_by_component") or {}).items()}
        return {"feasible": bool(res.get("feasible", True)), "tokens_per_s": res.get("tokens_per_s"), "error": None,
                "energy_j_per_token": sum(per.values()) or None, "step_time_s": res.get("step_time_s"),
                "energy_j_per_token_by_component": per, "ops": runner._ops(r["report"])}


def is_mixer(op):
    leaf = op["name"].split(".", 1)[-1]
    leaf = leaf.split(".", 1)[-1] if leaf[:1] == "p" and leaf[1:2].isdigit() else leaf
    return op["name"].startswith("L") and leaf.startswith(MIXER) and not leaf.startswith(("attn_residual", "attn_hc", "attn_res"))


def summary(r):
    """The step by boundary, for all of it and for the mixers alone."""
    out = {k: r.get(k) for k in ("feasible", "error", "tokens_per_s", "energy_j_per_token", "step_time_s")}
    ops = r.get("ops") or []
    for part, chosen in (("step", ops), ("mixer", [o for o in ops if is_mixer(o)])):
        bound, circuit, hbm, energy = defaultdict(float), defaultdict(float), 0.0, defaultdict(float)
        for o in chosen:
            bound[boundary_of_time(str(o["bound_by"]))] += o["time_s"]
            circuit[str(o["bound_by"])] += o["time_s"]
            hbm += (o.get("bytes_by_level") or {}).get("hbm", 0.0)
            for k, v in (o.get("energy_by_component") or {}).items():
                energy[boundary_of_energy(k)] += v
        out[part] = {"time_s": sum(bound.values()), "time_s_by_boundary": dict(bound), "time_s_by_circuit": dict(circuit),
                     "hbm_bytes": hbm, "switching_energy_j": dict(energy)}
    by_boundary = defaultdict(float)
    for k, v in (r.get("energy_j_per_token_by_component") or {}).items():
        by_boundary[boundary_of_energy(k)] += v
    out["energy_j_per_token_by_boundary"] = dict(by_boundary)
    out["mixer_kernels"] = sorted({o["name"].split(".", 1)[-1] for o in ops if is_mixer(o)})
    out["layers"] = [{k: o.get(k) for k in ("name", "kind", "time_s", "bound_by")} for o in ops
                     if o["name"].startswith(("L0.", "L1.", "L3."))]
    return out


def main(chip_name, out, points):
    from vlsr.engine_behaviour import ENGINE_BEHAVIOUR
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    chip = Chip(chip_name)
    for point in points:
        phase, batch, context, model = point.split(":")
        path = out / f"{chip_name}_{model}_{phase}_b{batch}_{context}.json"
        if path.exists():
            continue
        start = time.time()
        row = {"chip": chip_name, "model": model, "phase": phase, "batch": int(batch), "context": int(context),
               "enlarged_memory": model in TOO_LARGE, "engine_behaviour": ENGINE_BEHAVIOUR,
               **summary(chip.evaluate(str(model_path(model)), phase, int(batch), int(context)))}
        path.write_text(json.dumps(row, separators=(",", ":"), default=str) + "\n")
        print(path.stem, row["tokens_per_s"], str(row["error"])[:90] if row["error"] else "", f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
