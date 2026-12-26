"""A row of data/host/memory_prompt_times.yaml: python repro/memory_prompt_times.py qwen3_8b nvidia_a100_sxm4_80gb 32768. Minutes to an hour."""
import sys
import tempfile

from vlsr import memory_tiers
from vlsr.ideas.circuits import _resolved
from vlsr.split_step import StepEdit, _simulate

if __name__ == "__main__":
    name, preset, context = sys.argv[1], sys.argv[2], int(sys.argv[3])
    model, chip = _resolved(name, preset)
    with tempfile.TemporaryDirectory() as folder:
        whole = _simulate(memory_tiers._longer(model, context, folder), chip, StepEdit(), dict(phase="prefill", batch=1, context=context, build=None, options=None, precision=None))[0]["summary"]
    print(f"  - {{model: {name}, chip: {preset}, context: {context}, seconds: {whole['step_time_s']:.4f}, joules: {whole['step_energy_j']:.1f}}}")
