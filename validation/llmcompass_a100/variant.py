"""Write an A100 preset variant with declared measured inputs (launch per kernel, sustained matmul efficiency,
interconnect per-step latency, per-op kernel counts). usage from python: write(path, c_t, c_v, eff, L, counts, note)."""
import re
from pathlib import Path
import os
BASE = Path(os.environ.get("A100_BASE", str(Path.home() / "vlsr-report/nw_release/vlsr/presets/hw/real/nvidia_a100_sxm4_80gb.yaml")))

def write(path, c_t, c_v, eff, L, counts, note):
    s = BASE.read_text()
    src = f'"{note}"'
    asserted = "asserted:\n"
    for unit, c in (("sm_tensor", c_t), ("sm_fp32", c_v), ("sm_sfu", c_v)):
        if c is not None:
            asserted += f"  compute.{unit}.launch_overhead_us:\n    value: {c}\n    scope: compute.{unit}\n    source: {src}\n"
    out, unit = [], None
    for line in s.split("\n"):
        m = re.match(r"^  - name: (\w+)", line)
        if m: unit = m.group(1)
        if line.strip().startswith("launch_overhead_us: null") and unit in ("sm_tensor", "sm_fp32", "sm_sfu"):
            c = c_t if unit == "sm_tensor" else c_v
            if c is not None:
                ind = line[:len(line) - len(line.lstrip())]
                line = f"{ind}launch_overhead_us: {c}   # MEASURED (fit): {note}"
                if unit == "sm_tensor" and eff is not None:
                    line += f"\n{ind}mapper: calibrated\n{ind}efficiency: {{matmul: {eff}}}   # MEASURED (fit): sustained cuBLAS fp16 GEMM efficiency"
        if line.strip().startswith(("latency_us: 5.19", "latency_us: 10.38")) and L is not None:
            ind = line[:len(line) - len(line.lstrip())]
            line = f"{ind}latency_us: {L}   # MEASURED (fit, per link; replaces half of Yao's 10.38 us NCCL ring step for NVSwitch): {note}"
        out.append(line)
    s = "\n".join(out)
    s = s.replace("\nname: nvidia_a100_sxm4_80gb", "\n" + asserted + "name: nvidia_a100_sxm4_80gb", 1)
    if counts:
        rules = "".join(f'      - {{match: "{k}", kernels: {v}}}\n' for k, v in counts.items())
        s = s.replace("\nmeta:\n", f"\nmeta:\n  kernel_counts:\n    source: {src}\n    rules:\n{rules}", 1)
    Path(path).write_text(s)
