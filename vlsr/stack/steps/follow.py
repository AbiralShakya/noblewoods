"""Following a change: the parts and circuits it can start from, and the chips it can run on."""


def data():
    from vlsr.circuit_parts import BLOCKS
    parts = ("attention", "recurrence", "feed-forward", "experts", "norms and sums", "embedding", "network")
    return {"parts": [[p, p[0].upper() + p[1:]] for p in parts],
            "circuits": [[k, name] for k, name in (("mac:bf16", "Circuit: BF16 multiply-add"), ("mac:int8", "Circuit: INT8 multiply-add"), ("sram", "Circuit: SRAM"), ("lane", "Circuit: vector lane"), ("bus", "Circuit: bus to the SRAM")) if k in BLOCKS],
            "timed": ["mac:bf16", "mac:int8", "sram", "lane"],
            "chips": [["", "The chip file at the right"], ["nvidia_a100_sxm4_80gb", "NVIDIA A100"], ["nvidia_h100_sxm", "NVIDIA H100"], ["nvidia_b200", "NVIDIA B200"], ["google_tpu_v5p", "Google TPU v5p"], ["amd_mi300x", "AMD MI300X"]]}
