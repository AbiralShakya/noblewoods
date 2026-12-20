from noblewoods.kernel_counts import counts

SPEC = {"rules": [{"match": r"experts\.(gate_up|down)(\.rest)?", "per": "instances"},
                  {"match": r"experts\.select", "per": "experts", "kernels": 3},
                  {"fuse": "state_decay|kv_mem|delta", "kernels": 1}]}


def test_per_expert_loop_and_fusion():
    names = ["L0.experts.select", "L0.experts.gate_up", "L0.experts.gate_up.rest", "L0.state_decay", "L0.kv_mem",
             "L1.state_decay", "L0.rmsnorm"]
    c = counts(names, [1, 6, 2, 1, 1, 1, 1], [8, 0, 0, 0, 0, 0, 0], SPEC)
    assert c == [24.0, 6.0, 2.0, 1.0, 0.0, 1.0, None]
