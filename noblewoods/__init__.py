"""noblewoods: 45nm BSIM4-to-Dual-Roofline co-design engine for AI accelerators."""

from workloads.models import (
    ModelSummary,
    OperatorWorkload,
    build_dense_baseline,
    build_inkling_2_mini,
    build_qwen4_35b_a3b,
    build_training_step_workload,
    from_cuda_graph_json,
    from_hf_config,
    from_torch_fx,
)
from workloads.roofline_bridge import (
    evaluate_cluster_collective_step,
    evaluate_model_on_tile,
    solve_pareto_accelerators,
)

__all__ = [
    "ModelSummary",
    "OperatorWorkload",
    "build_dense_baseline",
    "build_inkling_2_mini",
    "build_qwen4_35b_a3b",
    "build_training_step_workload",
    "from_cuda_graph_json",
    "from_hf_config",
    "from_torch_fx",
    "evaluate_model_on_tile",
    "evaluate_cluster_collective_step",
    "solve_pareto_accelerators",
]
