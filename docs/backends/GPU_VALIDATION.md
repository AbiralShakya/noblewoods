# GPU timing checks

The scoped hardware profiles use vendor sources for the [A100 PCIe](../../validation/gpu/design/a100_pcie_80gb.yaml) and [RTX 3070](../../validation/gpu/design/rtx3070.yaml). The estimated external-memory service time is compared with modeled transferred bytes divided by the rate in an independent 1 GiB streaming-read measurement. Profiler kernel-sum differences are descriptive. They also reflect unresolved effects such as cache behavior, occupancy and launch overhead.

The [A100 observations](../../data/gpu_validation/a100_pcie_80gb.json) and [RTX 3070 observations](../../data/gpu_validation/rtx3070.json) are tables derived from recorded BF16 decode measurements, with seconds as the timing unit. They include the source record identifiers and archive digests. A null profiler time means that the corresponding trace was unavailable. These reused rows support timing sanity checks within their stated scope.
