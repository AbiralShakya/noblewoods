# Vector execution sources

The registered characterization boundary instantiates the following source snapshots. The files retain their upstream notices.

| Source | Revision | Role | License |
| --- | --- | --- | --- |
| [OpenHW CVFPU](https://github.com/openhwfoundation/cvfpu/tree/e02e0ad8d9871d0ac3ba032151d9049141a2ea27) | `e02e0ad8d9871d0ac3ba032151d9049141a2ea27` | FPnew datapath and the OpenC910 divider and square-root integration | Solderpad 0.51, Apache 2.0 for T-Head files, Solderpad 2.1 for Wally leading-zero logic |
| [PULP common_cells](https://github.com/pulp-platform/common_cells/tree/1281545696eb3fcba50ec5b4275993476a3c710e) | `1281545696eb3fcba50ec5b4275993476a3c710e` | CVFPU's pinned register macros, priority tree and leading-zero count | Solderpad 0.51 |
| [PULP Ara](https://github.com/pulp-platform/ara/tree/56f1008049d98915a39aa068c1d3d0b6d9d25668) | `56f1008049d98915a39aa068c1d3d0b6d9d25668` | SIMD ALU and multiplier | Solderpad 0.51 |
| [PULP CVA6](https://github.com/pulp-platform/cva6/tree/99eac9a649001bdf5b8f9da52e0ca73d5c48db1c) | `99eac9a649001bdf5b8f9da52e0ca73d5c48db1c` | Ara's pinned RISC-V package and dependencies, including the AXI package shipped with that snapshot | Solderpad 0.51 and 2.0, Apache 2.0, BSD |
| [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines/tree/60cd7990b5ac254523f973e01747bb89e1a1a3a2/math/aarch64/advsimd/la) | `60cd7990b5ac254523f973e01747bb89e1a1a3a2` | Range-reduction constants and polynomial coefficients in the [exponential recipes](../../../noblewoods/vector_recipes.py) | MIT |

CVFPU's vendored OpenC910 and OpenE906 origins are identified in the respective lock files. The OpenE906 source supports the optional FP32 divider elaboration branch. The characterized configuration selects the OpenC910 branch.

The synthesis flow translates SystemVerilog with [sv2v 0.0.13](https://github.com/zachjs/sv2v/releases/tag/v0.0.13). RTL simulation uses the original SystemVerilog. Gate simulation uses functional cell models derived from the Nangate45 Liberty file. The software instruction sequences use binary32 rounding at each floating-point instruction boundary.
