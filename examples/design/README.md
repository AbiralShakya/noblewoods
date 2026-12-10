# Example designs

Run a complete system and workload with `noblewoods design examples/design/hbm_decode.yaml` from the source checkout. Each YAML file points to a local model configuration. Copy the YAML beside the original or update the model path when moving it.

| Example | Physical decision |
| --- | --- |
| `hbm_decode.yaml` | Logic die connected to lateral HBM through a silicon interposer. |
| `direct_dram_decode.yaml` | DRAM directly bonded to a logic die with independent local SRAM. |
| `carrier_hbm_decode.yaml` | HBM and allocated SRAM on an active bonded I/O carrier. |
| `package_scaleup_decode.yaml` | Logic ranks communicate through both intra-package and inter-package links. |
| `lpddr_prefill.yaml` | Board LPDDR sizing and prefill scheduling. |
| `staged_hbm_decode.yaml` | An explicit, reserved bank-local SRAM staging buffer for the HBM path. |
| `wafer_decode.yaml` | Exploratory SRAM wafer layout with physically charged wire paths between region banks and the collective gateway. |

The HBM, direct DRAM, carrier, package scale-up and staged HBM decode examples use Llama 3.2 1B, batch 1, a 4096-token context and tensor parallelism of four. Compare `hbm_decode.yaml` and `staged_hbm_decode.yaml` to see the effect of reserving and using staging SRAM. The direct DRAM design changes capacity, attachment and energy parameters together. The exploratory wafer example uses Llama 3.1 8B at a 4096-token context. It illustrates SRAM residency and routed service in a 45 nm design. Hardware performance comparisons require a compiled placement and characterized router. Use `--inspect` to check the physical budgets and `--json-out` to save the evaluated paths and denominators.

These examples use causal memory timing. The console reports whether the
completion paths are complete and names any controller, request route or
memory-port timings still needed. Add `--detail` with `--json-out` for each
operation's first and last beat bounds. [Memory path completion](../../docs/backends/MEMORY_COMPLETION.md)

The design command searches native tile plans for supported contractions and
reports them beside the analytical floor. The `causal_attention.yaml` example
runs a single 16-token attention head on the HBM reference hardware with keys
and values placed in HBM. Its operation table declares the key reduction,
zero-offset causal mask and tensor formats. Run
`noblewoods design examples/design/causal_attention.yaml --detail`. See
[AccelForge plans](../../docs/backends/ACCELFORGE.md).

To compare a design with and without split-KV attention, copy it and add
`options: {mapper_options: {attention_split: disabled}}`. Both runs then use
the same hardware, workload and evaluator.

The hardware references choose the compact physical pipeline. To replay the paired buffered implementation, set `hardware: {extends: fabric_hbm, timing_pipeline: buffered}` in the same design and retain its workload. The timing report identifies hardware stages that still lack characterization. [Memory path timing](../../docs/backends/MEMORY_COMPLETION.md)
