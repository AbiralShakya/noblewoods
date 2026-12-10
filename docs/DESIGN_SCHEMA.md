# Design configuration

A design file is YAML. Start from a complete [system and workload example](../examples/design/hbm_decode.yaml).

| Field | Purpose |
| --- | --- |
| `hardware` | A named reference system, a hardware mapping, or a hardware YAML path. Use `extends` to start from a reference and override named entries. |
| `workload.model` | A local model configuration path or a public model identifier. Specify `revision` to pin a remote model. |
| `workload.phase` | `prefill` or `decode`. |
| `workload.batch`, `workload.context` | Request count and context length in tokens. |
| `workload.parallelism` | Parallel execution degrees such as `tp` for tensor parallelism. |
| `placement` | Ordered tensor-class placement rules. `level` requires one tier. `levels` specifies an ordered set of eligible tiers. |

Serving graphs declare hardware `pools`, named `stages`, physical `links`, typed `transfers` between stages, and a `schedule`. Each stage assigns a workload and a pool. Each transfer names its producer, consumer, tensor class and link. Any stages that exchange tokens must have compatible token IDs and special-token behavior.

See [serving examples](../examples/serving/README.md) for schedule and transfer examples. Use `--inspect` to inspect a configuration and `--json-out` for machine-readable evaluation results.
