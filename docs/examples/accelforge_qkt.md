# AccelForge example: QK^T of one Qwen3 decode attention head

This example follows one attention score product, S = Q K^T, from the
Hugging Face model configuration through AccelForge and into the JSON that
`noblewoods design --detail --json-out` writes. Every block below is the
unedited output of the command in [Reproduce](#reproduce); long records are
trimmed only where a `[... trimmed ...]` marker says so.

## Workload and hardware

| Item | Value |
| --- | --- |
| Model | Qwen3-0.6B, `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` ([`tests/fixtures/hf_configs/qwen3_0p6b/config.json`](../../tests/fixtures/hf_configs/qwen3_0p6b/config.json)) |
| Attention shape | 28 layers, 16 query heads, 8 KV heads (2 query heads per KV head), `head_dim` 128 |
| Phase | decode, batch 1, context 4096 (one new token attends to 4096 cached keys) |
| Parallelism | tensor parallel 4: each rank holds 4 query heads and 2 KV heads |
| Hardware | `fabric_hbm` reference design: 8 weight-stationary banks of 64 x 64 PEs per rank (64 x 32 active columns at bf16), bank-local SRAM (`local`), on-die SRAM (`sram`), HBM3 (`hbm`) |
| Precision | weights int8, activations int8, KV cache bf16; the attention products run in bf16 with fp32 scores |

Configuration: [`accelforge_qkt.yaml`](accelforge_qkt.yaml).

For one decode token and one KV head the score product is

    S[m, k] = sum over d of Q[m, d] * K[k, d]

with m = the 2 query heads that share the KV head, k = cached key position
and d = head dimension (128). The KV cache of this rank (2 KV heads x 4096
positions x 128 x 2 bytes x K and V = 4 MiB) is resident in the on-die `sram`
tier; the query vector arrives from `hbm`.

The attention planner prices several schedules and keeps the fastest. Here it
selects split-KV attention: the 4096 keys are cut into 4 shards of 1024 keys,
each shard runs QK^T, softmax and PV independently and exports a partial
maximum, sum and output, and a merge step combines the shards. One AccelForge
problem describes one KV head (both of its query heads) on one 1024-key shard.
Noble Woods evaluates it once and multiplies its counts by the 2 KV heads x 4
shards = 8 tiles of the rank.

## Reproduce

From the repository root, with the base package installed (AccelForge 1.0.567,
see [AccelForge](../backends/ACCELFORGE.md)):

```bash
PYTHONPATH=. python docs/examples/accelforge_qkt.py
```

[`accelforge_qkt.py`](accelforge_qkt.py) runs
`noblewoods design docs/examples/accelforge_qkt.yaml --detail --json-out FILE`,
records each AccelForge problem the attention planner evaluates, keeps the one
behind the selected tile of layer `L0`, and prints that problem, what
AccelForge returns for its `QK` einsum, and the matching records of the JSON.
Add `--json-out qkt.json` to keep the full JSON (about 37 MB with `--detail`).
The run takes 15 to 20 s and about 0.5 GB of memory on a laptop.

```text
# Qwen/Qwen3-0.6B:decode | decode | batch 1 | context 4096 | tp 4 | hardware fabric_hbm
# 28 AccelForge attention problems evaluated; showing the one behind L0.attention
```

The run evaluated 28 distinct joined attention problems: full-row and
online candidates for tiles of 1 and 2 query heads, and split-KV candidates
with 1024- and 2048-key shards for 2-head tiles. Layers with the same
shapes reuse a solved plan instead of evaluating it again.

## 1. What Noble Woods hands to AccelForge

[`noblewoods/mappers/attention.py`](../../noblewoods/mappers/attention.py)
(`_joined_tile`) builds one AccelForge `Spec` for the whole attention tile: a
workload of einsums, an architecture, and an explicit mapping. AccelForge
evaluates that mapping (`Spec.evaluate_mapping`); it does not search for one.

### Einsums, ranks and the QK tensors

```text
===== AccelForge workload: einsums, ranks, QK tensors
{
 "einsums": [
  "CastQ",
  "QK",
  "ScoreScale",
  "Maximum",
  "Exponential",
  "Summation",
  "CastProbability",
  "PV",
  "ExportPartialMax",
  "ExportPartialSum",
  "ExportPartialOutput"
 ],
 "iteration_space_shape": {
  "m": "0 <= m < 2",
  "k": "0 <= k < 1024",
  "d": "0 <= d < 128",
  "v": "0 <= v < 128"
 },
 "QK": [
  {
   "tensor": "QHeld",
   "projection": {
    "M": "m",
    "D": "d"
   },
   "output": false,
   "bits_per_value": 16
  },
  {
   "tensor": "K",
   "projection": {
    "K": "k",
    "D": "d"
   },
   "output": false,
   "bits_per_value": 16
  },
  {
   "tensor": "S",
   "projection": {
    "M": "m",
    "K": "k"
   },
   "output": true,
   "bits_per_value": 32
  }
 ]
}
```

- `QK` is the score product. Its inputs are `QHeld` (the query, converted from
  int8 to bf16 by `CastQ` and held in bank SRAM) and `K` (the cached keys);
  its output is `S` (fp32 scores). The projections name the ranks each tensor
  is indexed by: `QHeld[m, d]`, `K[k, d]`, `S[m, k]`.
- The same problem lists the rest of the attention tile in execution order:
  scaling, maximum, exponential, sum, probability cast, `PV`, and the three
  partial-state exports of the split-KV schedule.
- `iteration_space_shape` gives the tile: 2 query heads x 1024 keys x 128
  head dimension (x 128 value dimension for `PV`).

### Architecture (the storage levels)

```text
===== AccelForge architecture (outermost first; capacities in bits)
{"node": "Memory", "name": "Home1", "size": 134217728, "bits_per_action": {"read": 1, "write": 1}}
{"node": "Memory", "name": "Home2", "size": 412316860416, "bits_per_action": {"read": 1, "write": 1}}
{"node": "Memory", "name": "Scratch", "size": 1999168, "bits_per_action": {"read": 1, "write": 1}}
{"node": "Memory", "name": "Fold", "size": 1999168, "bits_per_action": {"read": 1, "write": 1}, "bits_per_value": {"S": 32, "CurrentOutput": 32}}
{"node": "Container", "name": "Array", "spatial": [{"name": "Rows", "fanout": 64}, {"name": "Cols", "fanout": 32}]}
{"node": "Memory", "name": "Register", "size": 16, "bits_per_action": {"read": 1, "write": 1}}
{"node": "Compute", "name": "Engine"}
```

| AccelForge node | Noble Woods tier or unit | Holds in this tile |
| --- | --- | --- |
| `Home1` | `sram` (memory index 1), 16 MiB | `K`, `V` (KV cache) |
| `Home2` | `hbm` (memory index 2), 48 GiB | `Q`, partial max, sum and output exported by each shard |
| `Scratch` | `local` bank SRAM, free bytes per bank | `QHeld`, `S` and the softmax intermediates |
| `Fold` | `local` bank SRAM, same budget | partial sums of a contraction folded over array rows (`S` at 32 bits) |
| `Array` | one bank's array, 64 rows x 32 active bf16 columns | spatial fanout: rows reduce over `d`, columns cover keys `k` |
| `Register` | the PE's stationary-operand register, 16 bits | one bf16 `K` value |
| `Engine` | MAC (in `QK`, `PV`) or vector unit (other einsums) | compute |

`Home<i>` is the tensor's home tier, named by its index in the hardware's
memory list. Every memory declares `bits_per_action: 1`, so every storage
count AccelForge returns is in bits. Energy, latency and area of every action
are zero (`_UNPRICED_ACTION` and `_UNPRICED_COMPONENT` in
[`noblewoods/mappers/accelforge.py`](../../noblewoods/mappers/accelforge.py)):
AccelForge counts, Noble Woods prices.

### Mapping

```text
===== AccelForge mapping: shared storage nodes, outermost first
{"node": "Storage", "component": "Home1", "tensors": ["K", "V"]}
{"node": "Storage", "component": "Home2", "tensors": ["Q", "PartialMax", "PartialSum", "PartialOutput"]}
{"node": "Storage", "component": "Scratch", "tensors": ["CurrentMax", "CurrentOutput", "CurrentSum", "E", "P", "QHeld", "S", "Scaled"]}
```

```text
===== AccelForge mapping: the QK branch of the Sequential node, outermost first
{"node": "Temporal", "rank_variable": "k", "tile_shape": 32}
{"node": "Storage", "component": "Fold", "tensors": ["S"]}
{"node": "Temporal", "rank_variable": "d", "tile_shape": 64}
{"node": "Spatial", "name": "Rows", "component": "Array", "rank_variable": "d", "tile_shape": 1}
{"node": "Spatial", "name": "Cols", "component": "Array", "rank_variable": "k", "tile_shape": 1}
{"node": "Storage", "component": "Register", "tensors": ["K"]}
{"node": "Temporal", "rank_variable": "m", "tile_shape": 1}
{"node": "Compute", "component": "Engine", "einsum": "QK"}
```

The `QK` branch is a weight-stationary schedule: keys step through the array
32 columns at a time (`k` tile 32, so 1024 / 32 = 32 column folds), the
128-deep reduction is split into 2 row folds of 64 (`d` tile 64) with partial
sums kept in `Fold`, each PE keeps one `K` value in `Register`, and the 2
query rows (`m`) stream past it.

## 2. What AccelForge returns

`Spec.evaluate_mapping()` returns a `Mappings` object. Noble Woods reads two
things from it: `resource_usage()`, where any value above 1 means the tile
does not fit and is rejected, and `actions(per_einsum=True, per_tensor=True)`,
a dictionary keyed by `(einsum, component, tensor, action)`. Counts are bits
for memories and operations for `Engine`.

```text
===== AccelForge return: Mappings.actions(per_einsum=True, per_tensor=True), QK keys (einsum, component, tensor, action) -> count
[["QK", "Register", "K", "read"], 4194304.0]
[["QK", "Register", "K", "write"], 2097152.0]
[["QK", "Home1", "K", "read"], 2097152.0]
[["QK", "Home1", "K", "write"], 0.0]
[["QK", "Scratch", "QHeld", "read"], 131072.0]
[["QK", "Scratch", "QHeld", "write"], 0.0]
[["QK", "Fold", "S", "read"], 131072.0]
[["QK", "Fold", "S", "write"], 131072.0]
[["QK", "Scratch", "S", "read"], 0.0]
[["QK", "Scratch", "S", "write"], 65536.0]
[["QK", "Engine", "None", "compute"], 262144.0]
```

```text
===== AccelForge return: Mappings.resource_usage() (fraction of capacity or fanout)
{
 "Fold": 0.0010244261612830938,
 "Register": 1.0,
 "Home1": 0.015625,
 "Array Rows": 1.0,
 "Array Cols": 1.0,
 "Scratch": 0.06559528763965809,
 "Home2": 1.9868214925130207e-08
}
```

Each count checks by hand:

| Key | Count | Derivation |
| --- | ---: | --- |
| `Engine compute` | 262,144 | 2 queries x 1024 keys x 128 = MACs of the tile |
| `Home1 K read` | 2,097,152 | 1024 keys x 128 x 16 bits: each key value read once from `sram` |
| `Register K write` | 2,097,152 | each key value loaded once into a stationary register |
| `Register K read` | 4,194,304 | each held key value used by both query heads (2 x 2,097,152) |
| `Scratch QHeld read` | 131,072 | 2 x 128 x 16 bits of query, streamed once per column fold (x 32) |
| `Fold S write` / `read` | 131,072 each | 2 x 1024 fp32 partial scores = 65,536 bits, twice: the 128-deep reduction runs as 2 row folds |
| `Scratch S write` | 65,536 | the final 2 x 1024 fp32 scores, written once |

## 3. What Noble Woods writes with `--json-out`

[`noblewoods/mappers/online_attention.py`](../../noblewoods/mappers/online_attention.py)
(`build_online_attention`, called by `split_attention.py` for split-KV
schedules) turns the returned dictionary into native actions:

- `Home<i>` becomes the tier name (`sram`, `hbm`); `Scratch` and `Fold` both
  become the bank-local tier (`local`).
- `storage` is `resident` for a tensor read from or written to its home
  tier, `register` for the stationary register, and `workspace` otherwise,
  including the partial records a split-KV shard exports to `hbm`; `Engine` becomes `Mac` in `QK`
  and `PV` and `Vector` elsewhere.
- each count is multiplied by the tiles that share the plan (here 2 KV heads
  x 4 key shards = 8) and attributed to the IR operation that owns the
  einsum (`QK` belongs to `L0.qk`).

The evaluator then prices these counts as the JSON's own model notes state:
bits moved x (tier pJ/bit + link pJ/bit along the path), plus DRAM page
activation and precharge where stated, MACs x pJ/MAC of the format, and
element operations x pJ/op. Time comes from the tile's array cycles and from each
tier's and link's service rate for its traffic.

### Top-level keys

`report` is written only with `--detail`; it holds one record per scheduled
kernel in `report.ops`.

```text
===== Noble Woods JSON: top-level keys
"hardware"
"kind"
"results"
"workload"
"constraints"
"latency"
"fixed_operation_time"
"comparison_scope"
"cost_proxy"
"cost_missing"
"report"
"options"
"option_overrides"
"diagnostics"
"estimate_range"
```

### The fused attention kernel

`L0.qk` is a member of the fused kernel `L0.attention` (convert, QK, softmax,
PV). Time (`time_s`, `terms_s`, in seconds) and energy (`energy_j`,
`energy_by_component`, in joules) are reported for the fused kernel as a
whole.

```text
===== Noble Woods JSON: report.ops[name=L0.attention] summary
{
 "name": "L0.attention",
 "kind": "fused",
 "ops": [
  "L0.attn_operand_convert",
  "L0.qk",
  "L0.softmax",
  "L0.pv"
 ],
 "mapper": "accelforge",
 "units": [
  "mxu",
  "vpu"
 ],
 "compute_fmt": "bf16",
 "flops": 8503808.0,
 "time_s": 2.4168209559310852e-05,
 "energy_j": 4.438929569369348e-05,
 "bound_by": "compute:mxu",
 "terms_s": {
  "compute:vpu": 5.402564102564102e-06,
  "compute:mxu": 1.2943589743589744e-05,
  "logic_ingress:mxu": 1.3948717948717948e-06,
  "memory:hbm": 2.5175415800415804e-07,
  "memory:local": 1.99325e-06,
  "memory:sram": 2.048e-06,
  "link:hbm_attachment": 1.5192307692307692e-08,
  "link:logic_controller_to_bank": 6.124852767962308e-08,
  "memory_completion": 1.3417976028105446e-07
 },
 "bytes_by_level": {
  "hbm": 20224.0,
  "local": 1735328.0,
  "sram": 4194304.0
 },
 "energy_by_component": {
  "compute:mxu": 2.5877364885913598e-05,
  "compute:vpu": 7.315056e-07,
  "memory:hbm": 7.24283559842916e-07,
  "memory_controller:hbm": 5.083815536119983e-09,
  "link:logic_controller_to_bank": 1.729309745767326e-07,
  "link:hbm_attachment": 9.420799999999999e-08,
  "memory:local": 3.1735470047072463e-06,
  "memory:sram": 1.361037185311687e-05
 }
}
```

### Tile plan and native actions of `L0.qk`

```text
===== Noble Woods JSON: report.ops[name=L0.attention].tile_plans: tile, grid, QK operands
{
 "tile": {
  "query": 1,
  "key": 1024,
  "head": 2
 },
 "grid": {
  "query": 1,
  "key": 4,
  "head": 2,
  "key_shards": 4
 },
 "operands": {
  "QHeld": "L0.softmax.QHeld",
  "K": "L0.kv",
  "S": "buf.attn_scores"
 }
}
```

```text
===== Noble Woods JSON: report.ops[name=L0.attention].tile_plans.native_actions with stage L0.qk
{"component": "Mac", "storage": "compute", "operand": null, "action": "compute", "count": 2097152.0, "unit": "operations", "stage": "L0.qk"}
{"component": "Register", "storage": "register", "operand": "K", "action": "read", "count": 33554432.0, "unit": "bits", "stage": "L0.qk"}
{"component": "Register", "storage": "register", "operand": "K", "action": "write", "count": 16777216.0, "unit": "bits", "stage": "L0.qk"}
{"component": "local", "storage": "workspace", "operand": "QHeld", "action": "read", "count": 1048576.0, "unit": "bits", "stage": "L0.qk"}
{"component": "local", "storage": "workspace", "operand": "S", "action": "read", "count": 1048576.0, "unit": "bits", "stage": "L0.qk"}
{"component": "local", "storage": "workspace", "operand": "S", "action": "write", "count": 1572864.0, "unit": "bits", "stage": "L0.qk"}
{"component": "sram", "storage": "resident", "operand": "K", "action": "read", "count": 16777216.0, "unit": "bits", "stage": "L0.qk"}
```

Relation to the AccelForge counts above (x 8 tiles):

| Native action | AccelForge source | Count |
| --- | --- | ---: |
| `Mac compute` | `Engine compute` 262,144 x 8 | 2,097,152 MACs |
| `Register K read` / `write` | 4,194,304 / 2,097,152 x 8 | 33,554,432 / 16,777,216 bits |
| `sram K read` (resident) | `Home1 K read` 2,097,152 x 8 | 16,777,216 bits (2 MiB: the whole K cache of the rank) |
| `local QHeld read` | `Scratch QHeld read` 131,072 x 8 | 1,048,576 bits |
| `local S read` | (`Fold S read` 131,072 + `Scratch S read` 0) x 8 | 1,048,576 bits |
| `local S write` | (`Fold S write` 131,072 + `Scratch S write` 65,536) x 8 | 1,572,864 bits |

### Analytical floor of `L0.qk`

Beside the mapped schedule, the JSON records the analytical floor of each
member: a lower bound on its time from the bytes and MACs it must move and
the installed rates, conditional on its stated input and output boundaries
(see [Physical floors](../backends/PHYSICAL_FLOORS.md)). For QK^T in this decode step the floor is
set by reading the K cache from `sram` (2 MiB at 2.048 TB/s = 1.024 us); the
MACs alone would take 0.33 us. The trimmed `hbm` and link entries carry
the 512 B int8 query of the rank's 4 heads.

```text
===== Noble Woods JSON: report.ops[name=L0.attention].physical_floor.members[L0.qk]
{
 "seconds": 1.024e-06,
 "limiting_resource": "memory:sram:read",
 "resources": {
  [... trimmed: 36 lines (memory:hbm:read, memory:hbm:shared, link:logic_controller_to_bank:read, link:logic_controller_to_bank:write, link:logic_controller_to_bank:shared, link:hbm_attachment:read) ...]
  "memory:sram:read": {
   "required_work": 2097152.0,
   "work_unit": "B",
   "ceiling_per_s": 2048000000000.0,
   "seconds": 1.024e-06
  },
  [... trimmed: 6 lines (memory:sram:shared) ...]
  "compute:mxu:mac": {
   "required_work": 2097152.0,
   "work_unit": "MAC",
   "ceiling_per_s": 6389760000000.0,
   "seconds": 3.282051282051282e-07
  }
 }
}
```

The console of the same run summarizes the mapping as
`Attention mapping 28 AccelForge fused` and `Split-KV softmax 28 fused`.
