# Timeloop mapper

`vlsr/mappers/timeloop.py` registers the mapper `"timeloop"`, which uses Timeloop to map
matmul ops onto a systolic or tensor-core unit. Select it with `evaluate(..., mapper="timeloop")`,
`ComputeUnit.mapper: timeloop`, or `hw.meta.mapper`. `vlsr.run.verify_mapper` uses it to spot-check
the analytic mapper.

Vector ops, gathers and collectives keep the evaluator's own models. When this mapper receives one of
them, it delegates to `analytic`.

Whether Timeloop is the *default* for matmuls is the evaluator's call (`DEFAULT_PREFERENCE` in
`vlsr/mappers/base.py`). It is currently `analytic` everywhere, so that results do not depend on
which tools are installed.

**Mappers count, VLSR prices.** Timeloop returns cycles and the reads, fills and updates per
storage level per dataspace. The adapter turns these into bytes per VLSR memory level per tensor
(`MappingResult.accesses`). The evaluator then charges each byte the level's array energy plus the
energy of every link on the level's path, both from our circuit models. Timeloop's own energy numbers
are never reported. Accelergy is not used; see "Install".

## Install

> `scripts/install_timeloop.sh`, described here, is not part of this repository. To use this mapper, build the pinned
> commit below or use the official image, then set `VLSR_TIMELOOP_BIN`. VLSR's default mapper needs neither.

`scripts/install_timeloop.sh [PREFIX]` (default `/opt/timeloop`) built a pinned Timeloop from source on
Ubuntu 22.04 or 24.04. It follows the builder stage of the official
`Accelergy-Project/accelergy-timeloop-infrastructure` Dockerfile and uses the Timeloop commit that
repository pins:

| component | version | where from |
|---|---|---|
| Timeloop | `NVlabs/timeloop@32370826fdf1aa3c8deb0c93e6b2a2fc7cf053aa` (2025-06-09, `v3.0.3-378`) | `src/timeloop` submodule of accelergy-timeloop-infrastructure@6e6186f9 (2025-10-14) |
| barvinok, with bundled isl and polylib | 0.41.8, sha256 `cc40feee5a882ea9fbaee696b303f377e9c46b2321831303480bed1adb8eca3a` | barvinok.sourceforge.io (the version of the infrastructure's builder stage) |
| NTL | 11.5.1 | Ubuntu `libntl-dev`, the version the infrastructure builds |
| libconfig++, yaml-cpp, boost, ncurses | distro | apt |

* **Source changes.** The only change is dropping `-Werror`: GCC 13 (Ubuntu 24.04) warns where GCC 11
  (the upstream Docker base, 22.04) does not.
* **What gets installed.** The binaries get an RPATH to `$PREFIX/lib`, and `$PREFIX/VERSION` records
  what was built.
* **Smoke test.** The script ends by mapping a 64×64×64 GEMM on a 4×4 array and checks for 16384 cycles.
* **Build time.** About 10 minutes on 4 idle cores; about 30 minutes on a loaded machine.
* **Verified here.** Ubuntu 24.04.5 with g++ 13.3.0, twice: into `/opt/timeloop`, and from scratch into
  a fresh prefix (barvinok included). The tests pass against both binaries.
* **How the adapter finds the binary.** It looks in `$VLSR_TIMELOOP_BIN` (a directory or the
  binary), then `$PATH`, then `/opt/timeloop/bin`. Without a binary, the mapper reports itself unavailable
  and the Timeloop tests in `tests/test_mapper_timeloop.py` skip.
* **Why a native build rather than Docker.** Docker is available here, but the evaluator calls the binary
  hundreds of times per sweep, so the native build is the supported route. The official image
  `timeloopaccelergy/accelergy-timeloop-infrastructure` contains the same `timeloop-mapper` and works if
  `VLSR_TIMELOOP_BIN` points at a wrapper that runs it in the container.
* **Why no Accelergy.** Its only use here would be area. Its area comes from its own plug-ins (CACTI,
  Aladdin tables), not from our circuit models, and would contradict the `area_mm2` the hardware YAML
  already carries.

## The translation

`build_timeloop_inputs(op, unit, hw, home_levels, opts)` writes one Timeloop input file containing the
architecture, problem, mapspace constraints and mapper. Every number in it comes from one of:
* the `HardwareSpec`;
* the `Op`;
* a Timeloop convention;
* an explicit option of `TimeloopOptions`;
* the search-budget file `vlsr/mappers/timeloop_search.yaml`.

### Problem and operands

**The einsum.** A matmul is `Z[g,m,n] += A[g,m,k] · B[g,k,n]` over `G, M, N, K`, with `G = Op.count`
(heads, experts, microbatches). `A` is the streamed input, `B` the weight side, and `Z` the output.

**Binding tensors to operands.** The op's declared accesses are bound to `A`, `B` and `Z` using only
access direction, tensor class and size. Op names are never read.
* Written tensors are `Z`. If the op also reads an output (`C += A·B` on an existing `C`), that initial
  read is kept at its home as declared, because Timeloop starts accumulating from zero.
* A read tensor of class `weight`, `master_weight` or `embedding_table` is `B`.
* The remaining reads go to whichever free role their bytes match best, measured in each tensor's own
  format. This is how attention QKᵀ finds Q as `A` and the KV cache as `B`.
* Extra tensors keep their declared traffic at home, with a note.

**Word widths come from formats.**
* Element widths are `FORMAT_BITS[tensor.fmt]`, block scales included.
* Partial sums that leave the array between K folds are 32-bit (`partial_sum_fmt="fp32"`, the analytic
  mapper's convention). The final output write at home uses the output tensor's format.
* Timeloop has one word width per level. Capacity is therefore counted in words of the widest operand
  (`capacity_word="widest"`, which never overbooks), and bandwidth consumption is scaled per operand by
  `bits / word_bits`.

**Padding.** The dimensions mapped across the array are padded to whole array tiles: K and N for
weight-stationary, and K, N and M on tensor cores. With several arrays, the spread dimension is padded to
whole rounds.
* **Why padding is safe.** Timeloop then sees a perfectly factorized problem (the `uber` mapspace).
  Padding never changes cycles, because padded positions are idle PEs, which is what the hardware does
  with a partial tile or round.
* **How it is removed.** Every count is multiplied by `real/padded` per operand. This is exact because
  the factorization is perfect (`test_stepped_fanout_gives_identical_counts` reads a 100×200 weight
  exactly once).
* **Why not imperfect factorization.** Timeloop's imperfect factorization (`ruby`) was tried and
  rejected: at this commit it over-counts the padding of non-innermost spatial residual loops (the same
  weight counted as 23296 words).

### Architecture

Levels from outer to inner:

| Timeloop level | from | capacity | bandwidth (words/cycle at the unit clock) | keeps |
|---|---|---|---|---|
| `home` (virtual backing store) | each operand's `home_levels` entry | unbounded | level bandwidth × `stream_efficiency`, capped by its links' lane bandwidth, of the farthest home; every other operand's consumption is scaled by `bits/word × bw_far/bw_own_home` | A, B, Z |
| staging: every `hw.memory` level nearer than the farthest home | `MemoryLevel` | `level_capacity` minus the bytes of this op's non-transient tensors homed there; two buffers (`multiple_buffering 2`) unless `fold_pipelining: none` | same rule, as Timeloop `shared_bandwidth` (one read+write budget, no invented split) | an operand only if its home is farther; must keep it if its home's `staged_through` lists this level |
| `per_unit` levels | `MemoryLevel(scope="per_unit")` | per instance | per instance | as above |
| systolic: `<unit>_array → _rows → _row → _cols` | fan-out only | – | – | nothing |
| systolic: `<unit>_pe`, one per PE | the dataflow's definition: one stationary word per PE | 1 word | stationary load 1/R words/cycle (`stationary_load="shift"`) | the stationary operand |
| tensor core: `<unit>_acc`, one per unit | the native MMA tile `[m, n, k]` | `m·n` words (the C/D tile) | – | Z |
| `<unit>_mac` | compute | `count × R × C_eff`, or `count × m·per_pe` | – | – |

* **The backing store is each tensor's home, never "DRAM".** Timeloop requires its outermost level to
  hold every dataspace. That level is therefore a virtual `home`, and its counts for each operand are
  reported at that operand's home level. Operands homed in different levels share this one Timeloop
  level, so their home transfer times add rather than overlap. This is conservative by at most 2×, and
  the evaluator recomputes memory time per level from the bytes anyway.
* **A tensor is never kept farther than its home.**
  * It may be staged only in levels nearer than its home; a mandatory `bypass` applies everywhere else.
  * `MemoryLevel.staged_through` levels are a forced `keep`, because the hardware path goes through them:
    TPU HBM → VMEM, H100 HBM → L2.
  * Other nearer levels are optional staging that Timeloop chooses.
  * Because Timeloop counts all of this, the result sets `includes_staging=True`, and the evaluator does
    not add staging traffic again. Traffic at a `staged_through` level is flagged `LevelTraffic.staged`.
* **Systolic `[R, C]`.**
  * There are `C_eff = C × macs_per_pe_per_cycle[fmt]` MAC columns, as in the analytic mapper. bf16 at
    0.5 MAC/PE/cycle on 256×256 gives 256×128.
  * A PE holds one word of the stationary operand, and nothing else is assumed inside the array. Partial
    sums and streamed operands therefore go to the nearest declared level. **Declare accumulators or
    input buffers in the hardware YAML if the design has them.**
  * The `R × C_eff` fan-out is written as four exact steps (`R = ro·ri`, `C_eff = co·ci`). Timeloop's
    spatial analysis is quadratic in one level's fan-out. One `timeloop-model` evaluation with a single
    flat fan-out took 2.9 s at 64×64, 56 s at 128×128, and more than 5 minutes at 256×256. The stepped form
    takes 0.04 s at 256×256, with identical counts (`test_stepped_fanout_gives_identical_counts` compares
    it against a two-level fan-out).
* **Tensor core `[m, n, k]`, `count` units.**
  * Each unit is an `m × n × (rate/(m·n))` MAC array, with `rate = m · macs_per_pe_per_cycle[fmt]` as in
    `ComputeUnit.peak_macs_per_s`. H100 bf16 gives 64×8×4.
  * Each unit has one `m×n` accumulator tile that stays while K is reduced.
  * Operand reuse beyond the native tile needs a `per_unit` level, such as shared memory. Without one,
    operands are re-read from the nearest level for every native tile, and a note says so.
* **Energies are only the search tie-breaker.**
  * Staging and home levels get `vector_access_energy = (energy_pj_per_bit + Σ link energy_pj_per_bit) ×
    word_bits`. Among equal-delay mappings, Timeloop therefore picks the one VLSR would price
    lowest.
  * Inner registers and MACs get zero, because they are inside `energy_pj_per_mac`.
  * Timeloop's energy output is discarded.

### Mapspace: the chip as built

`mapspace="dataflow"` (default) constrains the array to `ComputeUnit.dataflow`:

| dataflow | rows (Y) | columns (X) | streamed per fold | PE keeps |
|---|---|---|---|---|
| weight_stationary (and `native`, with a note) | K | N | M | B |
| output_stationary | M | N | K | Z |
| input_stationary | K | M | N | A |

* **Inside the array.** Spatial factors fill the array as far as the problem allows, and nothing else is
  spatial inside it.
* **A fold streams its whole extent.** The PE level iterates only the streamed dimension, and the
  streamed dimension is never re-tiled above the array. Re-tiling would only add folds: Timeloop cannot
  see fill/drain, so it would otherwise choose among equal-delay mappings with different fold counts
  arbitrarily.
* **Several arrays.** Folds spread over `count > 1` arrays as in the analytic mapper: first G, then
  column tiles, then the streamed rows (WS/IS) or row tiles (OS). The spread dimension is padded to whole
  rounds, so the last round has idle arrays.
* **K is never split across units.** No cross-unit adder is declared.
* **Tensor cores.** `M = m` maps on Y; `N = n` and `K = rate/(m·n)` map on X. K iterates under the
  accumulator tile.
* **What is searched.** Everything above the array: loop order and tile sizes in the staging levels, and
  optional staging. That is the compiler's job, not the chip's.
* **Free search.** `mapspace="search"` frees the dataflow. It maps the op under weight-, output- and
  input-stationary, each constrained as above, and keeps the fastest (then the least traffic), with a note
  naming the winner. For example, a GEMV on a 16×16 array declared weight-stationary runs 4× faster
  output-stationary (`test_search_mapspace_frees_the_dataflow`).
  * A truly free Timeloop mapspace was tried and rejected. It opened the spatial factors, the PE keep and
    the cross-unit spread. Under the default budget it found mappings with 13× the traffic (256×512×384 on
    16×16) or 128× the cycles (the same shape on 4×128×128) of the constrained ones. Timeloop's delay
    objective also cannot see fill/drain.

### Reading the answer back

* **Accesses.** `MappingResult.accesses[level][tensor]` has `read_bytes` = the reads and `write_bytes` =
  the fills plus updates.
  * Bytes are in each tensor's own format: partial sums at 32 bits, the final output write in its own
    format. Padding is removed.
  * Bytes are then scaled per operand by `declared bytes / GEMM-shape bytes`. That factor is 1 unless the
    builder's declared traffic differs from the shape (causal attention, MoE `flops` overrides), and a
    note says so.
  * Counts at inner levels (PE registers, accumulators) are not reported as accesses, because their
    energy is in `energy_pj_per_mac`. They are in `result.timeloop["levels"]`.
* **Cycles.** Timeloop is a throughput model: per level, accesses over bandwidth, overlapped. It has no
  systolic pipeline latency, which the adapter adds using `ComputeUnit.fold_pipelining`, exactly as the
  analytic mapper does. Definitions:
  * `F` = folds per array, the product of the temporal loop bounds above the PE level in Timeloop's
    mapping (exact, since the factorization is perfect);
  * `S` = Timeloop's compute cycles;
  * `T` = Timeloop's total cycles, including bandwidth stalls and the R-cycle stationary load when it
    overlaps;
  * `fill = (R−1) + (C−1)`.

  The composition per `fold_pipelining` value:
  * `none`: `max(T, S + F·(fill + R))`. The load is serialized: Timeloop runs without the load limit,
    and R per fold is added.
  * `double_buffered`: `max(T, S + F·fill)`. The load is hidden.
  * `pipelined`: `max(T, F·R if OS) + fill`. Per fold `max(stream, load)`, with one fill/drain.
  * Tensor cores issue MMAs back to back: `T`.
* **Utilization and memory time.** `utilization = ideal / cycles`, where ideal is the peak-rate cycles of
  the op's FLOPs. `includes_memory_time=True`, because Timeloop's cycles include its bandwidth stalls.
* **Bound.** `result.timeloop["bound"]` names the level that set Timeloop's cycles, for example
  `compute`, `mxu_pe` (the weight load into the array), or `home (hbm)`.
* **Provenance.** `result.timeloop` also carries:
  * the chosen mapping;
  * the raw counts;
  * the fold count;
  * the Timeloop version and the options;
  * the wall time;
  * whether the result came from a run, the memory cache or the disk cache.

  `validation` is `first-order-unvalidated`: the adapter is checked against the analytic formula, not
  against measurement.

### Determinism, search budget, cache

* **The budget** (`timeloop_search.yaml`) has a `source:` and no Python default. Override any field with
  `mapper_options={"timeloop_<field>": ...}`.
* **The default budget:**
  * `linear_pruned`, which walks each thread's split of the mapspace in order, skips equivalent
    mappings, and always terminates;
  * 4 threads;
  * `victory_condition 100`;
  * `search_timeout 1000`;
  * Timeloop's default `max_permutations_per_if_visit 16`;
  * `filter_revisits true`;
  * a 600 s wall-clock host hang guard.
* **Why reproducible.** Termination is count-based, threads do not share their best (`sync_interval 0`),
  and Timeloop's RNG is default-seeded. A result is therefore reproducible for a given thread count on
  any machine (`test_deterministic_and_cached`). If the wall-clock hang guard expires, the search is
  stopped and the evaluation raises an error. The best mapping so far depends on host speed, so it
  is not used, cached or published.
* **Why not `hybrid` or `random_pruned`.** Both sample index factorizations. Without `filter_revisits`,
  a thread whose split contains only unmappable factorizations can run indefinitely. The four-thread
  `lm_head` GEMV (1×151936×1024) reached the wall-clock limit in this configuration.
* **Cache.** Results are cached in memory and in `~/.cache/vlsr/timeloop/<sha256>.json`.
  * **Key:** the generated Timeloop input together with the hardware fingerprint (the unit, every memory
    level and link), the shape and padded shape, the formats, the dataflow, the homes, the resident
    bytes, the search options, the adapter version and the Timeloop version.
  * **Value:** Timeloop's raw counts and mapping, not a `MappingResult`. Ops of the same shape with
    different tensor names reuse an entry, and post-processing (fold pipelining, formats, declared-bytes
    scaling) is redone on every call.

### Search budget

The default budget was chosen by a convergence check on 8 GEMMs on a 256×256 weight-stationary
array, all int8 or bf16. The check ran before two constraints existed: "a fold streams its whole extent"
and the fixed cross-array spread. Its mapspaces were therefore larger than today's, which makes it a
conservative check. Wall times are on a shared, loaded 4-core machine.

| shape (M×N×K, fmt, count) | linear_pruned 100 | linear_pruned 1000 | hybrid 100 (3 threads) | hybrid 1000 | random_pruned 100 |
|---|---|---|---|---|---|
| 1024³ int8 | 16384 c, 12.58 MB, 3.0 s | same, 43.5 s | same, 2.7 s | same, 38.9 s | same, 4.6 s |
| 1×4096×4096 bf16 | 131072 c, 34.07 MB, 0.6 s | same, 0.7 s | same, 2.0 s | same, 10.6 s | same, 1.1 s |
| 4096×1024×3072 bf16 | 393216 c, 400.56 MB, 0.2 s | same, 0.2 s | same, 0.8 s | same, 7.2 s | same, 2.0 s |
| 8×2048×768 bf16 | 12288 c, 3.51 MB, 4.6 s | same, 6.0 s | same, 5.6 s | same, 26.5 s | same, 2.8 s |
| 2048×128×2048 bf16 | 16384 c, 16.78 MB, 1.9 s | same, 4.9 s | same, 2.2 s | same, 10.3 s | same, 2.7 s |
| 1×151936×1024 bf16 (lm_head) | 1215488 c, 315.72 MB, 0.2 s | same, 0.2 s | same, 1.0 s | same, 13.3 s | **did not terminate** (120 s wall limit) |
| 256×(64×1024×2048) bf16 (MoE) | 4194304 c, 2113.93 MB, 1.7 s | same, 1.4 s | same, 3.2 s | same, 20.5 s | same, 4.1 s |
| 8×(2×4096×128) bf16 (attention) | 65536 c, 8.65 MB, 2.3 s | same, 4.2 s | same, 2.9 s | same, 27.0 s | same, 6.5 s |

* **Same answer everywhere.** Every configuration found the same cycles and the same bytes per level
  (c = Timeloop cycles before fold pipelining; MB = bytes over all VLSR levels).
* **Why `linear_pruned` at victory 100.** It was the fastest in most cases, and it always terminates.
* **Why the other algorithms are out.** With 4 threads and no `filter_revisits`, `hybrid` and
  `random_pruned` did not terminate on the lm_head GEMV. The tested `hybrid` therefore ran on 3 threads.
* **Re-checked on the LLM shapes.** The 20-shape cross-check re-runs at 10× budget
  (`sensitivity.budget_x10`) and found no change. `test_search_budget_converged` checks the same on
  three shapes in CI.

## What Timeloop does not model here

These stay with the evaluator's own models:
* vector and elementwise ops: softmax, norms, activations, RoPE, quantize and dequantize;
* gathers: embeddings, MoE expert weight fetch, sparse-attention top-k;
* collectives and anything across chips;
* fusion across ops (FlashAttention's on-chip scores).

Inside a matmul, the adapter does not model:
* bank conflicts and DRAM page or refresh effects beyond `stream_efficiency`;
* access latency (`latency_ns`);
* the systolic skew;
* data movement between units;
* sparsity.

Several further limits are known:
* Mixed-precision capacity is counted in the widest word.
* Operands homed in different levels share one Timeloop backing level, so their times add.
* Several arrays never split K. The analytic mapper's round count `ceil(folds/count)` also spreads K
  folds over arrays, and its rounds are not limited to a perfect factorization of the column tiles. On a
  TPU-like 4×128×128 unit the two therefore differ wherever the column tiles do not divide evenly over the
  arrays. Measured examples:
  * 1×1664×1024 and 512×1664×1024 (13 column tiles, padded to 16): Timeloop is +23%;
  * 2048×256×4096 (2 column tiles, so M is split and K is not): Timeloop is +11%;
  * 1024³ and the lm_head GEMV: equal (+0.1%).
* Staging capacity excludes only this op's own resident tensors, not the rest of the residency plan.

## Choices and their sensitivity

Every choice is an explicit option, a spec field, or a budget-file entry. `results/mapper_crosscheck.json`
re-runs the 20 shapes below under each variant (`sensitivity`):

| choice | default | alternative tested | max \|Δcycles\| | max \|Δbytes\| |
|---|---|---|---|---|
| search budget (`timeloop_search.yaml`) | linear_pruned, victory 100 | 10× victory and timeout | 0.0% | 0.0% |
| `stationary_load` | `shift` (R cycles per fold, as `analytic`) | `free` | 0.0% | 0.0% |
| `partial_sum_fmt` | `fp32` (32-bit accumulators, as `analytic`) | `output` | 0.0% | 33.3% |
| `ComputeUnit.fold_pipelining` (spec, not an option) | `double_buffered` in this run | `none` | 50.1% | 40.0% |
| same | same | `pipelined` (what the preset declares) | 55.4% | 0.0% |
| `capacity_word` | `widest` | `narrowest` | not run in this sweep (with bf16 operands and 32-bit partial sums it would count capacity in 16-bit words, which overbooks the partial sums) | – |

Notes on the results:
* **Budget, and `stationary_load` under `double_buffered`.** These change nothing. Under
  `double_buffered` the load is hidden by definition, and the budget is converged.
* **Fold pipelining.** This is the hardware choice that matters most for cycles: up to +50% for `none`
  and −55% for `pipelined`, mostly on decode and MoE, where folds are short. It also moves bytes, because
  with `none` the staging levels are single-buffered and Timeloop picks other tilings.
* **Partial-sum width.** This moves bytes both ways (−33% to +9%), because a narrower partial-sum word
  changes what fits in the staging levels, and Timeloop then re-tiles.

## Mapper cross-checks

`tests/test_mapper_timeloop.py` exercises a deterministic systolic fixture and compares modeled cycle counts and memory traffic with the analytic mapper. `tests/test_evaluate_timeloop.py` exercises the memory bindings and causal work counts. Use the tests to check translation behavior. Full workload results also depend on tensor residence, the execution schedule and modeled memory and link paths.
