# Where should a sparse-attention KV cache live?

Code: `noblewoods/sparse_kv_stream.py` (the fetch stream) and `noblewoods/derivations/kv_tier.py` (replay,
pricing, tables, figure). Data: `data/derivations/kv_tier.json`. Every number below the generated marker is
written by

```sh
python -m noblewoods.derivations.kv_tier measure   # replay + price, writes data/derivations/kv_tier.json
python -m noblewoods.derivations.kv_tier report    # tables, docs/figures/fig_kv_tier.{svg,png}, this page's block
```

Both `measure` and `haystack-request` need the source distribution pinned in
`data/derivations/kv_tier_replay_pin.json`. In a clean environment, pass the
[hashed source archive URL](https://files.pythonhosted.org/packages/cd/97/0e26c2804369ffd7e952d94e0e21b57393ecfa50f0e1d450eca53b8547c3/pycachesim-0.3.1.tar.gz#sha256=1d84977a2b8873e537b9e589f484faec42a9323bb6526ce279d0798a54f35c5a)
as the package argument to `python -m pip install` so the installer records the
archive hash in `direct_url.json`.

The generator checks the installed version and archive hash and matches the loaded Python files
and compiled backend to their installed wheel records. Each JSON result records those files'
SHA-256 digests, the distribution, version, source archive hash, Python version and ABI,
generator SHA-256, and the generating command under `replay_provenance`. The
`record_sha256` field covers the entire result and its receipt with that field omitted.
When a recorded selection archive is present, its SHA-256 is included under `trace`.
To verify it, serialize the result as ASCII JSON with sorted keys, comma and colon
separators without spaces, and no trailing newline. The generator digest is checked
against the committed generator source. Keep that source with the generated results
and regenerate both files when updating it. The record verifies digest consistency
and relies on the installer metadata and the generation environment for build identity.
The saved tier results and HayStack request are historical research artifacts with unverified
simulator versions and builds. The pin above specifies the regeneration environment. The saved
tier results use the uniform and recent-window selection assumptions and contain no model selection
trace. Their tier comparisons describe those archived simulations.

## The short version

Sparse attention changes what a decode token reads. Qwen4's sparse attention does not read the whole KV
cache. An *indexer* first scans one small compressed key for every four cached tokens, picks the best 512
groups of four, and attention then reads K and V only for those 2,048 tokens. So a token's reads have two
parts with opposite shapes:

* a **dense scan** of the compressed keys, read in full every token and growing with the context $S$;
* a **sparse fetch** of K and V that stays at the budget however long the context gets.

Data that is read in full on every token wants to be close to the compute. Data of which only a small
fraction is read per token wants to be far away, in cheap dense memory. A cache sits between the two
choices, and whether it helps depends on reuse that no single token shows, namely how much the selection
of one token overlaps with the next. That overlap is a property of the model on real text. It is bracketed
between two assumed extremes, and measured where a recorded trace of the reference indexer is present.

## 1. What one decode token reads

The rule is the Hugging Face reference (`transformers` `models/qwen4_moe/modeling_qwen4_moe.py` at
`2b15259e`: `Qwen4MoeTextQSAIndexer.forward`, `select_compression_indices`, `select_topk_indices`). At
context $S$ with compression ratio $r$ and token budget $K$ the query

1. appends its K and V rows to the cache. Every $r$-th token completes a group, whose mean-pooled key is
   written once to the compressed-key cache;
2. scores all $\lfloor S/r \rfloor$ complete groups (ReLU scores summed over the indexer heads);
3. keeps the $\lfloor K/r \rfloor$ best complete groups (`torch.topk`; unfinished groups are masked to
   $-\infty$), expands them to token positions and adds the $S \bmod r$ tail tokens outside the budget.

With $L$ sparse layers, $h_\text{kv}$ KV heads of width $d$, compressed keys of $h_I \times d_I$ and $b$
bytes per element, the bytes one token reads are

$$B_\text{scan}(S) = L \left\lfloor \tfrac{S}{r} \right\rfloor h_I d_I b, \qquad
B_\text{fetch}(S) = L \left( \min\!\left(\left\lfloor \tfrac{S}{r} \right\rfloor, \left\lfloor \tfrac{K}{r} \right\rfloor\right) r + S \bmod r \right) 2 h_\text{kv} d\, b .$$

The scan grows linearly and the fetch saturates at $2 L K h_\text{kv} d b$. They are equal at

$$S_\times = \frac{2 r K h_\text{kv} d}{h_I d_I},$$

beyond which most of a token's sparse-attention traffic is the indexer scan, not the KV it selects. The
resident data, on the other hand, is all of it: $L\,(2 h_\text{kv} d + h_I d_I / r)\,b$ bytes per context
token. Both come out of the config in the generated table below.

## 2. Pinning: the leakage break-even

Put a structure of $R$ resident bytes, of which a fraction $\varphi$ is read per token, in on-die SRAM
instead of HBM. Each token saves $\varphi R\,(e_\text{far} - e_\text{near})$ of access energy, and the SRAM
leaks $R\,p_\text{leak}$ the whole time. Pinning saves energy only if the token period $T$ satisfies

$$T < T^\ast = \varphi\,\frac{e_\text{far} - e_\text{near}}{p_\text{leak}} .$$

For the compressed keys $\varphi = 1$ (they are scanned in full), so $T^\ast$ does not depend on the context
length at all: it is a property of the two memories. For K and V, $\varphi = K/S$, so the break-even
period shrinks as the context grows. That is the intuition for the sparse fetch living far away. The energies
here are the design tool's own, for the same ordered stream: `noblewoods design` on the `fabric_hbm`
preset (FreePDK45 OpenRAM SRAM with its H-tree distribution, and the HBM3 device, controller and wires).
The leakage is the OpenRAM table's structural idle leakage of the tier's 512 x 64 b macro at 25 °C. Area
decides first: the design check rejects an SRAM tier that does not fit the die.

## 3. Caching: reuse distance against capacity

A hardware LRU cache of capacity $C$ hits on a line if fewer than $C$ distinct bytes were touched since that
line's last use (its reuse distance). Per token, the sparse layers touch
$F(S) = B_\text{scan}(S) + B_\text{fetch}(S)$ distinct bytes.

* **Recent window** (the indexer always picks the newest groups). The same lines recur every token, so the
  reuse distance is $F(S)$, and the cache either holds the working set ($F < C$, nearly every access hits)
  or thrashes. A loop larger than an LRU cache gets no hits at all, because each line is evicted just
  before it comes round again.
* **Uniform** (independent random picks per token). The scan still recurs every token, but a KV group is
  picked again with probability $K/S$ per token. Hits then come mainly from capacity left over after the
  scan, roughly the fraction of all resident K/V that the cache can hold.
* **Shared cache.** Qwen4's linear-attention layers read and rewrite a fixed recurrent state every token.
  If that state passes through the same cache, it adds to every reuse distance.

The replay source uses pycachesim for exact LRU replays of the stream (write-back, write-allocate, modulo set index,
128 B lines, 16 ways).

Under modulo indexing the hit rate also depends on where the allocations sit. Qwen4's per-head K and V
planes are powers of two long, so near capacity the newest windows of many planes can land on the same sets
and evict each other even though the cache could hold them all. That is a property of the placement, not of
the cache size, so no single placement is reported. Every cache arm is replayed with the allocations spaced
by 0, 1/8, 1/4 and 3/8 of the set span and reported as a range; flips are given at the worst and the best
placement. The cache starts from a prefill that wrote every cached position, then runs enough
warm-up tokens to cycle its capacity, and then four counted tokens, one full group cycle. The tag and LRU
arrays are OpenRAM macros from `noblewoods.cache_tier.characterize`. Their control logic (tag compare, way
select, LRU update) has no characterized source in this repository and is left out, so every cache row is
a lower bound on its cost.

## 4. Results

Each table row is one tier option at one context, batch 1, all sparse layers:

* `hbm`: everything in HBM, no cache;
* `pinned index`: compressed keys pinned in an on-die SRAM tier sized to hold them, K/V in HBM;
* `lru C`: everything in HBM behind an LRU cache of capacity C that only the sparse layers use, and
  `+ state` when the recurrent state shares it. Caches larger than the two in the table do not fit the
  preset's die;
* `on-die`: everything in on-die SRAM.

The columns give the hit-rate range over placements, dynamic energy per token (a cache arm at its worst
placement, its best in parentheses), the service time of the token's sparse-attention reads at each tier's
device stream rate (for a cache, its arrays and the HBM misses), standing leakage, die area, the break-even
token period $T^\ast$ against `hbm`, and the energy per token including leakage over the model's own token
period. An option that saves dynamic energy also saves total
energy only if the model's real token period is shorter than $T^\ast$. That period comes from the same tool:
`noblewoods design` of the whole model at batch 1 on the same preset, at each context. The design tool's own step time for
this isolated gather is bound by the vector-unit clock crossing on this preset, for every tier alike. It is
recorded in the JSON and not used to compare tiers.

<!-- kv_tier generated: begin -->

Geometry from `tests/fixtures/hf_configs/qwen4_35b_a3b/config.json`: 10 sparse layers, 2 KV heads of 256, compressed keys of 1 x 128, $r = 4$, $K = 2048$ tokens, 2 B elements.

| quantity | value |
|---|---|
| compressed-key scan per context token, all layers | 640 B |
| selected K/V at the budget, all layers | 40 MiB |
| context where the scan equals the fetch, $S_\times$ | 65536 tokens |
| resident K/V and compressed keys per context token | 21120 B |
| recurrent state read and rewritten per token | 60 MiB |

Model token period (`noblewoods design`, whole model, batch 1, `fabric_hbm`, `parallelism: {tp: 2, ep: 2}`):

| context | step time | binding |
|---:|---:|---|
| 4096 | 173.6 ms | clock crossing compute:vpu ↔ link:logic_controller_to_bank |
| 8192 | 173.8 ms | clock crossing compute:vpu ↔ link:logic_controller_to_bank |
| 16384 | 174.3 ms | clock crossing compute:vpu ↔ link:logic_controller_to_bank |
| 32768 | 175.2 ms | clock crossing compute:vpu ↔ link:logic_controller_to_bank |
| 65536 | 177.0 ms | clock crossing compute:vpu ↔ link:logic_controller_to_bank |
| 131072 | 179.2 ms | clock crossing compute:vpu ↔ link:logic_controller_to_bank |

**Selection model: uniform** (assumed, local_fraction 0)

| context | option | hit rate | dynamic µJ/token, worst (best) placement | service µs/token | leakage W | area mm² | break-even token period | energy at model token, mJ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | hbm |  | 2892.1 | 33.5 | 0.000 | 0.0 |  | 2.892 |
| 4096 | pinned index |  | 2727.3 | 32.8 | 0.214 | 36.8 | 0.769 ms | 39.946 |
| 4096 | lru 16 MiB | 0.00 | 3036.2 (3035.9) | 43.6 | 1.183 | 200.8 | never | 208.456 |
| 4096 | lru 16 MiB + state | 0.00 | 3036.2 | 43.6 | 1.183 | 200.8 | never | 208.456 |
| 4096 | lru 64 MiB | 0.64-0.69 | 1141.2 (1001.4) | 12.1 | 4.716 | 800.1 | 0.371 ms | 819.720 |
| 4096 | lru 64 MiB + state | 0.00 | 3030.3 (3030.1) | 33.5 | 4.716 | 800.1 | never | 821.610 |
| 4096 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 1041.4 mm² for local, sram, 840.0 mm² available | | | | | |
| 8192 | hbm |  | 3062.3 | 35.4 | 0.000 | 0.0 |  | 3.062 |
| 8192 | pinned index |  | 2734.2 | 34.0 | 0.357 | 61.3 | 0.918 ms | 64.850 |
| 8192 | lru 16 MiB | 0.00 | 3214.9 (3214.3) | 46.1 | 1.183 | 200.8 | never | 208.916 |
| 8192 | lru 16 MiB + state | 0.00 | 3214.9 | 46.1 | 1.183 | 200.8 | never | 208.916 |
| 8192 | lru 64 MiB | 0.26-0.33 | 2401.8 (2187.8) | 26.3 | 4.716 | 800.1 | 0.14 ms | 822.099 |
| 8192 | lru 64 MiB + state | 0.00 | 3208.6 (3198.2) | 35.5 | 4.716 | 800.1 | never | 822.905 |
| 8192 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 2046.1 mm² for local, sram, 840.0 mm² available | | | | | |
| 16384 | hbm |  | 3402.5 | 39.4 | 0.000 | 0.0 |  | 3.403 |
| 16384 | pinned index |  | 2752.0 | 36.5 | 0.715 | 122.5 | 0.91 ms | 127.307 |
| 16384 | lru 16 MiB | 0.00 | 3571.8 | 51.2 | 1.183 | 200.8 | never | 209.809 |
| 16384 | lru 16 MiB + state | 0.00 | 3571.9 (3571.8) | 51.2 | 1.183 | 200.8 | never | 209.809 |
| 16384 | lru 64 MiB | 0.14-0.25 | 3079.5 (2702.3) | 33.9 | 4.716 | 800.1 | 0.0685 ms | 824.916 |
| 16384 | lru 64 MiB + state | 0.00 | 3564.8 | 39.4 | 4.716 | 800.1 | never | 825.401 |
| 16384 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 4067.7 mm² for local, sram, 840.0 mm² available | | | | | |
| 32768 | hbm |  | 4083.0 | 47.3 | 0.000 | 0.0 |  | 4.083 |
| 32768 | pinned index |  | 2798.1 | 41.5 | 1.430 | 245.0 | 0.899 ms | 253.206 |
| 32768 | lru 16 MiB | 0.00 | 4285.9 (4285.8) | 61.5 | 1.183 | 200.8 | never | 211.597 |
| 32768 | lru 16 MiB + state | 0.00 | 4285.9 (4285.8) | 61.5 | 1.183 | 200.8 | never | 211.597 |
| 32768 | lru 64 MiB | 0.19-0.24 | 3476.0 (3264.7) | 38.2 | 4.716 | 800.1 | 0.129 ms | 829.591 |
| 32768 | lru 64 MiB + state | 0.00 | 4277.5 | 47.3 | 4.716 | 800.1 | never | 830.393 |
| 32768 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 8110.9 mm² for local, sram, 840.0 mm² available | | | | | |
| 65536 | hbm |  | 5444.0 | 63.0 | 0.000 | 0.0 |  | 5.444 |
| 65536 | pinned index |  | 2922.2 | 51.5 | 2.859 | 490.1 | 0.882 ms | 508.925 |
| 65536 | lru 16 MiB | 0.00 | 5713.6 (5713.5) | 82.0 | 1.183 | 200.8 | never | 215.172 |
| 65536 | lru 16 MiB + state | 0.00 | 5713.6 (5713.5) | 82.0 | 1.183 | 200.8 | never | 215.172 |
| 65536 | lru 64 MiB | 0.13-0.14 | 4975.0 (4912.8) | 54.8 | 4.716 | 800.1 | 0.0995 ms | 839.647 |
| 65536 | lru 64 MiB + state | 0.00 | 5702.5 | 63.0 | 4.716 | 800.1 | never | 840.375 |
| 65536 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 16197.4 mm² for local, sram, 840.0 mm² available | | | | | |
| 131072 | hbm |  | 8166.1 | 94.5 | 0.000 | 0.0 |  | 8.166 |
| 131072 | pinned index |  | infeasible: logic: SRAM consumes more area than the die: 1004.7 mm² for local, sram, 840.0 mm² available | | | | | |
| 131072 | lru 16 MiB | 0.00 | 8569.3 (8569.3) | 122.9 | 1.183 | 200.8 | never | 220.637 |
| 131072 | lru 16 MiB + state | 0.00 | 8569.3 (8569.3) | 122.9 | 1.183 | 200.8 | never | 220.637 |
| 131072 | lru 64 MiB | 0.00 | 8552.6 | 94.5 | 4.716 | 800.1 | never | 853.622 |
| 131072 | lru 64 MiB + state | 0.00 | 8552.6 | 94.5 | 4.716 | 800.1 | never | 853.622 |
| 131072 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 32370.3 mm² for local, sram, 840.0 mm² available | | | | | |

Flip points: first context at which the option stops saving energy over `hbm` (cache arms at their worst and best allocation placement).

| option | dynamic, worst | dynamic, best | at model token period, worst | at model token period, best |
|---|---|---|---|---|
| `pinned index` | from 131072 (infeasible) | from 131072 (infeasible) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 16 MiB` | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 16 MiB + state` | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 64 MiB` | from 131072 (costlier) | from 131072 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 64 MiB + state` | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `on-die` | from 4096 (infeasible) | from 4096 (infeasible) | from 4096 (infeasible) | from 4096 (infeasible) |

**Selection model: recent window** (assumed, local_fraction 1)

| context | option | hit rate | dynamic µJ/token, worst (best) placement | service µs/token | leakage W | area mm² | break-even token period | energy at model token, mJ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | hbm |  | 2892.1 | 33.5 | 0.000 | 0.0 |  | 2.892 |
| 4096 | pinned index |  | 2727.3 | 32.8 | 0.214 | 36.8 | 0.769 ms | 39.946 |
| 4096 | lru 16 MiB | 0.00 | 3036.1 | 43.6 | 1.183 | 200.8 | never | 208.456 |
| 4096 | lru 16 MiB + state | 0.00 | 3036.1 | 43.6 | 1.183 | 200.8 | never | 208.456 |
| 4096 | lru 64 MiB | 1.00 | 74.0 | 10.9 | 4.716 | 800.1 | 0.598 ms | 818.653 |
| 4096 | lru 64 MiB + state | 0.00 | 3030.2 | 33.5 | 4.716 | 800.1 | never | 821.609 |
| 4096 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 1041.4 mm² for local, sram, 840.0 mm² available | | | | | |
| 8192 | hbm |  | 3062.3 | 35.4 | 0.000 | 0.0 |  | 3.062 |
| 8192 | pinned index |  | 2734.2 | 34.0 | 0.357 | 61.3 | 0.918 ms | 64.850 |
| 8192 | lru 16 MiB | 0.00 | 3214.6 | 46.1 | 1.183 | 200.8 | never | 208.915 |
| 8192 | lru 16 MiB + state | 0.00 | 3214.6 | 46.1 | 1.183 | 200.8 | never | 208.915 |
| 8192 | lru 64 MiB | 0.55-1.00 | 1472.0 (80.4) | 15.8 | 4.716 | 800.1 | 0.337 ms | 821.169 |
| 8192 | lru 64 MiB + state | 0.00 | 3208.3 | 35.5 | 4.716 | 800.1 | never | 822.905 |
| 8192 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 2046.1 mm² for local, sram, 840.0 mm² available | | | | | |
| 16384 | hbm |  | 3402.5 | 39.4 | 0.000 | 0.0 |  | 3.403 |
| 16384 | pinned index |  | 2752.0 | 36.5 | 0.715 | 122.5 | 0.91 ms | 127.307 |
| 16384 | lru 16 MiB | 0.00 | 3571.5 | 51.2 | 1.183 | 200.8 | never | 209.809 |
| 16384 | lru 16 MiB + state | 0.00 | 3571.5 | 51.2 | 1.183 | 200.8 | never | 209.809 |
| 16384 | lru 64 MiB | 0.20-1.00 | 2870.4 (90.8) | 31.5 | 4.716 | 800.1 | 0.113 ms | 824.707 |
| 16384 | lru 64 MiB + state | 0.00 | 3564.6 | 39.4 | 4.716 | 800.1 | never | 825.401 |
| 16384 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 4067.7 mm² for local, sram, 840.0 mm² available | | | | | |
| 32768 | hbm |  | 4083.0 | 47.3 | 0.000 | 0.0 |  | 4.083 |
| 32768 | pinned index |  | 2798.1 | 41.5 | 1.430 | 245.0 | 0.899 ms | 253.206 |
| 32768 | lru 16 MiB | 0.00 | 4285.4 | 61.5 | 1.183 | 200.8 | never | 211.597 |
| 32768 | lru 16 MiB + state | 0.00 | 4285.4 | 61.5 | 1.183 | 200.8 | never | 211.597 |
| 32768 | lru 64 MiB | 0.17-0.72 | 3582.3 (1289.8) | 39.4 | 4.716 | 800.1 | 0.106 ms | 829.698 |
| 32768 | lru 64 MiB + state | 0.00 | 4277.1 | 47.3 | 4.716 | 800.1 | never | 830.392 |
| 32768 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 8110.9 mm² for local, sram, 840.0 mm² available | | | | | |
| 65536 | hbm |  | 5444.0 | 63.0 | 0.000 | 0.0 |  | 5.444 |
| 65536 | pinned index |  | 2922.2 | 51.5 | 2.859 | 490.1 | 0.882 ms | 508.925 |
| 65536 | lru 16 MiB | 0.00 | 5713.2 | 82.0 | 1.183 | 200.8 | never | 215.172 |
| 65536 | lru 16 MiB + state | 0.00 | 5713.2 | 82.0 | 1.183 | 200.8 | never | 215.172 |
| 65536 | lru 64 MiB | 0.00-0.37 | 5702.2 (3616.7) | 63.0 | 4.716 | 800.1 | never | 840.374 |
| 65536 | lru 64 MiB + state | 0.00 | 5702.2 | 63.0 | 4.716 | 800.1 | never | 840.374 |
| 65536 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 16197.4 mm² for local, sram, 840.0 mm² available | | | | | |
| 131072 | hbm |  | 8166.1 | 94.5 | 0.000 | 0.0 |  | 8.166 |
| 131072 | pinned index |  | infeasible: logic: SRAM consumes more area than the die: 1004.7 mm² for local, sram, 840.0 mm² available | | | | | |
| 131072 | lru 16 MiB | 0.00 | 8568.9 | 122.9 | 1.183 | 200.8 | never | 220.637 |
| 131072 | lru 16 MiB + state | 0.00 | 8568.9 | 122.9 | 1.183 | 200.8 | never | 220.637 |
| 131072 | lru 64 MiB | 0.00 | 8552.2 (8552.1) | 94.5 | 4.716 | 800.1 | never | 853.622 |
| 131072 | lru 64 MiB + state | 0.00 | 8552.2 | 94.5 | 4.716 | 800.1 | never | 853.622 |
| 131072 | on-die |  | infeasible: logic: SRAM consumes more area than the die: 32370.3 mm² for local, sram, 840.0 mm² available | | | | | |

Flip points: first context at which the option stops saving energy over `hbm` (cache arms at their worst and best allocation placement).

| option | dynamic, worst | dynamic, best | at model token period, worst | at model token period, best |
|---|---|---|---|---|
| `pinned index` | from 131072 (infeasible) | from 131072 (infeasible) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 16 MiB` | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 16 MiB + state` | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 64 MiB` | from 65536 (costlier) | from 131072 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `lru 64 MiB + state` | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) | from 4096 (costlier) |
| `on-die` | from 4096 (infeasible) | from 4096 (infeasible) | from 4096 (infeasible) | from 4096 (infeasible) |

Takeaways computed from these tables:

- Every on-die option that saves dynamic energy breaks even only below a token period of 0.068 to 0.92 ms; the model's own token period on this fabric is 174 to 179 ms, so leakage decides.
- Pinning the compressed keys saves 6% to 46% of the dynamic energy from 4096 to 65536 tokens; from 131072 tokens they no longer fit the die.
- Under the uniform assumption `lru 16 MiB` never reaches a hit rate of 0.9 (at most 0.00).
- Under the uniform assumption `lru 16 MiB + state` never reaches a hit rate of 0.9 (at most 0.00).
- Under the uniform assumption `lru 64 MiB` never reaches a hit rate of 0.9 (at most 0.69).
- Under the uniform assumption `lru 64 MiB + state` never reaches a hit rate of 0.9 (at most 0.00).
- Under the recent window assumption `lru 16 MiB` never reaches a hit rate of 0.9 (at most 0.00).
- Under the recent window assumption `lru 16 MiB + state` never reaches a hit rate of 0.9 (at most 0.00).
- Under the recent window assumption `lru 64 MiB` reaches a hit rate of 0.9 at 4096, 8192, 16384 tokens for some placement and at 4096 for every placement.
- Under the recent window assumption `lru 64 MiB + state` never reaches a hit rate of 0.9 (at most 0.00).

![Bytes read per token and dynamic energy per token by tier option](../figures/fig_kv_tier.svg)

<!-- kv_tier generated: end -->

## 5. Checks

* The selection reproduces the reference's own docstring example (`group_size=2, budget=2`), its
  `k = min(budget, candidates)` limit and its stable tie order (`tests/test_sparse_kv_stream.py`).
* Per-token read and write bytes match the closed forms of section 1 at $S = 4096, 4097, 4099, 131072$, and
  below the budget the query reads every position.
* The stream lowers to the same affine SCoP the cache model sends to HayStack, and its line demand equals
  the expanded spans line for line.
* In the archived four-case comparison (both selection models, hits and thrashing), symbolic
  HayStack counts (0753e076 with the counts adapter, warm-up references excluded) matched the
  saved pycachesim replay misses for every class
  (`python -m noblewoods.derivations.kv_tier haystack-check`;
  `data/derivations/kv_tier_haystack_cases.json`).
* Replay limits: with everything resident only the write-allocated appends miss; with one set smaller than
  a token every read line misses; a fully associative cache never gains misses from more capacity (LRU
  stack inclusion).

## 6. What this does not show

* **Selection statistics.** The two synthetic selection models represent independent uniform selection
  and selection of only the newest groups. There is a separate research trace of the reference
  indexer's selections on public-domain text and a permutation of the same tokens. The published
  replay generator can add those arms when supplied with a compatible recorded selection archive.
  The trace is outside the distributed study data and has no accompanying priced replay.
* Batch 1, one sequence. Larger batches multiply the resident data and the per-token traffic by the batch
  and share one cache.
* The `r - 1` uncompressed indexer keys of the unfinished group and their rotary phases (a fixed state of
  under 2 KiB per layer) are not in the stream.
* All hardware values are the 45 nm `fabric_hbm` preset's. At this node the whole cache does not fit on die
  even at short context. A denser node moves the area limit and the leakage, not the structure of the
  argument.
