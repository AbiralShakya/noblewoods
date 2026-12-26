# VLSR against LLMCompass, on LLMCompass's own A100 validation

Dec 18, 2026, overnight.

**Sources and setup:**
* LLMCompass: `src/`, cloned from github.com/PrincetonUniversity/LLMCompass at 2e015fd. Its A100 simulations were run
  as `ae/figure5/*/run.sh` runs them (`run_a100.sh`, Python 3.12 venv with torch and scalesim).
* Measured numbers: LLMCompass's published `ae/figure5/*/real_hardware/*_A100.csv`.
* VLSR: `nw/nw_a100.py` on the released A100 SXM4 80GB preset. Each op is its own
  one-op workload, with the shapes of LLMCompass's software model, in fp16.
* Collectives: the TP = 4 allreduce is priced on the preset's NVSwitch system.
* Tables: `COMPARISON.md` (every row), `comparison.json`, written by `compare.py`.

## Result: geometric-mean error factor against the A100 measurements

| suite | LLMCompass | VLSR | VLSR, no per-call overhead |
|---|---:|---:|---:|
| matmul, K = N = 12288, M = 64-32768 (10) | ×1.05 | ×1.36 (×1.12 without M = 8192) | ×1.40 |
| softmax, 4096 × N (11) | ×1.07 | ×1.80 | ×9.7 |
| layernorm, 4096 × N (11) | ×1.13 | ×1.44 | ×34 |
| GELU, 2^10-2^29 elements (20) | ×1.06 | ×1.06 | ×48 |
| GPT-3 175B layer, TP 4, prefill bs 8 × 2048 (10 ops) | ×1.12 | ×1.28 | |
| GPT-3 175B layer, TP 4, decode bs 8, KV 3072 (10 ops) | ×1.14 | ×6.8 | |

| GPT-3 layer total | measured | LLMCompass | VLSR |
|---|---:|---:|---:|
| prefill | 66.7 ms | 65.3 ms | 57.2 ms (−14 %) |
| decode | 1.11 ms | 0.97 ms | 0.95 ms (−15 %) |

## How to read it

* **Overhead constants.** The measurements are host-timed single calls (torch, `time.time()` around a synchronized
  call). LLMCompass adds a fixed per-call overhead to every single-op simulation, set per op type in its test
  scripts: matmul 21 µs, softmax 12 µs, layernorm and GELU 45 µs. These constants were chosen against these same
  measurements. "VLSR" adds the same constants, so the two tools' models are compared like for like. The
  A100 preset has no launch or minimum-kernel term, because NVIDIA publishes none.
* **VLSR is optimistic on large matmuls by 7-18 %.** It prices them at the full 312 TFLOP/s fp16
  tensor-core peak (M = 1024: 0.99 ms). cuBLAS reaches about 83 % of that (1.20 ms). A delivered-efficiency term
  per library would close it. That is the same structural gap the H200 calibration found.
* **The M = 8192 row is our mistake, not an anomaly** (corrected Dec 26). Each of LLMCompass's files holds two sweeps and our
  scripts keyed both by one number, so the last point of the second sweep, 8,192 x 32,768 x 32,768 at 61.1 ms, took the
  place of 8,192 x 12,288 x 12,288, which took 8.6 ms where VLSR says 7.9. The softmax and layernorm rows at N = 4096 have the
  same fault: they are 32,768 x 4,096. All were held out of the fit, so no constant depends on them.
* **Decode is where VLSR loses, for two reasons:**
  * **No per-kernel floor on the A100.** Its decode layernorm, GELU and softmax are 0.1-0.6 µs against 17-48 µs
    measured, and LLMCompass carries the floor. Applying the B300 lesson here (a measured `min_kernel_us` on the
    A100 preset) is the fix. It should be a measured A100 number, which LLMCompass's run does not give.
  * **The allreduce is 4.8× pessimistic** (125 vs 26 µs). Its whole time is the interconnect term: about twelve
    of the preset's 10.38 µs fixed per-step costs (Yao, measured with NCCL ring), plus about 1 µs of bytes. NCCL on
    NVSwitch does a 196 KB allreduce in far fewer latency-bound steps.
* **Prefill attention:** q·k and softmax are 1.5-1.8× optimistic. The cause is not checked; the likely one is
  that the measured torch path writes the 192 × 2048 × 2048 scores to HBM and reads them back, which a one-op
  workload does not charge.

**Overall:** on dense prefill GEMMs and bandwidth-bound vector ops, VLSR is within 10-20 % with no fitted
constants beyond the call overhead. LLMCompass is within 5-15 %, with per-op constants and a tiling search tuned on
this hardware. VLSR' gap is in calibration (per-kernel floor, per-library efficiency, NVSwitch allreduce), not
in the model's structure. The per-kernel floor exists as a term (`min_kernel_us`) and needs a measured A100 value; a per-library efficiency and an NVSwitch-aware allreduce are not modelled.

## Update, Dec 18 ~2:45 AM: A100 measured inputs fitted on half, scored on the other half

`COMPARISON.md` is now the held-out comparison. The all-points table from before the fit is
`COMPARISON_uncalibrated_all_points.md`.

**The split, fixed before fitting:**
* The four sweeps alternate by index: even points fit, odd points are held out.
* Of the GPT-3 layer ops, only the decode allreduce is used for fitting, because it alone pins the per-step latency.
  The other 19 layer ops are held out.
* That is 28 fit points (`fit/fit.py`, `fit/fit.json`).

**Fitted values, declared on the A100 preset** (`asserted:` entries plus `MEASURED (fit)` comments):

| input | fitted value |
|---|---|
| `sm_tensor` | calibrated mapper, `efficiency: {matmul: 0.879}`, `launch_overhead_us` 7.7 |
| `sm_fp32`, `sm_sfu` | `launch_overhead_us` 16.9 |
| `meta.kernel_counts` | layernorm 3 kernels, GELU 3 |
| `system.interconnect.latency_us` | 10.38 → 0.68 |

The model is linear in these inputs, which was checked with two probe runs. Each per-call cost is a launch term,
added to the step: it is not an overlap floor, because these measurements are eager, host-timed single calls.

**Held-out geometric-mean error factor:**

| suite (held-out points) | LLMCompass | VLSR | VLSR before |
|---|---:|---:|---:|
| matmul (5) | ×1.05 | ×1.51 | ×1.71 |
| matmul without M = 8192 (4) | ×1.06 | ×1.04 | |
| softmax (5) | ×1.04 | ×2.11 | ×11.3 |
| layernorm (5) | ×1.15 | ×1.68 | ×38.8 |
| GELU (10) | ×1.05 | ×1.10 | ×39.6 |
| GPT-3 layer, prefill (10) | ×1.12 | ×1.19 | ×1.28 |
| GPT-3 layer, decode (9) | ×1.15 | ×1.12 | ×7.0 |

| GPT-3 layer total | measured | LLMCompass | VLSR |
|---|---:|---:|---:|
| prefill | 66.7 ms | 65.3 ms | 63.9 ms |
| decode | 1.11 ms | 0.97 ms | 1.07 ms |

LLMCompass's constants were set on all of these measurements, so its column is not held out.

**What remains:**
* **Softmax and layernorm at N = 4096.** Measured 481 and 348 µs against 27 and 53 µs at N = 1024: torch switches
  kernels there, and VLSR misses it by 13× and 6×. Without that point, both sit at ×1.0-1.9.
* **The matmul outlier at M = 8192.**
* **Prefill q·k, softmax and layernorm** remain 1.4-1.6× optimistic.

The allreduce is now 1.42× optimistic in prefill, against 1.35× before: it is bandwidth-bound, so the per-step fix
does not help there.
