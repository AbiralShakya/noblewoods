# One file between the model team and the machine team

27 December 2026 (UTC). D is an analytical estimate (`vlsr.estimate`), the A100 a simulation by the engine; nothing here was measured. No variant was trained, and nothing here says how well one would learn. [Prediction](../predictions/workload_file.md), committed first. The file: [WORKLOAD_FILE.md](../WORKLOAD_FILE.md).

**A step of a model is now one JSON file that runs without the model. Read back, it gives the engine's and the estimate's seconds and joules to the last digit.** It is the operation table VLSR already had, with a page about it that is worked out from the operations and refused if it disagrees.

**What two such files say:** make all 40 layers of Qwen4-35B-A3B recurrent, not attention, and the arithmetic falls by a factor 1.16 on an A100. **The step gets 2% slower there, and no bandwidth recovers the 1.16. On split D the same files give 1.34 times faster, where arithmetic promises 1.06.** The machine decides, not the FLOPs.

```python
before, after = wf.read("attention_step.json"), wf.read("recurrent_step.json")
print(wf.page(wf.compare(before, after, wf.Estimate(yaml.safe_load(open("my_chip.yaml"))))))
```

That is the core of [your_machine.py](../../repro/workload_file/your_machine.py), 13 lines. It ran from a clean `pip install` with the two files and a chip file, in 5 seconds.

## The answers, for all attention against all recurrent

Decode, 16 users, 4,096 tokens, INT8 weights, BF16 cache, FP32 state. The same two files on every machine.

| | Answer |
|---|---|
| Contractions gone, 40 each | `q_proj`, `k_proj`, `v_proj`, `o_proj`, the index's projection and scores, and `Y[c,m,n] += A[c,m,k] B[c,k,n]` twice: `qk` (c 32, m 8, n 2,048, k 256) and `pv` (n 256, k 2,048) |
| Added, 40 each | `in_proj_qkv` (m 16, n 8,192, k 2,048), `in_proj_z`, `in_proj_ab`, `out_proj`; and the state update, which is element work, not a contraction in the file |
| Reductions that wait for other chips, tp 8 | One all-gather a layer fewer: 10 KB, waits for `indexer_proj` on all 8 chips. The all-reduce after the mixer stays, 32 KB, and now waits for `out_proj` |
| Must stay between steps, a request | 85 MB of state at any context, against 2.1 KB a token a layer: 346 MB at 4,096 tokens. The server may drop either and rebuild it by reading the request again |
| Fits | 56.9 GB against 60.9; both fit D (103 GB) and an A100 (86) |
| Under half of peak on D | Expert products, 15 and 30%: a tile serves 1 or 2 tokens and waits 6.03 clocks for the bus. `mix_down`, 47%, and `router`, 40%: 4 output blocks keep half of the arrays busy. `inject_w`, 1%: one block, 6% of a tile. Attention's `qk` and `pv`, 40%, are gone: 8 tokens in 20 clocks of sum ports |
| Under half of peak on an A100 | Every product with weights. Experts reach 0.6 to 1.1%, all waiting for HBM |

## The bandwidth that gives back the arithmetic's advantage

| ms, and all attention over all recurrent | Attention | Released | Recurrent | Gain | Arithmetic | Bandwidth needed |
|---|---:|---:|---:|---:|---:|---|
| D | 39.8 | 32.2 | **29.6** | **1.34** | 1.06 | Has more than the advantage at any bandwidth from 1/64 of today's |
| A100, each kernel launched | 22.5 | 20.3 | **19.5** | 1.15 | 1.16 | HBM x 1.09. But the gain is launches: recurrence has fewer kernels |
| A100, launches free | **10.5** | 10.5 | 10.7 | **0.98** | 1.16 | **None.** With every memory and wire 64 times as fast it is 0.93 |

- **A100, launches free:** all variants move nearly the same bytes, and HBM sets 98% of the step. With endless bandwidth, what is left is the wait for the first and last bytes of each kernel, and recurrence has more of it. That needs shorter latency or fewer kernels, not bandwidth.
- **D:** attention's keys, scores and sums share the local SRAM's ports, and recurrence does not touch them. So it gains more than its arithmetic.

## Where the order turns

Context at which all recurrent becomes faster than all attention:

| | 1 user | 16 | 64 |
|---|---:|---:|---:|
| D | 670 tokens (1,300) | 570 (750) | 590 (800) |
| A100, launches free | never up to 32,768 (79,000) | 11,800 (5,900) | not before memory is full, at 4,096 (2,200) |
| A100, each kernel launched | at every context | at every context | 3,700 |

In brackets, the prediction by hand. **So a model team that measures on an A100 with a good compiler would keep attention at 4,096 tokens, and the same team on D would not.** On the A100 the difference is 2%, a tie at this model's accuracy; on D it is not.

## Against the prediction

- **Right:** the two machines disagree at 4,096 tokens and 16 users; D by 9% and 24% of the released step (5 to 15 and 15 to 35 predicted), the A100 by under 2%; 80 MiB of state; two all-reduces a layer and one all-gather for the index; which products are below half of peak on D.
- **Wrong:** I forgot launches. As shipped, the A100 preset launches some 1,600 kernels a step, half of its time at 16 users, and that puts recurrence ahead.
- **Off:** the crossovers on D are 0.5 to 0.8 times mine. On the A100 at 16 users it is twice mine.
- Cache: 2.1 KB a token a layer, not 2.6.

## Limits

- The state update has no index expression in the file: the operation table holds it as element work.
- "Bandwidth needed" on the A100 divides terms of the engine's ledger with its plan held. A new plan could use the bandwidth better.
- The A100 runs used the analytic mapper with each kind of layer simulated once (0.02% off the whole step). At one user its times wander by 10% with context as plans change.
- The engine on D gives 30.9, 32.9 and 39.1 ms, so 1.27 and not 1.34. The order is the same.
- "Launches free" leaves out three cost terms. It is a bound, not a compiler.

```bash
python repro/workload_file/variants.py files DIR      # the three files, seconds
python repro/workload_file/variants.py compare        # the pages above, a minute on 16 cores
python repro/workload_file/variants.py turns          # the crossovers, three minutes on 16 cores
python repro/workload_file/your_machine.py DIR/attention_step.json DIR/recurrent_step.json repro/chip_choice/nw45_split_d.yaml
```
