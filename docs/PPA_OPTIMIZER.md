# PPA optimizer

**Experimental.** Its model is a fit to today's design points; check any optimum it proposes with a simulator run.

`vlsr/ppa_optimizer.py` optimizes power, performance and area by search and root-finding over **stored**
per-op ledgers. It never runs the evaluator and has no learned or LLM component. The ledgers are not in this repository,
so the solvers below cannot run from a fresh checkout; this page documents the method.

**Ledger folder.** `VLSR_PPA_LEDGERS` names the folder that holds the ledgers, read when `vlsr.ppa_optimizer` is first
imported. Its default is `data/ppa_ledgers` in the checkout. The optimizer reads these files from it, for batch
`B` = 1 and 16:

```
dossier/data/mbu_ops_pf_b{B}.json                   per-op times, terms, energy and bytes of the base design
qwen4_circuits/data/vclass_prof_eng_b{B}.json       vector class cycles per kernel (divide and cast shares)
```

Without them every solver raises `LedgersUnavailable` (a `FileNotFoundError`) that names the missing file, and the
design card reports its optimum as not computed.

* **Model.** Each op of a stored run is re-timed by its own rule (max of its terms, or array phase then vector phase
  for fused kernels, plus a fixed residual so the base reproduces exactly), with each unit's term scaled by its count:
  arrays, vector lanes (x128), state-engine lanes, pipelined dividers, operand converters, the shielded low-swing bus
  (half the tracks) and the state-storage scheme. Energy is the ledger's events plus power x step time, with clock
  gating (none, coarse, per PE), power gating and the SRAM cell class priced from ngspice measurements. Every
  approximation is named A0-A16 in the module docstring.
* **Validation.** `validate()` re-times 17 stored runs: within 2 % except 4 arrays at batch 16 (+3.3 %) and the final
  design at batch 16 (+2.0 %).
* **Solvers.** `balance(budget, batch)`: branch on the lumpy units (engine block, array count), greedy fill of the rest
  by marginal tok/s per mm^2, checked against `exhaustive()`; `marginals()` at the optimum. `pareto(batch)`: exact
  enumeration of the discrete options. `targets(design, batch, tok_s, j_tok)`: the scale each single number would need
  (bisection), or "cannot be reached by this number alone". `flip_points()`: where each recommendation changes, against
  the registry status's uncertainty band.
