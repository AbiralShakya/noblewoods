# PPA optimizer

**Experimental.** Its model is a fit to today's design points; check any optimum it proposes with a simulator run.

`noblewoods/ppa_optimizer.py` optimizes power, performance and area by search and root-finding over **stored**
per-op ledgers. It never runs the evaluator and has no learned or LLM component.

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
* **Run.** `nw_local_changes/ppa_optimizer/run_ppa.py` writes `nw_build/PPA_OPTIMUM.md` and `nw_build/ppa_pareto_b16.png`.
