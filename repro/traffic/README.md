# Published servers under traffic, predicted first

`docs/results/traffic.md` has the results and `docs/predictions/traffic.md` the predictions as they were committed. No script here needs a GPU except `own_run`.

| Files | What |
|---|---|
| `setups.json`, `busy.json`, `later.json`, `users.json`, `nanbeige.json` | what each source says about its runs, and nothing of what it measured |
| `predict*.py`, `*predictions.json` | VLSR's numbers, committed before the measured ones were opened. The code has changed since: a new run of a script gives today's numbers and overwrites them, so give `git` the last word |
| `score*.py` | the measured numbers, and the error of each prediction |
| `after.py`, `after.json`, `small_after.json` | the same runs with VLSR as it is now |
| `sharegpt.py` | the exact requests of vLLM's benchmark, rebuilt from the public data set, which is not in this repository |
| `queues.py` | the server against M/M/1 and M/D/1 |
| `a100_*.yaml`, `nanbeige/`, `llama2_7b.json` | the boards and models that VLSR does not ship; the model files are their authors' configurations, without weights |
| [`own_run`](own_run/README.md) | the same traffic on one A100 of your own: prepared, not run |
