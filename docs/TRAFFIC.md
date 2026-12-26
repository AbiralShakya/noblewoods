# What does a chip do for people who arrive at random?

`vlsr traffic` takes a model, a chip and a stream of requests with real prompt and answer lengths, and says how long people wait, how many a second one chip can take, and why the slow ones were slow. The default takes about twenty seconds and no Python. A model or chip priced for the first time takes minutes: its steps are priced once by the engine and kept.

## 1. One chip

```bash
vlsr traffic                                                     # Llama-3.1-8B on one A100 under vLLM, lengths of Azure's conversation trace
vlsr traffic qwen3_8b a100_vllm_graph --lengths mine.csv --rate 4 --first-token 1 --per-token 0.05
```

```text
@@DEFAULT@@
```

- **`--lengths`**: `azure-conv` or `azure-code` (production traces of November 2023, CC BY 4.0, fetched once), a CSV of yours with the columns `prompt` and `output`, or `512:128` for every request alike. Arrivals are at random (Poisson).
- **`--first-token`, `--per-token`, `--share`**: your limits. The highest rate is the most requests a second of which 99%, or your share, meet both.
- **`--slots`, `--step-tokens`, `--memory-share`**: the server's settings, vLLM's own by default. **`--vllm 0.7`** or `0.5` takes an older server's host time; `--host-ms` takes yours.
- **`--json`** gives everything as numbers.

## 2. Separate chips for reading and generating

```bash
vlsr traffic --chips 4 --split all                               # every way to part four chips, beside four that do both
vlsr traffic --chips 4 --split 2:2 --per-token 0.03
```

@@SPLIT@@

The cache moves over a link you state with `--link`, by default 24 GB a second, measured between A100 machines (derived from Splitwise, ISCA 2024, figure 14).

## 3. How far to trust it

@@TRUST@@

[Every comparison](results/traffic.md). To test it on your own server, [`repro/traffic/own_run`](../repro/traffic/own_run/README.md) sends the same requests at the same moments to one vLLM server and scores the answer. We have not run it yet.
