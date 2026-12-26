# `vlsr traffic` against published servers

Every run here is a published one, on one A100 under vLLM. VLSR's numbers were [committed](../predictions/traffic.md) before the measured ones were opened. Two columns: what was predicted, and what VLSR gives now, after the faults the earlier runs found were fixed. Only the first is a test. The scripts are in [`repro/traffic`](../../repro/traffic/README.md).

@@SUMMARY@@

## The most a server does

| Run | Quantity | Measured | Predicted | Error | Now |
|---|---|---:|---:|---:|---:|
@@CAPACITY@@

## Times

| Run | Quantity | Measured | Predicted | Error | Now |
|---|---|---:|---:|---:|---:|
@@TIMES@@

## What the misses were

- **The PCIe board: 63% too high.** The first prediction of a busy server failed the rule written down with it. Three things were wrong. VLSR did not know that vLLM's attention kernel on an A100 goes over each cache once a query head, and not once a group of heads, in a step that also reads prompts. It let every prompt in a step use the slack beside the reading of the weights, where there is one such slack a step. And the board's 300 W were taken at NVIDIA's own 90% of the SXM module; VLSR's own power limit, which slows a step in proportion, errs to the other side. The first two are fixed. The third is not: with 90% the rates are now 17 to 23% too high, with VLSR's limit 11 to 16% too low.
- **The burst: the wrong way.** 200 requests in ten seconds were served faster than VLSR says a chip can read their prompts. The source does not state the lengths; they were taken as the benchmark's defaults. Either they were shorter or a cache held them. The miss stands.
- **The 1B model: the host.** Its step takes 3 ms on the GPU, and the server took 8.6 to 30 ms a token. The time published for that month's vLLM, 0.8 ms and 0.018 ms a request, closes about half of the gap; at 400 users the tokens a second are still 1.7 times too high. The rest is unexplained. Do not use this where a step takes a few milliseconds.
- **First tokens at the median are low**, by 40% on the busy servers even now. The web server and the splitting of text are not in VLSR, and a real client's requests come in clumps.

## The queue itself

One request served at a time, against the formula for the mean wait, in service times (`python repro/traffic/queues.py`):

| Queue | Load | Requests | VLSR | Formula | Error |
|---|---:|---:|---:|---:|---:|
| M/D/1 | 0.3 | 800,000 | 0.2150 | 0.2143 | +0.3% |
| M/M/1 | 0.3 | 800,000 | 0.4302 | 0.4286 | +0.4% |
| M/D/1 | 0.9 | 3,200,000 | 4.479 | 4.500 | -0.5% |
| M/M/1 | 0.9 | 3,200,000 | 8.981 | 9.000 | -0.2% |

A reading chip and a decoding chip that serve one at a time are two M/M/1 queues in a row, and each has the time in the system of its own (Jackson), within 5% over 30,000 requests. `tests/test_traffic.py` checks these in seconds, and that every second of every request has a cause.

## Separate chips

@@SPLIT@@
