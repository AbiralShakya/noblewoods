# One vLLM server on one A100 under the traffic VLSR simulates

Prepared, not run. It measures what `vlsr traffic` predicts: the same requests at the same moments, on one A100 80 GB (SXM), with vLLM 0.35.0 and Llama-3.1-8B in BF16. About 50 minutes of one GPU.

1. **Predict and commit first**, on any machine: `python predict.py`. It writes `requests.csv` (one draw of the Azure conversation lengths, arrivals at one a second) and `predictions.json`. Commit both before step 2.
2. **Measure**, on the GPU machine: `bash run.sh`. In a batch queue: one GPU, 8 CPU cores, 64 GB, 90 minutes, and nothing else on that GPU. It needs `vllm==0.35.0` in the active environment and the model in the Hugging Face cache (`unsloth/Meta-Llama-3.1-8B`), and writes `measured/*.json`.
3. **Score**: `python score.py`.

| File | What it does |
|---|---|
| `predict.py` | the requests and VLSR's numbers for five rates and three fixed batches |
| `run.sh` | starts the server with vLLM's own defaults for an A100, runs `client.py` for each point, stops the server |
| `client.py` | sends each request at its time, as token ids, streams the answer to its last token and keeps the time of every token; reads the GPU's energy counter |
| `score.py` | the table: measured, VLSR, error |

**What each part answers.** The five rates test the queue and the percentiles. The three fixed batches (1, 16 and 64 users, 1,024 tokens in, 256 out) test the step times without a queue, so a miss can be told apart: steps wrong, or queue wrong. One user against the engine's own step also gives the host's time between steps, `--host-ms`.

**The rule, fixed now.** The highest rate is supported if the measured one, between the last rate that meets 2 s and 100 ms at the 99% and the first that does not, holds VLSR's number or is within 20% of it.
