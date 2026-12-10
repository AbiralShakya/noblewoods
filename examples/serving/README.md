# Serving configurations

Run `noblewoods design examples/serving/prefill_decode.yaml` from the source checkout. Evaluation reads pinned model metadata and, for speculation, tokenizer metadata from Hugging Face or the local cache. Use `--inspect` to check the physical layout without loading model assets and `--json-out` to write the report.

| File | What it exercises |
| --- | --- |
| `decode.yaml` | One model stage with the concise single-pool syntax. |
| `prefill_decode.yaml` | Different prompt and generation pools with KV readout, transport and writes. |
| `attention_ffn.yaml` | Attention and KV on HBM hardware, feed-forward weights in SRAM, and activation transfers at layer boundaries. |
| `speculative.yaml` | Proposal and verifier stages sharing a pool, with distinct placement rules and an explicit acceptance policy. |

The multi-stage examples price each pool and the transfers connecting it to other pools. Each pool reports installed memory supply and its consuming logic's intake per rank. The speculation report counts expected committed output tokens across the batch per round, including the verifier's token, and reports the probability that the draft needs a full-batch catch-up call. The prompt and generation example applies SLO thresholds in seconds to isolated service estimates. Arrival and queue delays require an explicit workload simulation.
