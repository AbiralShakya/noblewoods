# Training memory as published recipes keep it (Dec 22, 2026)

Predictions, written first: [training_memory.md](../predictions/training_memory.md). Everything here is an option of a whole training step (`phase: train` in the architecture request, or
`split_step.StepEdit`): `train_format`, `train_table`, `recompute`. With none stated nothing changes.

**Qwen4-35B-A3B, one sequence of 2,048 tokens, A100, AdamW.** Modelled; the step does not fit one card in any row, so its time is that of the same chip with enough memory.

| | Memory | Step | of it optimizer |
|---|---|---|---|
| As the builder makes it, 18 bytes a parameter | 1,019.5 GB | 1,354 ms | 953 ms |
| Lookup table updated by rows | 937.6 GB | 955 ms | 602 ms |
| and kept in host memory, BF16 gradients and moments, 16-bit remainders | 370.5 GB | 678 ms | 361 ms |
| and each layer run again in the backward pass | 355.9 GB | 727 ms | 361 ms |

- **The table was the mistake.** A step reads 32,768 of its 160 million rows. Clearing, reading and updating the rest took 0.40 s and moved zeros.
- **On the host link** the rows, with FP32 weight and moments, are 50 MB each way: 2.35 ms on PCIe 4.0, over before layer 1 needs them.
- **Llama-3.1-8B, one sequence of 2,048 tokens: 155.8 GB, or 83.0 GB** with `precision-aware-bf16` and layers run again, which fits an 80 GB A100 (85.9 GB) with 2.9 GB to spare. A real run
  also needs the framework's own memory, which is not counted, so this is the edge and not a recommendation.

## Predictions against runs

| | Predicted | Run |
|---|---|---|
| Memory, rows; host; `precision-aware`; its BF16 form; `adamw-8bit` | 937.6, 650.8, 510.6, 370.5, 441.6 GB | 937.6, 650.8, 510.7, 370.5, 441.7 GB |
| Time saved by updating rows | 0.30 s | 0.40 s: clearing the dense gradient was left out of the prediction |
| Optimizer traffic, 30 to 18 bytes a parameter | 0.60 of the time | 0.60 (602 to 361 ms) |
| Rows over the link | 2 to 3 ms | 2.35 ms |

The memory rows are the same arithmetic done twice, by hand and by the graph. They check the code and not the recipes.

## What it does not say

- **Quality.** Megatron offers BF16 moments and leaves them off by default. The 8-bit paper reports no loss on its tasks. Nothing here measures either.
- **8-bit moments cost more time than counted**: writing one searches a table of 256 values, and we count one conversion.
- Rows are counted once a token and hash. Repeated rows make the true number smaller.
- No published run of an n-gram table with its optimizer state in host memory was found. The method is that of recommendation models (FBGEMM and TorchRec); a public summary of DeepSeek's Engram code says it keeps
  the table on the devices when training.
- Fragmentation, the framework, and communication buffers are not counted.
- `vlsr run --phase train_fwd` and `train_bwd` price one pass each and still keep every attention score there. Ask for `phase: train`.
- Splits over many chips (`vlsr rack --formats`) do not take these options yet.
