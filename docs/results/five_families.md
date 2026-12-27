# Five more model families: gpt-oss, Phi-4, OLMo 2, Falcon-H1, Granite 4 (Dec 26, 2026)

`vlsr` reads their `config.json` now. None needed a new kind of operation. Hand counts, committed before the importer was written: [five_families.md](../predictions/five_families.md). Tests: `tests/test_five_families.py`.

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## What each says that VLSR did not read

| | Only another name | Something VLSR has, in another place | New, and small |
|---|---|---|---|
| Phi-3 and Phi-4 | one matrix for query, key and value; one for gate and up | | |
| OLMo 2 | | norms behind the attention and the MLP and none before; the norm of query and key over all heads at once | |
| gpt-oss | `num_local_experts` | a window of 128 and full attention in turn; biases on the experts; MXFP4 for the experts only | one learned number a head in each softmax's sum |
| Granite 4 | the `mamba_*` keys, `shared_intermediate_size` | Mamba-2 or attention in a layer, then routed experts beside a dense MLP, or that MLP alone | |
| Falcon-H1 | the `mamba_*` keys | Mamba-2 and attention on the same input, their outputs added | |

## Checked

- **Parameters: 13 of 13 checkpoints equal to the last one**, against the tensor headers on Hugging Face. Five were counted by hand first. Eight were read without a count: Phi-4-mini, gpt-oss-120b, OLMo-2-32B, Falcon-H1-0.5B and 34B, Granite-4.0-H-Tiny, H-Micro and Micro.
- **One layer of a forward pass over 2,048 tokens: the operations of all matrix products and the bytes of weights, cache and state equal the hand count in 7 of 7 layers.**
- gpt-oss-20b's bytes add up to its files: 13,761,264,768 against 13,761,353,259 with headers.
- A backward pass does twice the products of a forward pass within 2%, and two chips by tensor share them within 5%.
- No field of the 13 files gives a warning that it was not understood.
- The graphs of the 16 models there before, generating, reading and training, are the same to the last operation.

**No speed was compared with a measurement.** The counts are checked, the times are the engine's: [what is known of them](../ERRORS.md).

## What binds them

Simulated, 16 users, 4,096 tokens, each checkpoint in its own format on the GPUs and in INT8 on our chip.

| tokens/s, and what most of the step waits for | A100 | B200 | our 45 nm chip |
|---|---:|---:|---:|
| gpt-oss-20b | 972, HBM | 1,872, FP32 units | 343, arrays |
| Phi-4 | 666, HBM | 2,556, HBM | 156, SRAM at the arrays |
| OLMo-2-7B, FP32 | does not fit | 1,110, HBM | 173, arrays |
| Falcon-H1-7B | 1,236, HBM | 4,866, HBM | 280, SRAM at the arrays |
| Granite-4.0-H-Small | 398, HBM | 1,166, HBM | 181, arrays |

- **gpt-oss on a B200 waits for the FP32 units, which widen its MXFP4 experts to BF16 for the product**, 3.8 of 8.5 ms. That is one way to run it. `vlsr rack --gpus 1 --formats native` multiplies MXFP4 as it is, where the chip can: 4,746 tokens/s in place of 1,872.
- OLMo 2 is published in FP32. `--format bf16` prices it as people serve it.
- Falcon-H1, 16 users: `nw45_vlsr3`, the split with more ports, loader and lanes, gives 415.5 tokens/s against 279.9 on `nw45_vlsr_realistic`, 1.48 times; 99, 98 and 88 of 100 assumed scenarios keep that order at x1.04, x1.10 and x1.22. At the same traffic it takes 4.5% more energy, which is not settled. The split was chosen on another model.

## Left out

- The scalar multipliers of Falcon-H1 and Granite 4: one multiplication a value, in kernels that touch it anyway.
- gpt-oss: the sink is counted as a parameter, an exponential and an addition a head, not as a further column of scores, 1 beside 4,096. Two further operations a value in its gate (a slope of 1.7, and 1 added) are not counted.
- The state is in FP32, as the reference recurrence computes it. The configs of Falcon-H1 and Granite 4 state no format for it.
- Training a quantized checkpoint needs `--precision weights=bf16`; the refusal says so. `vlsr follow` has no such option, so gpt-oss works there for generating only.
- Refused, with the field: biases on an MLP, on Mamba-2's or on Phi's projections, another norm or position scheme in Granite, MXFP4 outside the experts. A model of another family, such as OLMo 3, is refused by its `model_type`; a layer of it can be counted with `vlsr layer`.
