# Second blind test on published A100 changes: rules, fixed 25 December 2026, 13:16 Pacific, before the setups were seen

Engine: branch trust-report at 1b20bdd7 (engine behaviour 11), with the faults the first test found fixed. New sources, collected and sealed by another agent.
The same weakness: the predictor is a language model and may have met these papers. The engine's number is taken as it comes.

1. Chip. CUDA-graph, compiled or serving-engine runs: examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml, launch excluded. Eager PyTorch training: examples/systems/calibrated/a100_train_eager.yaml with execution_style eager, launch excluded, as its own documentation asks. Training compiled by a framework (Megatron, DeepSpeed, JAX): the same file, since they launch kernels one by one, except JAX: compiled style.
2. Number formats: the recipe a serving library would use (--format). Weight-only INT8: int8-weights. 4-bit AWQ or GPTQ: int4-awq, int4-gptq. FP16 is priced as fp16, BF16 as bf16. Training: the engine's default.
3. Decode at the middle of the generated text. A whole call is its prompt plus every decode step. Continuous batching at a stated number of requests is that batch.
4. Two-matrix feed-forward blocks get three matrices of the same parameters, rounded to a multiple of 8.
5. Several GPUs: --tp N on the preset's own network. Data-parallel and FSDP communication is left out.
6. Activation checkpointing: a second forward pass. Memory 1 TB in training.
7. Declined in advance, because the README now says so or VLSR cannot express it: eager PyTorch decoding; training split over GPUs; frozen weights; attention kernels of a source's own; optimizers other than AdamW, SGD, Lion and Muon; layers VLSR has no model of; anything whose batch or lengths are not stated.
8. If the engine refuses, that is a decline and the reason is given.
9. Rival: the plain roofline of the first test, unchanged.
Score: as the first test. Reported whatever it is.

## The setups were opened at 13:25. Before any run:

Declined under rule 7: d08 (number of requests not stated); d13 d14 d17 d18 d19 d21 (eager decoding); d15 d16 d25 (training split over GPUs); d27 d28 (Mamba-1 layers).
Answered: d01 to d07, d09 to d12, d20, d22, d23, d24, d26, d29, d30.
Readings the rules left open:
- d22 is one eager pass over a prompt, no decoding: a forward pass in the eager style, as c06 was.
- d20: recomputation on, as the source's script has it. Eight micro-steps, one update.
- d23: FP32 on the scalar units against BF16. The source's own attention is not fused; VLSR prices FlashAttention.
- d26: 64 sequences a GPU.
- d29, d30: llm.c launches hand-written fused kernels, so the compiled style of the training file.
- d30: the PCIe board is the same chip with 1.555 TB/s and a 250 W limit, against 2.039 TB/s and 400 W.
- d09: --format int8 against --format int4-gptq.
- The rival has no term for an optimizer; for d24 it is given Muon's products by hand (five iterations of three products), for d26 the window's share of the attention, for d30 nothing changes.
- d26 is refused by the engine (the eager style has no windowed attention): a decline under rule 8.
- predictions.json frozen at 13:27, sha256 ddc3b89752f32e316b9457bd5d63ae332bb8d765606b8959650d90caa684c322; predict.py f97b93f687dcd13d16554f84c98a204b6ed3699d9d29afba04904cc0aa00e7f3
