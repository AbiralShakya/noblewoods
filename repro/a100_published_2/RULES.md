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
