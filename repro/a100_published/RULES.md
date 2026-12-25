# Blind test on 30 published A100 changes: rules, fixed 25 December 2026 before any run

Engine: public main 0135af8c, unmodified. Answers sealed by another agent, SHA-256 a686433ecec1a4374b40ec871922a6c57b2dad8763b820ba0818e020cc30f897.
Known weakness of the blind: the predictor is a language model and may have met these papers in training. So the engine's number is the prediction, from these rules, with no hand adjustment.

1. Chip. Compiled, CUDA-graph or serving-engine runs: examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml, host launch excluded. Eager PyTorch and all training: examples/systems/calibrated/a100_train_eager.yaml with execution_style eager. If the eager style refuses a phase, examples/chips/a100_class.yaml. The 80 GB part stands for the 40 GB part.
2. Decode is priced at the middle of the generated text. A whole call is its prompt plus every decode step.
3. Models with a two-matrix feed-forward block (GPT-2, MPT, BLOOM, OPT) are given a three-matrix block of the same parameters (2/3 of the width).
4. Several GPUs: the preset's own 8-GPU NVSwitch network, --tp N. Data-parallel and FSDP communication is left out.
5. Activation checkpointing: a second forward pass.
6. Declined, scored as not answered: c02 c21 c29 (Transformer-XL's relative attention), c13 (a hand-written windowed kernel), c14 c24 (LoRA, frozen weights), c17 (one bare layer, phase not stated), c18 (Jamba in INT8, software not stated), c23 (Sophia), c25 (data loading inside one side only).
7. If the engine refuses a predicted case, that is a decline too, and says why.
8. Rival, on the same cases: a plain roofline. Time = the larger of operations / 312 TFLOP/s in 16 bits, 19.5 in FP32, 624 in INT8 and bytes of weights and cache read / 2.039 TB/s, over the whole step, divided by the GPUs.
Score: the factor between predicted and published ratio. Right direction when the published change is over 5%. Good: within 1.25. All cases reported.

## Amendments, 25 December 2026, before the answers were opened

A. BLOOM's three-matrix width is 38,232, not 38,229, so that it divides by 8.
B. a100_class.yaml is a chip file `vlsr run` does not take. It is the A100 preset with nothing overridden, so the preset itself is used.
C. Training runs get 1 TB of memory. The real ones fit by checkpointing and by sharding the optimizer, which `vlsr run` does not model; only time is asked here.
D. Steps are added as: micro-steps x (2 forward with checkpointing, else 1, + backward) + the optimizer's update / 8 where it is sharded over 8 GPUs (c05, c07, c08).
- score.py written before unsealing, sha256 3949b0712ebb10674a614a1b670853e0071db216620c07ca63f454a3a61987d0
E. MPT-7B's three-matrix width is 10,924 for c28, so that it divides by 4 (same reason as A). c12 is refused by the engine (eager training covers one chip): a decline under rule 7.
- predictions.json frozen 2026-12-25 13:02 PST, sha256 ebba603522591616f6be6541e67b2e8647a3528490db075c25283e2c389df1f2
