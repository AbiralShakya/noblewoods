# The depth of a recurrent prefill: prediction (Dec 22 2026)

Written before the term was in the engine. The state kernel of a chunked Gated DeltaNet walks its 64-token chunks in order, so it takes at least (chunks) x (time of one chunk), however many processors are idle.
One chunk takes 1.87 us on the A100 at 8,192 tokens (docs/results/gpu_timing_power.md, a profile of Dec 21). The 16,384-token run (1.85 us) is the only check. This was seen before the term was written.

- A100, Qwen3.5-2B, one prompt of 8,192 tokens: the state loop goes from about 33 us to 239 us a layer. The recurrence goes from 56% too fast to about 35% too fast. The rest stays unexplained.
- Four prompts: the state loop still takes 239 us. Without the term the engine gives four times its one-prompt time.
- 128 prompts: no change, since the arithmetic is then longer than the depth.

# Two arrays for half as many more vector lanes: prediction for whole models (Dec 22 2026)

One-layer results had been seen (repro/gpu_and_mixers/runs). Whole models had not. On nw45_vlsr at 16 and 128 users I expect Qwen3.5-2B (18 recurrent layers, 6 attention) to gain 5 to 15%, because feed-forward layers lose
a quarter of the arrays, and Nemotron-Cascade-3 or a dense attention model to lose 5 to 25%.
