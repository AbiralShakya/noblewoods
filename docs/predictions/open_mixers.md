# Mamba-3, RWKV-7 and ReplaySSM: predictions (Dec 22 2026)

Written before the engine versions ran. A prototype had run (repro/gpu_and_mixers); two of its assumptions were wrong, and are corrected here from the released kernels.

- **Mamba-3 decode** adds two outer products each step, not one: the trapezoidal rule also uses the last step's B and X (`mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py`). At rank R a state cell takes 1 multiply and 3R
  multiply-adds, all on the single-precision units. The prototype had one outer product, and put it on the matrix units.
- **ReplaySSM for Gated DeltaNet** rebuilds the state from the buffer every step, so it adds arithmetic. For Mamba-2 it does not (post, sections 5.1 and A.1).

| | Prediction |
|---|---|
| H100, 128 users, Mamba-3 rank 1 / rank 4, fp32 state | 172 to 185 us each, within 5% (published 0.399 and 0.431 ms for the whole mixer) |
| H100, ReplaySSM window 16, Mamba-2 and Gated DeltaNet | 1.7 to 1.8 times faster kernels (published 1.43 to 1.84) |
| nw45_vlsr, 128 users, Mamba-3 rank 4, products on the vector lanes / on the arrays | 3 to 4 times slower than rank 1 / 2 to 3 times slower |
| nw45_vlsr, ReplaySSM on Mamba-2, products on the vector lanes / on the arrays | 1.2 times faster / 2 times faster |
| nw45_vlsr, ReplaySSM on Gated DeltaNet, the same | 2 to 3 times SLOWER / 1.3 to 1.8 times faster |
| RWKV-7, 2,048 wide, 32 heads of 64, H100, 128 users | state kernel 43 us: a quarter of Mamba-3's state |
