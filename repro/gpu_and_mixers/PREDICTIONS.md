# Predictions, written before the runs (Dec 22 2026)

Already seen when this was written: VLSR on the H100 for Llama-3.2-1B decode at batch 128 (graph mode: 4.46, 8.30, 20.3 ms at 768, 3,072, 10,240 tokens;
default eager mode: 57 ms at 2,048), and every published number below. Not seen: any other VLSR result named here.

1. FlashAttention-3 on the H100 (paper, Figure 5). VLSR's H100 preset has no attention loop, so it will give 900 to 989 TFLOP/s at every length, with no
   dependence on length once launches are left out. Published: 467 at 512 tokens, 648 at 16k (128-wide heads, no mask). VLSR 1.4 to 2 times too fast.
2. FlashAttention-4 on the B200 (paper, Figure 4). Tensor time equals exponential time for 128-wide heads, so VLSR gives close to 2,250 against 1,613 at 32k.
   It may refuse to run: the preset lists launch time and HBM efficiency as unknown.
3. FlashAttention-2 on the A100: the measured-kernel file was fitted to that paper, so it will agree within 7%. This is not a test.
4. By hand, no fit: tensor cycles plus exponential cycles, one after the other, gives a ceiling of 495, 660 and 791 TFLOP/s for heads of 64, 128 and 256 on the
   H100, and 208 and 250 for 64 and 128 on the A100. (I had noticed that these sit near the published long-sequence speeds. So this is an observation, not a test.)
5. Recurrent decode on the H100, 1.5B models, batch 128 (Mamba-3 paper, Tables 6 and 7). Mamba-2 kernel in fp32: VLSR near 0.20 ms against 0.409 published. GDN
   near 0.12 against 0.423. Whole step: VLSR 4.5 to 5.5 ms for Mamba-2 against 8.1, 3 to 4 for GDN against 7.9. VLSR too fast by 1.6 to 2.5 times.
6. Recurrent prefill, same source, 4,096 tokens by 128: published 130,000 tok/s for both. VLSR 250,000 to 300,000: twice too fast, as on the A100.
7. Llama-3.2-1B prefill, vLLM, same source: published 252,000 tok/s. VLSR 350,000 to 400,000.
8. nw45_vlsr, every layer Gated DeltaNet, batch 16, 4k: the classic roofline (matrix FLOPs over HBM bytes) puts it at about 8.7 FLOP/B against a balance of 5.1, so
   it says "buy multipliers". VLSR will say that twice the arrays gives under 8%, twice the HBM under 8%, twice the vector lanes 25 to 45%.
9. A write-avoiding recurrent decode (ReplaySSM: read the state, do not write it back each step) speeds the state kernel 1.4 to 1.8 times on GPUs as published. On
   nw45_vlsr the bytes saved give under 5%. The operations saved (one multiply-add per state element in place of three and a multiply) give more than the bytes.

Added after the first H100 and B200 runs (1, 2 and 5 were wrong in direction or cause: VLSR is too slow on both GPUs' attention), before the runs named here:

10. A100, Qwen3.5-2B prefill, 1 x 8,192. The released kernels write w, u, the triangular inverse and every chunk's state to HBM and read them back, and one kernel walks
    the chunks in order. By hand per layer: about 96 us (build) + 239 us (state loop, 128 chunks at the 1.87 us measured) + 115 us (output) = 450 us. VLSR's recurrence kernels
    should be near 200 us, which is 56% under.
11. H100, Mamba-2 kernels at batch 8, 4,096 tokens, 16 heads of 128, state 128: FLA measured 499 us forward, 205 us of it state passing. VLSR under 300 us.
12. nw45_vlsr, 8: as written above.
13. Attention by hand (attention_limits.py): cycles of a 128 x 128 block = tensor + exponential, one after the other, plus one constant per block of query rows, fitted
    on one curve (H100, 128-wide heads, no mask). I expect the other five H100 curves within 12%, and FlashAttention-4 on the B200 to be missed by 30% or more (too slow),
    because that kernel does overlap the two.

Before the first run of the prototype mixers (open_mixer.py, new_mixers.py) on a chip:

14. mamba2_open reproduces the engine's own Mamba-2 state kernel within 3% on the H100 (172 us at batch 128, fp32 state).
15. H100, batch 128: mamba2_replay's state kernel is 1.8 times faster than mamba2_open (bytes: 4.19 to 2.31 MB). Published for ReplaySSM kernels: 1.43 to 1.84.
    Mamba-3 at rank 4 costs the same as rank 1 within 5% (published: 0.431 against 0.399 ms in fp32, 8% more).
16. nw45_vlsr, batch 128: rank 4 is at least 1.5 times FASTER than rank 1, because the outer products leave the vector lanes for the arrays. ReplaySSM is at least 1.5 times
    faster too, for the same reason and not for its bytes.

After that run: 14 and 15 held (172.1 us, 1.72 times, 0%). 16 was wrong for rank 4: it is 2.4 times slower on nw45_vlsr, not 1.5 times faster. My ReplaySSM flush was written as a
rank-1 product every step; the algorithm does one rank-``window`` product every ``window`` steps. Corrected, and predicted again before running:

17. nw45_vlsr, batch 128: ReplaySSM's state kernel 1.8 to 2.2 times faster than Mamba-2's. Mamba-3 at rank 16: the two products cost what they cost at rank 4, because
    an array of 64 rows is as busy with 16 as with 4; the element-wise expansion of X and Y grows 4 times.
18. Muon on the H100, Qwen3-0.6B: 11.1 TFLOP of Newton-Schulz products (book, Part 3). The Gram Newton-Schulz post measured 24.8 ms for "Qwen-600M" with torch.compile and cuBLAS
    and 17.6 ms with its own symmetric kernels. VLSR's H100 file states no product efficiency, so I expect 12 to 15 ms: 40 to 50% too fast.
19. Llama-3.2-1B decode, 16 users at 24,576 tokens, H100: published 7.4 ms a step under vLLM. VLSR 4.0 to 4.6.
