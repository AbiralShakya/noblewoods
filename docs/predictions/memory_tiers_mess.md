# LPDDR5X, DDR5 and HBM under load: predictions (Dec 26 2026)

Written before the curves were opened. Code: `vlsr.memory_tiers.loaded_latency`, unchanged since the CXL comparison. `python repro/loaded_latency_mess.py`

**Source.** Measured latency-bandwidth curves of the Mess benchmark (MICRO 2024), github.com/bsc-mem/Mess-Results: NVIDIA Grace `NEON_NATIVE`, Xeon 8480+ `MN5-GPP/regular/AVX512`, Xeon Max 9480 `MN5-HBM/HBM`, NVIDIA H100 `MN5-ACC/GPU`. Read-only traffic. These four were chosen by name.
**Seen and used:** the two ends of each read-only curve, taken by a script that printed nothing else: the latency at the lowest rate and the highest rate. And each page's table of the machine.
**Not opened:** the other points and the pictures.
**Known by now:** that the same model was 32 and 45% too high near the peak of two CXL devices, and 13% too low on a third.

| System | Unloaded, given | Peak, given | 50% of peak | 70% of peak | 80% of peak | 90% of peak | 95% of peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA Grace, LPDDR5X | 170 ns | 483 GB/s | 183 ns | 200 ns | 222 ns | 288 ns | 419 ns |
| Xeon 8480+, DDR5-4800 | 117 ns | 241 GB/s | 130 ns | 148 ns | 170 ns | 236 ns | 368 ns |
| Xeon Max 9480, HBM2e | 154 ns | 606 GB/s | 174 ns | 202 ns | 237 ns | 342 ns | 552 ns |
| NVIDIA H100, HBM3 | 364 ns | 1571 GB/s | 384 ns | 412 ns | 447 ns | 551 ns | 759 ns |

Assumed: 16 Gb dies and the refresh of all banks at once (LPDDR5X 280 ns every 3.9 us, HBM 350 ns). A controller may refresh bank by bank instead. Then the curve would be flatter than this up to 90%.

**What I expect.** Too high at 90% and above for Grace, by 20 to 60%, since the CXL devices were and since Grace probably refreshes bank by bank. Within 15% up to 70% for the two processors. Too low for the H100 at every share, because a GPU's own queues between its cores and its memory are not in the model.
