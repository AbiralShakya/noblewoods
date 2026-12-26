# CXL memory under load: predictions (Dec 26 2026)

Written before the latency-bandwidth curves of the source were opened. Code: `vlsr.memory_tiers.loaded_latency`. Nothing in it is fitted.

**Source.** Liu et al., arXiv:2409.14317, four real CXL devices measured with Intel's Memory Latency Checker.
**Already seen, and used as input:** its Table 1, the unloaded latency and the peak read rate of each device, and its kind and number of DRAM channels.
**Also seen:** the abstract and the poster's headline, that CXL devices show tail latencies of microseconds even when their bandwidth is not used up. My model has no cause for that. I have read about this paper before and do not remember the curves.
**Not opened:** the figure and the text on latency under load.

**The model.** A channel serves one line at a time and stops for a refresh. Both numbers are the standard's. So latency should stay near its unloaded value until about 80% of the peak rate and then turn up sharply.

| Device | Unloaded, given | Peak, given | 50% of peak | 80% | 90% | 95% |
|---|---:|---:|---:|---:|---:|---:|
| CXL-A, 2 x DDR4 | 214 ns | 24 GB/s | 238 ns | 309 ns | 428 ns | 665 ns |
| CXL-B, 2 x DDR5 | 271 ns | 22 GB/s | 286 ns | 332 ns | 408 ns | 560 ns |
| CXL-C, 2 x DDR4 | 394 ns | 18 GB/s | 419 ns | 493 ns | 616 ns | 863 ns |
| CXL-D, 4 x DDR5 | 239 ns | 52 GB/s | 254 ns | 298 ns | 372 ns | 519 ns |

DDR4 devices use 16 Gb dies (550 ns every 7.8 us), DDR5 devices 16 Gb dies (295 ns every 3.9 us). The die density is not stated in Table 1; it is my assumption.

**What I expect to be wrong.** The devices' own controllers queue and arbitrate, and the test's traffic comes in bursts, not at random. Both add latency earlier than I have it. I expect to be too low from 50% of the peak up,
by 10 to 30% at 80%, and I expect the FPGA device, CXL-C, to be the worst. At the peak itself the latency is set by how many reads the CPU keeps waiting, which is not predicted.
