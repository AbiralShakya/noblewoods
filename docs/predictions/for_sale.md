# Chips for sale on one footing: predictions

Written 26 December 2026, 19:56 Pacific, before any Ramulator gather of this repository was read for this purpose.

**What was found first.** Qwen4-35B-A3B, 64 users, 4,096 tokens: 1,419 tokens/s on an A100, 1,103 on an H100, which has 1.64 times its bandwidth and 3.2 times its arithmetic. At one user 46 against 289. Three inputs differ in kind:
short scattered reads of the HBM (A100: 0.687 of the peak, measured; H100 0.034 and B200 0.028: one burst a row miss in one bank, a floor), launches of kernels (charged on the A100, 7.7 and 16.9 us of eager PyTorch; stated for the H100, 10.9 us, and left out; not stated for the B200),
and the recurrent state (one kernel on the A100, vLLM's; five passes over the state on the H100 and the B200).

**Method for the reads.** The measurement on the A100: every SM reads rows of 256 bytes at random addresses, 1,400 of 2,039 GB/s. The same pattern in Ramulator: rows of 256 bytes, reads only, the controller's queue, all banks.
How an A100 spreads 256 bytes over its channels is not published, so it is one row in one channel at one end and 64 bytes a channel at the other.
By hand, HBM2E at 3.2 Gb/s: four activations every 16 ns a pseudo-channel. 256 bytes each give 64 GB/s where the pins carry 25.6: the banks do not bind, and what is lost is turnaround and refresh. 64 bytes each give 16 GB/s, 0.62 of the pins.

1. HBM2E, 256 bytes in one channel: 0.80, between 0.70 and 0.90. In four pieces of 64: 0.55, between 0.45 and 0.62. The measurement, 0.687, lies between the two.
2. The rule given beforehand: the method is used where it lands within 20% of the measurement on HBM2E, 0.55 to 0.82. I expect the first to pass at the edge.
3. HBM3 at 256 bytes: 0.75 to 0.90 of the pins. The H100 then gives 1,750 to 1,850 tokens/s at 64 users with the reads alone, and 1,900 to 2,100 with the fused recurrent kernel too: 1.35 to 1.5 times the A100.
4. Launches left out on both: the A100 at one user goes from 46 to 210 to 240 tokens/s, and the H100 is 1.3 to 1.6 times as fast there too.
5. The B200's tokens/s for this model move by under 1% from the reads and by 5 to 15% from the fused kernel. Models without scattered reads or a recurrent state do not move at all.
6. In ERRORS.md: rows about H100, B200 and B300 with dense models do not move. Rows of the B300 with Qwen3.5 (Gated DeltaNet) may.
