# Prediction: another 4 MiB of SRAM or another matrix array, on a phone's chip

26 December 2026, before the map was run. Script: `examples/experiments/phone_sram_or_array.py`. Every number of the machine is invented: one 128x128 INT8 array at 1 GHz, 128 lanes, 4 MiB of SRAM, LPDDR5X at 68.3 GB/s. 4 MiB and one array take the same 1.3 mm2. Analytic mapper, one user. The arithmetic below is an analytical estimate; the results will be simulations.

**Seen before writing:** Qwen3.5-2B, generation at 512 tokens, AccelForge: 4 MiB give 1.004, and 4.19 MB of the recurrent state move from the memory into the SRAM.

The step of one token reads all weights once. At 58 GB/s that is 34 ms for 2 GB, 21 ms for 1.2 GB and 138 ms for 8 GB, against 0.12, 0.07 and 0.5 ms of multiplications. 4 MiB save at most 8.4 MB of traffic for a state that is read and written, and 4.2 MB for a cache that is read.

1. Generation: a second array gives 1.000 everywhere. 4 MiB give at most 1.005 on Qwen3.5-2B, 1.004 on Llama 3.2 1B and 1.001 on Llama 3.1 8B. What crosses is the recurrent state on the first and the key and value cache on the others.
2. Prompts: the array gives 1.5 to 1.9 at 512 tokens and 1.8 to 2.0 at 4,096. 4 MiB give under 1.01.
3. The second array stops paying where a prompt's multiplications take as long as its weights: 16,384 tokens x bytes / 58 GB/s x 1 GHz = 280 tokens, on every model alike, since both sides grow with the weights. Between that and half of it the gain shrinks to nothing.
4. 4 MiB never reach 3% of generation between 1 and 64 users: state grows with users as traffic does, and the SRAM does not.
