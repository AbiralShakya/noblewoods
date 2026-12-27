# Another 4 MiB of SRAM, or another matrix array, on a phone's chip

26 December 2026. Simulations of a machine whose every number is invented (one 128x128 INT8 array at 1 GHz, 4 MiB of SRAM in 64 one-port macros, 128 lanes, LPDDR5X at 68.3 GB/s, one user, analytic mapper). The reasons hold for that machine; put your own tables in.
Prediction, committed first: [phone_sram_or_array.md](../predictions/phone_sram_or_array.md). Again: `python examples/experiments/phone_sram_or_array.py`.

**Neither pays alone. For generation both are worth under 0.5%, because every token reads all weights from LPDDR5X. For prompts the second array is worth nothing until the new SRAM's ports come with it; the two together give 1.08 to 1.41 times.**

4 MiB and one array take the same 1.3 mm2; both together 2.6, 7.2 of 8 mm2 (estimates). Times as fast as the base:

| Model | Work | Tokens | Base, tokens/s | 4 MiB | Array | Both, with 128 macros a clock | What moves into the SRAM |
|---|---|---:|---:|---:|---:|---:|---|
| Qwen3.5-2B | generate | 512 | 28.3 | 1.004 | 1.000 | 1.004 | 4.2 of 18.9 MB of recurrent state |
| | generate | 4,096 | 28.0 | 1.004 | 1.000 | 1.004 | the same |
| | prompt | 512 | 5,757 | 1.001 | 1.000 | 1.188 | the same |
| | prompt | 4,096 | 5,380 | 1.000 | 1.003 | 1.320 | the same |
| Llama 3.2 1B | generate | 512 | 44.2 | 1.003 | 1.000 | 1.003 | keys and values |
| | generate | 4,096 | 41.7 | 1.003 | 1.000 | 1.003 | keys and values |
| | prompt | 512 | 7,116 | 1.002 | 1.000 | 1.166 | keys and values |
| | prompt | 4,096 | 2,239 | 1.000 | 1.000 | 1.075 | keys and values |
| Llama 3.1 8B | generate | 512 | 7.6 | 1.001 | 1.000 | 1.001 | keys and values |
| | generate | 4,096 | 7.4 | **0.989** | 1.000 | 0.989 | keys and values; every working buffer moves **out** |
| | prompt | 512 | 1,531 | 1.000 | 1.000 | 1.410 | keys and values |
| | prompt | 4,096 | 789 | 1.000 | 1.000 | 1.226 | keys and values; the logits move out |

**Why the array alone gives nothing.** An array of 128 columns reads and writes a 4-byte sum in each column every clock: 1,024 bytes, which is all that 64 macros of 16 bytes give. A second array waits. Control, Llama 3.1 8B, prompt of 512: half the macros a clock 0.58, twice the macros without a second array 1.07, with it 1.41. Then most products wait for LPDDR5X.
**Where it turns.** Both together start to pay from about 295 tokens of prompt on Llama 3.1 8B: below that, reading the weights takes longer than multiplying. 4 MiB never reach 3% of generation on Qwen3.5-2B between 1 and 64 users.

## Found on the way: more SRAM made a step slower

Llama 3.1 8B, 4,096 tokens, generating: 4 MiB more and the step is 1.1% **slower**. The planner gives the caches the first claim on the SRAM. With 8 MiB the caches fill it whole, and the scores, the logits and all other working buffers go to LPDDR5X: 50 MB a step more.
It is the same rule that makes 64 users slower than 16 on Qwen3.5-2B in [two_port_macro.md](two_port_macro.md). It is a fault of this engine's placement and says nothing about SRAM. A plan that keeps room for the buffers first would remove both. The engine was not changed here.

## Against the prediction

- **Right:** generation, all of it: the array 1.000, 4 MiB at most 1.004, and which tensor crosses. No turn in users.
- **Miss, and the main one:** prompts. I predicted 1.5 to 2.0 for the second array and found 1.00. I had counted multiplications and LPDDR5X and left out the SRAM's ports, the very term that `docs/results/fixed_area.md` is about. The column "both" was added after seeing this.
- **Right for the wrong design:** the turn at 280 tokens of prompt. It is at about 295, for the array with its ports.

## Not covered

INT8 only, attention's products too. No other work on the memory, no heat, no voltage or frequency steps, no contention on wires. One more clock of SRAM access was not tried: with these tables it only lengthens a latency, since the wait for a partial sum is counted for our own designs and not for this machine.
