# Chips for sale on one footing (Dec 26, 2026)

**Qwen4-35B-A3B at 64 users used to come out slower on an H100 than on an A100, 1,103 tokens a second against 1,419. One input was the cause, a floor set beside a measurement. On one footing the H100 gives 2,290.** Everything here is a simulation by this repository's engine; no H100 or B200 was measured for it.

Predictions, written first: [for_sale.md](../predictions/for_sale.md).

## What was wrong

This model's sparse attention reads short rows scattered over the memory. The A100's record had a measurement for such reads, 0.687 of the peak. The H100's and the B200's had 0.034 and 0.028: one burst for each opened row, in one bank. No chip reads that way; it was a floor. The A100 also ran the recurrent state in one kernel, as vLLM does, and the other two in five passes.

## What replaces it

- **Reads.** Ramulator's HBM3 with all banks, whole rows at random addresses, times the stream rate of each record: 0.802 for the H100 (rows of 2,048 bytes) and 0.728 for the B200 (1,024).
- **The recurrent state** in one kernel on all three. vLLM's kernel is the same source on every NVIDIA GPU; its reading comes from the A100 and is assumed for the others.

**How far to trust the reads.** On HBM2E the same method is within 1% of measured reads on an A100 for rows of 1 to 64 KiB. **For rows of 256 bytes it fails:** 0.49 where 0.69 was measured. So the two numbers are for long rows, and for shorter ones an assumption.

| Qwen4-35B-A3B, tokens a second | 1 user | 4 | 16 | 64 |
|---|---:|---:|---:|---:|
| A100 80 GB | 46 | 185 | 746 | 1,419 |
| H100 SXM | 330 | 735 | 1,212 | 2,290 |
| B200 | 843 | 1,581 | 2,264 | 4,396 |

Qwen3-8B, which has neither kind of work, did not move: 1,114, 1,699 and 4,290 at 16 users.

## Against the predictions

| | Predicted | Found |
|---|---|---|
| H100, 64 users | 1,900 to 2,100 | **2,290, miss** |
| The method at 256 bytes, against the A100 | 0.55 to 0.82 of the peak | **0.49, miss:** so it is used for long rows only |
| B200, this model | 5 to 15% | **25%, miss** |
| Models without such reads | do not move | true for Qwen3-8B |

## Still uneven

The start of each kernel is charged on the A100 and not on the H100 or the B200. That is why the A100 falls so far behind at one user, and it makes the gap there too wide.
