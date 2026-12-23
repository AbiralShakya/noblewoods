Scripts behind the GPU attention schedule, the token mixers and the arrays-for-lanes trade. Run from the repository root with `HF_HUB_OFFLINE=1`; none edits the engine. Stored results are in `runs/`.

| Script | What it prints | Time |
|---|---|---|
| `attention_limits.py` | 71 published FlashAttention speeds beside three hand limits and VLSR | seconds |
| `intensity.py` | FLOP, bytes and element operations per mixer as formulas, checked; `--figure` draws the plot | seconds |
| `try_architectures.py` | VLSR's answer to each architecture it lacks | seconds |
| `new_mixers.py` | counts of the prototype mixers (interface in `open_mixer.py`) | seconds |
| `gpu_points.py OUT GROUP` | VLSR on the H100, B200 and A100 (`attn_h100` takes minutes) | 1 to 5 min |
| `attention_overlap.py`, `recurrent_prefill.py`, `muon_h100.py` | Q1, Q5 and Muon | about 1 min a point |
| `chip_levers.py`, `mixer_points.py` | the three decisions on nw45_vlsr | 1 to 2 min |

`PREDICTIONS.md` was written before each run and keeps the misses.
