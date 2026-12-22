# Reproduce the headline numbers

    bash repro/run_all.sh [VENV_DIR]

The script builds a clean virtualenv from this checkout (`pip install ".[mapping]"`, with AccelForge from GitHub) and runs
outside the checkout, so the installed package is the one imported. It then reproduces:
* the final design's tok/s and J/token at batch 1 and 16 (`final_design.py`);
* the B300 prediction and its score against 34 graph-timed kernels (`b300.py`);
* the circuit-library numbers (`circuits.py`).

`summary.py` compares each against `expected.json` and writes `out/SUMMARY.md`. It takes about 1 h on a laptop.

`final_design.py` ports the study runners' redesign die edits (logic-generator overrides and design mutations). It
reads them from `inputs/`: the hand-derived accumulator and broadcast numbers, the exp unit, the routed circuits, and
the model config.

Run on Dec 18, 2026 from a fresh virtualenv: every number matched to the printed precision (`out/SUMMARY.md`).

## Rack sweeps

The files under `data/rack` that hold results of the engine, not constants or measurements, come from three scripts:

    python repro/rack_sweep.py examples/chips/nw45_final_fast.yaml decode
    python repro/rack_sweep.py examples/chips/nw45_final_fast.yaml prefill --batch 1
    python repro/rack_sweep.py examples/chips/nw45_final.yaml decode
    python repro/rack_sweep.py examples/chips/nw45_final.yaml prefill --batch 1
    python repro/rack_a100_tp2.py
    python repro/rack_port_sizing.py

They need AccelForge, and `nw45_final` and the port sizing (`nw45_vlsr`) need HotSpot. The one-chip steps they split are
kept in `data/rack/one_chip.json`; delete an entry to simulate it again. `tests/test_rack.py` recomputes every published
row from those steps, so a change of the rack model that is not regenerated fails there.
