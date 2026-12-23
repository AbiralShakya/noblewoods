# Prediction: the package ladder and the chiplet split on nw45_vlsr and nw7_vlsr

Written Dec 22 2026, before any package run on these two chips. Qwen4-35B-A3B decode, 4,096 context, batch 1 and 16.
Only the four reference points were run first (331.93, 624.04, 363.75, 655.80 tok/s, all reproduced) because their
per-operation times are the input to the hand model below.

## A. Splitting one 840 mm2 die into 2, 4 or 8 chiplets, same total resources

Each chiplet gets 1/N of the arrays, vector banks, SRAM, die area, power budget and HBM channels (two stacks in all;
beyond two chiplets a chiplet owns a share of a stack's independent channels). Tensor parallel N.

Hand model: an operation that tensor parallelism splits does 1/N of the work on 1/N of the hardware, so its time is
unchanged. An operation it repeats does all the work on 1/N of the hardware, so its time is N times longer.
step(N) = sum over operations of t(1 die) x N x (work per chiplet / work on one die), work counted from the model's own
operation table at each N. Repeated: hyper-connection mixes and norms, router, shared-expert gate, index scoring.

| chip, batch | one die ms | N = 2 | N = 4 | N = 8 |
|---|---:|---:|---:|---:|
| nw45_vlsr, 1 | 3.01 | 3.92 (1.30x) | 5.76 (1.91x) | 9.43 (3.13x) |
| nw45_vlsr, 16 | 25.64 | 28.9 (1.13x) | 35.4 (1.38x) | 48.5 (1.89x) |
| nw7_vlsr, 1 | 2.75 | 3.55 (1.29x) | 5.16 (1.88x) | 8.38 (3.05x) |
| nw7_vlsr, 16 | 24.40 | 27.3 (1.12x) | 33.2 (1.36x) | 44.9 (1.84x) |

Ranges: -10 % to +15 % on each step (fixed latencies on fewer arrays push it up).

Links: 93 collectives and 0.35 MB per step at batch 1, 5.58 MB at batch 16. At about 0.25 pJ/bit that is about 1 uJ per
step per chiplet at batch 1: under 0.01 % of the energy. Time under 1.5 % of the step at 256 lanes x 8 Gb/s per port.
**So die-to-die bandwidth and energy do not decide this; repeated work does.** Quartering the lanes should cost < 3 %.

Energy per token follows the longer step (static power is about a third of the total): N = 4 at batch 1 +35 to +60 %, at
batch 16 +15 to +35 %.

Cost (dollar_model.py, central): 840 mm2 at 45 nm is about 58 gross dies, 50 % yield, $79 a good die, beside about $860
of HBM. A split saves at most about $40 of roughly $1,400: it cannot pay for a 13 % slower step. At 3 nm wafer prices the
same die is about $694 and two halves about $415, a saving near 14 % of the package: close to break-even with N = 2 at
batch 16 and a loss at batch 1.

A split by layers (pipeline) repeats nothing. If the engine accepts it, N stages should keep the one-die throughput
within 5 % but need N times the requests in flight, and each token takes N times as long.

## B. Package ladder, relative to the 2.5D interposer of the same chip

| rung | nw45_vlsr b1 / b16 | nw7_vlsr b1 / b16 |
|---|---|---|
| 64 MiB hybrid-bonded SRAM, recurrent state there | tok/s 0 to +3 %, J +5 % (+3..+8) / refused, 1 GiB of state | tok/s 0 to +5 %, J +1 % (-2..+4) / refused |
| HBM on logic, 50 um microbumps | tok/s +-1 %, J -2 % (+-2) | tok/s +-1 %, J -3 % (+-2) |
| HBM on logic, 9 um hybrid bonds (hypothetical) | within 0.5 % of microbumps | same |
| wide I/O at the largest interface that fits | tok/s +5..+20 % / +15..+40 %; J +25..+50 % / +5..+25 % | tok/s +20..+50 % / +15..+45 %; J +5..+30 % / 0..+25 % |

Heat solved, against 25 C: +0 to +2 % J/token for 2.5D (peak 45-55 C); stacked HBM 10-20 C hotter and +1 to +4 % J.
nw7's 201.6 mm2 die cannot carry two 14.2 x 11 mm stacks side by side on top (28.9 mm needed, 14.2 mm side): one above
the other needs 22.5 mm, so **I predict the stacked rungs are refused at 7 nm** unless the die grows to hold them.

SRAM break-even by hand: the recurrent state is read and written once per step, so each MiB saves 2 x 8.4 Mbit x about
4 pJ = 67 uJ per step and leaks 5.9 W / 64 x 3.0 ms = 277 uJ. **Leakage per bit has to fall about 4 times before
bonded SRAM saves energy at 45 nm; no bond pitch does it**, because the bond is already about 0.003 pJ/bit.

Wafer: 3 GiB of SRAM per 45 nm wafer against about 70 GB of bf16 weights is at least 22 wafers, more than the model's 16
heads: refused. What can be compared is the same chiplets joined by on-wafer wires (Si-IF): the same step within 1 %.

## Addendum, written after the first fixed 25 C runs and before these ones

- The first nw7 run with bonded SRAM kept the SRAM die at its 45 nm outline, 840 mm2, because the engine shrinks only the
  compute die. Rerun with 201.6 mm2, the compute die's outline. Prediction: J/token falls by another 0.1 to 0.3 mJ
  (shorter wires on the SRAM die); tok/s within 0.1 %.
- 512 MiB of bonded SRAM on nw7_vlsr at batch 8 (state 503 MiB). The state traffic saved per token is the same as at batch
  1, about 1.7 mJ net; the SRAM leaks 8 x 0.04 W. Prediction: J/token -1 to -2.5 %, tok/s +1 to +4 %.
- The first compute-on-I/O runs left the I/O die's bus at the core clock (nw45_vlsr runs it at twice that), which made it the
  limit: 217 tok/s at batch 1. Rerun with the chip's own bus clock and 7.25 mm route on the I/O die. Data then crosses two
  dies' buses and one bond. Prediction: nw45 tok/s within -3 % of one die at both batches, J/token +8 to +14 % at batch 1
  (a second bus crossing, about 14 mJ, and 0.2 mJ of bond) and +4 to +8 % at batch 16.

## Change of base, before the runs reported in docs/results/packaging_split.md

The study moved from our own line to `additions` (Aka's main with ours on top). References there at a fixed 25 C: nw45_vlsr
331.55 and 624.04 tok/s, nw7_vlsr 363.34 and 655.80. The predictions above are ratios to one die and stand as written. The
fixed 25 C points of the old base had been seen by then (one die against 2: 1.045x and 1.084x, not the 1.30x and 1.13x
predicted), so only the solved-heat points, the compute-on-I/O rerun and the 512 MiB point below are blind on this base.

## Addendum after the first solved points, before these ones

With the reference air sink, wide I/O at batch 1 was refused (logic die 90 C against 85) and stacked HBM at batch 16 left open
(78 C, but the engine cannot rule out 85 C for every split of DRAM power between base and core dies). Rerun the stacked
rungs with the library's sourced liquid cold plate, 0.011 K/W against the air sink's 0.1. About 100 W crosses the sink, so its base falls
by about 9 C. Prediction: wide I/O at batch 1 peaks at 78 to 84 C and passes nominally; stacked HBM passes at 66 to 72 C. The
rest of the rise is inside the stack, which no cooler removes.

Bonded SRAM at 7 nm: the second die's outline and wiring are not scaled by the engine. Both ends are run, 201.6 mm2 (short
wires, few tracks) and the unshrunk 840 mm2 (`sramw`, long wires, more tracks), and quoted as a range.

## Addendum after the cold-plate points, before these ones

The cold-plate points cannot be used, and their files are removed. The library entry fixes a 30 mm lid and a 45 C inlet; the engine's own heat budget
sizes the lid to the package and takes 35 C. The one-die package was refused on geometry and the stacked ones came out hotter (wide I/O 110 C),
so the prediction above was not tested. Instead: the engine's own budget with a 25 C inlet. Every die falls by 10 C or a little
more (less leakage). Prediction: wide I/O at batch 1 peaks at 79 to 80 C, stacked HBM at batch 16 at 67 to 68 C; both under 85, though the engine may
still leave wide I/O open for some split of DRAM power.
