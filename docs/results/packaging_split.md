# Packaging: when a split, a stack or a bonded memory pays

Dec 22 2026. Qwen4-35B-A3B decode, 4,096 context, AccelForge mapper, on `additions` (Aka's main with ours on top). Results are
modelled; no chip here has been built, and 7 nm is predictive. Predictions: [packaging_split.md](../predictions/packaging_split.md).
Runs: `packaging_split_runs/`, one file each; every row in `packaging_split.json`.

```bash
python -m vlsr.chiplets examples/chips/nw45_vlsr.yaml --dies 1,2,4 --batch 16      # about 3 minutes
```

## The answer

Rate and energy against the same chip as one die on a 2.5D interposer, all dies at 25 C. Batch 1 / batch 16.

| package, same arrays and SRAM | nw45_vlsr tok/s | J/token | nw7_vlsr tok/s | J/token | with heat solved |
|---|---:|---:|---:|---:|---|
| **one die, two HBM4 stacks beside it** | **331.5 / 624.0** | **0.260 / 0.123** | **363.3 / 655.8** | **0.167 / 0.074** | passes, 59 / 55 C at the HBM base |
| 2 chiplets | -4 % / -8 % | +5 % / +6 % | -4 % / -8 % | +7 % / +6 % | not run |
| 4 chiplets | -17 % / -25 % | +23 % / +22 % | -17 % / -24 % | +26 % / +23 % | 45 nm passes, 59 / 54 C |
| 8 chiplets | -36 % / -46 % | +59 % / +58 % | -35 % / -45 % | +66 % / +58 % | not run |
| 64 MiB of bonded SRAM for the recurrent state | +3 % / refused | +8 % / refused | 0 to +2 % / refused | -1 to -2 % / refused | passes, 59 / 60 C |
| HBM on the logic die, 50 um microbumps | -1 % / 0 | 0 / 0 | refused | refused | open: 78 C at batch 16 |
| the same, 9 um hybrid bonds (hypothetical) | -1 % / 0 | 0 / 0 | refused | refused | batch 16 left open, as above |
| HBM on logic, 2.3 times the pins | +13 % / +22 % | +9 % / +7 % | refused | refused | batch 1 refused, 90 C |
| four HBM stacks beside the die | +13 % / +20 % | +23 % / +22 % | +14 % / +22 % | +27 % / +30 % | not run |

Refused: the batch-16 recurrent state is 1 GiB and does not fit the SRAM die; at 7 nm the logic die has 63 mm2 of usable face and one HBM
stack covers 156.

## What would surprise an ML systems researcher

1. **The links between chiplets do not matter; the work the model repeats does.** At four chiplets the 92 all-reduces of a
   batch-16 step take 0.09 of 34 ms and 13 uJ of 150 mJ a token. A quarter of the lanes costs 0.1 %; on-wafer wires change
   nothing. Of the 8.4 ms four chiplets add,
   hyper-connections are about 5.2 ms, because tensor parallelism runs their mixes and norms whole on every chiplet, and attention is 1.8 ms, because the model has two
   key-value heads to share among four chiplets. A layer that cannot be split by head or expert is a packaging decision.
2. **Batch 1 survives a split better than batch 16.** Many repeated kernels at batch 1 are too small to fill the one die, so losing half
   of it costs them little. Two chiplets lose 4 %, not the 23 % predicted.
3. **Heat, not bandwidth or bond pitch, stops memory on logic.** More pins buy 13 to 22 % for 7 to 9 % more energy, the best trade in the table, and no stacked
   package here got a clean heat pass with a 35 C inlet.

## When a chiplet split pays

$/Mtok for 840 mm2 of logic at each node's wafer price, with the slowdown and power of our runs (nw45_vlsr at 45 nm, nw7_vlsr below).
Central inputs of the [dollar model](../DOLLAR_MODEL.md): 0.1 defects/cm2 (0.09 at 7 nm), $8.33 a GB of HBM, two stacks.

| node | batch | one die | 2 chiplets | 4 chiplets | 2 pay above this defect density | 4 pay above |
|---|---:|---:|---:|---:|---:|---:|
| 45 nm | 1 | 0.0525 | 0.0553 | 0.0653 | 0.32 /cm2 | 0.64 |
| 45 nm | 16 | 0.0274 | 0.0297 | 0.0369 | 0.41 | 0.78 |
| 7 nm | 1 | 0.0526 | **0.0523** | 0.0607 | 0.08 | 0.23 |
| 7 nm | 16 | 0.0285 | 0.0291 | 0.0355 | 0.12 | 0.30 |
| 5 nm | 1 | 0.0612 | **0.0580** | 0.0658 | 0.04 | 0.15 |
| 5 nm | 16 | 0.0332 | **0.0324** | 0.0386 | 0.07 | 0.20 |
| 3 nm | 1 | 0.0643 | **0.0601** | 0.0678 | 0.04 | 0.13 |
| 3 nm | 16 | 0.0349 | **0.0336** | 0.0398 | 0.06 | 0.18 |

- Two chiplets of a full-size die pay at 5 and 3 nm, by 2 to 7 %; four do not at mature yield. At 45 nm neither does: the good die is $79 of
  a $1,354 package, and HBM is $859.
- **The two-chiplet win leans on the HBM price.** At the dollar model's HBM4 estimate, $15.28 a GB, it is 2.5 to 3.5 % at batch 1 and within 1 % of
  zero at batch 16 for 5 and 3 nm, and gone at 7 nm: dearer memory makes every lost token per second cost more.
- The 7, 5 and 3 nm rows are a price exercise. They put a full 840 mm2 at that wafer price beside the rate of a 7 nm chip whose logic is far
  smaller, so a filled die could lose more or less to a split. No 3 nm defect density is published; the 5 nm figure is used.
- nw7_vlsr itself should not be split. HBM's edge keeps each half at 201.6 mm2, so two halves are twice the silicon.
- Above one exposure field (858 mm2) a split is forced. That case, more total silicon, is not studied here.

## Does any 3D memory win?

- **Bonded SRAM is decided by leakage.** The state traffic it takes off HBM is worth about 0.5 W at batch 1 (1.5 mJ a token at 340 to 370
  tok/s), so 64 MiB must leak under about 8 mW/MiB. At 45 nm it leaks 5.9 W, about ten times too much. At 7 nm the engine gives it 0.04 W and it
  wins, but that figure is bit-cell hold leakage at 25 C with no periphery; the win is as good as that number. At 7 nm and batch 8, 512 MiB
  loses: 4 to 8 % slower, J/token +0 to +2 %. The bus on the SRAM die becomes a limit, and everything else's standby runs for the longer step. (Ranges: the two outlines of the SRAM
  die, item 3 below.)
- **Stacking the same HBM saves nothing.** Microbumps cut the attachment from 6.3 to 0.6 mJ a token. The bus from under the stacks to the
  far arrays gives it back (+5.9 mJ), because both stacks sit on one side of the die and that route is longer than the 7.25 mm the
  2.5D chip states. Placement matters more than the bond.
- **More pins do win on speed.** At 45 nm, 2.3 times the pins give +13 % and +22 % for +9 % and +7 % energy, because added pins cost 13 W of standby whatever they carry.
  Heat decides whether that is usable:

| nw45_vlsr, HotSpot | inlet | hottest die | verdict |
|---|---:|---:|---|
| 2.5D, batch 1 / 16 | 35 C | 59 / 55 C (HBM base) | passes |
| same HBM on logic, batch 16 | 35 C | 78 C (logic) | open: within 85 C, but not for every split of DRAM power between base and core dies |
| same HBM on logic, batch 1 | 35 C | none | open: the solver ran out of its time budget |
| 2.3 times the pins, batch 1 | 35 C | 90 C (logic) | refused, limit 85 C |
| 2.3 times the pins, batch 16 | 25 C | 77 C (logic) | open, as above |

  Not finished after 40 minutes or more each and stopped: 2.3 times the pins at batch 16 with a 35 C inlet and at batch 1 with a 25 C inlet, and the same HBM at batch 1
  with a 25 C inlet. The same HBM at batch 16 and 25 C was stopped after about 5 minutes. **So the speed gain is real in the model, and nothing here shows it can be cooled.**
- **SRAM-only wafer: refused by capacity.** The library's wafer holds 3 GiB; about 70 GB of bf16 weights needs 22, more than the model's 16
  heads.

## What bond pitch or bandwidth would change the answer

- **Pitch: none.** Going from 50 um bumps to 9 um bonds moves J/token by 0.1 %. SRAM's bond is already 0.01 mJ of 280.
- **Die-to-die bandwidth: none above 64 lanes at 8 Gb/s a port.**
- **HBM bandwidth: yes.** The 45 nm die has room for 2.3 times the pins (4,800 a stack); the limit is controller area, 103 mm2, not pitch. That alone removes HBM from the list of limits at batch 16.

## Two different dies

**Can be described today:** one compute die and one I/O or SRAM die, hybrid-bonded, both 45 nm. The new `compute_on_io` design moves the shared SRAM,
HBM controllers and PHYs under the compute die.

| nw45_vlsr | tok/s, batch 1 / 16 | J/token | peak C |
|---|---:|---:|---:|
| one die | 331.5 / 624.0 | 0.260 / 0.123 | 59 / 55 |
| compute on I/O | 327.9 / 621.4 | 0.276 / 0.128 (+6 % / +4 %) | 59 / 55 |

Every weight now crosses two dies' buses. The bond itself is 0.23 mJ of the 16 mJ added at batch 1.

**Cannot be described, and what is missing:**

1. **A 7 nm compute die on a 45 nm I/O die,** the case people build. `fabric._check_processes` refuses a bond between two processes, because no
   transmitter-to-receiver pair across two supplies has been simulated. Needed: that lane in ngspice, with a level shifter, at both corners.
2. **A process per die.** `node_scaling.use(node)` scales the whole design. Arrays, SRAM, controllers and wires need to read their own die's node.
3. **The second die's outline and wires at 7 nm.** Only the compute die shrinks (`fabric._node_die_area`). We state the other outline by hand, and its
   bus is still planned on 45 nm tracks: compute-on-I/O then loses 34 % at batch 1, an artifact of that, so it is not a result.
4. **Two dies side by side.** `carrier_link` takes a hybrid bond only. A lateral compute-to-I/O link needs an edge attachment there, with shoreline on both dies.
5. **More than one compute or I/O die, or unequal chiplets.** `_validate_dies` accepts one of each, and the package network assumes identical ranks.
6. **Pipelines inside a package.** Splitting by layers would repeat nothing, and is the split worth having next. The engine refuses it: "explicit
   schedules require routed stage ports".

By hand, for the first case: keeping controllers and the I/O bus at 45 nm adds about 27 mJ to nw7_vlsr's 167 at batch 1 and 14 to its 74 at
batch 16 (this study's 45 nm rows), 16 to 19 %. It would save almost no money on a chip whose 7 nm die is $38.

## Against the prediction

| | predicted | found |
|---|---|---|
| 2 / 4 / 8 chiplets, 45 nm, batch 1 step | 1.30 / 1.91 / 3.13 times | 1.04 / 1.20 / 1.55: **miss**. Repeated kernels were assumed to fill the die |
| the same, batch 16 | 1.13 / 1.38 / 1.89 | 1.08 / 1.33 / 1.84: inside the range |
| links | under 0.01 % of energy, under 1.5 % of time | 0.01 %, 0.3 % |
| bonded SRAM, 45 nm batch 1 | J +3 to +8 % | +8 % |
| 512 MiB of SRAM, 7 nm batch 8 | J -1 to -2.5 %, tok/s +1 to +4 % | 0 to +2 %, -4 to -8 %: **miss**, wrong sign. The SRAM die's bus became a limit |
| stacked HBM | J -2 % | +0.3 %: **miss**, the longer bus |
| wide I/O, 45 nm | tok/s +5..20 / +15..40 %, J +25..50 / +5..25 % | +13 / +22 %, +9 / +7 %. Energy at batch 1 **better** than predicted |
| compute on I/O, 45 nm | J +8..14 / +4..8 % | +6 / +4 %: just under at batch 1 |
| heat, 2.5D | peak 45 to 55 C, J +0 to +2 % | 55 to 60 C, J within 0.2 % |
| stacked HBM | 10 to 20 C hotter | +23 C at batch 16 (78 C): **miss** |
| 2.3 times the pins, 25 C inlet | batch 1: 79 to 80 C | not answered: the batch-1 solve did not finish. Batch 16 gave 77 C and stays open |

## Limits

- Beyond two chiplets a stack is shared: each chiplet owns half or a quarter of its channels, wired at the one-die length. Nobody has shown that route.
- The reduction adder in the die-to-die ring is the existing trial budget (10 pJ, 16 lanes), not a circuit. Links are bare lanes; the published interposer
  figure is 0.29 pJ/bit against our 0.13, and ten times ours would still be 0.1 % of the energy.
- Stacked packages are priced without a stacking-yield term for the HBM-on-logic step, and with no interposer.
- TSVs through the logic die for its own power and I/O are not modelled, which flatters every HBM-on-logic row.
- One model and one context. A model without hyper-connections repeats less and would split better.
