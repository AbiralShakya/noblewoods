# Light, copper and switches of a rack

Dec 22 2026. Predictions, written first: [docs/predictions/link_physics.md](../predictions/link_physics.md). Options of `accuracy:` in a chip file, or `vlsr rack --accuracy NAME=CHOICE`; all off by default, and every stored number is
unchanged without them (`tests/test_link_physics.py`). Everything here is modelled.

## 1. The laser (`optics: modulation_amplitude`)

The receiver's -8.2 dBm is an optical modulation amplitude (Patel et al., JSSC 2022, section VI). The budget compared it with the laser's steady power less insertion loss. A receiver sees the distance between the outer light levels.

| Modulator | Loss before | Loss to amplitude | Laser, pJ/bit at 112 Gb/s | Link from parts |
|---|---|---|---|---|
| Ring, assumed 2 dB (default) | 2.0 dB | | 0.17 | 2.97 |
| Ring, `measured_ring` | 6.9 dB | | 0.51 | 6.79 |
| Ring, `modulation_amplitude` | | 9.2 dB (8.0 to 9.4) | 0.86 | 7.14 |
| Mach-Zehnder, `modulation_amplitude` | 3.6 dB | 5.25 dB | 0.24 to 0.35 | 7.05 |

Check: the ring's two levels, computed from its dip, detuning and swing, are 3.56 dB apart. The paper measures 3.6 dB between the outer levels of the 200 Gb/s eye. The range is how its "-6 dB" operating point is read: the mean of the levels or the upper one.
The paper on the receiver does not write "outer"; it gives the outer extinction ratio of its modulator beside the figure.

In the rack, an optical link goes from 5.70 to 6.30 pJ/bit. Its engine is a measured one, so only the laser (0.12 to 0.63) and the heater (0.09 to 0.18) move. A rack with optics hardly notices:

| Qwen3-8B on `nw45_vlsr_realistic`, one model a chip | Default | `modulation_amplitude` |
|---|---|---|
| 576 chips, NVLink domains and a leaf and spine network | 1,344 mJ/token | 1,347 (+0.3%) |
| 64 chips, 4 x 4 x 4 torus, a quarter of the links through optical switches | 306.1 | 310.2 (+1.3%) |

## 2. Switches and copper (`switch_chips: published`, `copper_loss: by_length`)

**A chip file's network options were dropped.** `switch_chips`, `optics` and `nvlink5_latency` worked only as `vlsr rack --accuracy`: written in a chip file they were read while the chip was simulated and gone when its rack was priced.
Now `vlsr rack`, `vlsr roofline --chips`, the simulated splits and the Circuits tab read them (`accuracy.network`). The command line's choice wins. No shipped chip file states one, so no stored number moves.

`copper_loss: by_length` prices a cabled rack's lanes at the fit of the IEEE cable files, 0.80 m long with 4 + 4 dB hosts, at the switch's lane rate: 13.4 dB and 1.38 pJ/bit at 100 Gb/s, 21.4 dB and 1.82 at 200 Gb/s, in place of 15 dB and 1.47.
The mean run is 0.4 m (1.65 pJ/bit at 200 Gb/s). Boards keep 15 dB: no length was read for them.

| Qwen3-8B, 32 chips, tensor parallel, reduction in the switch | Switch chips | Switches | Copper lanes | Rack | mJ/token |
|---|---|---|---|---|---|
| Default | 18 | 6.72 kW | 339 W | 8.81 kW | 1,596 |
| `switch_chips` | 8 | 3.36 | 339 | 5.45 | 987 |
| `copper_loss` | 18 | 6.72 | 318 | 8.79 | 1,592 |
| Both | 8 | 3.36 | 419 | 5.53 | 1,002 |

Speed does not move. Against a torus of the same bandwidth (64 chips, 4 x 4 x 4, one model a chip) the options change the torus from 272 to 282 mJ/token: it has no switch chips, only lanes.

The power of the published switch chip is still our assumption, 420 W by lane count from a switch whose lanes run at half the rate. At twice that, both options together give 1,610 mJ/token, no better than the default.

The tables are on the chip file as it stands now, with overlapped key blocks and series stages (section 3). Predicted on the file before that: 1,772 to 1,120 mJ/token, found 1,124. Predicted 6.3 pJ/bit and under 2% for a rack with optics, found 6.30 and 0.3%.

## 3. The stored rank steps

`data/rack/arch_scale*.json` came from a chip file whose Qwen3-8B step is 22 ms. The same runs on `examples/chips/nw45_vlsr_realistic.yaml` are in `arch_scale_steps_realistic.json` and `arch_scale_realistic.json`, each with its date, command and engine commit.
The older files stay and reproduce byte for byte. Every table: [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md).

The chip file changed during the evening, so the runs were made twice. *Before*: single key blocks, a fused product's SRAM traffic after its arithmetic. *Now*: `attention_folds: overlapped` and `fused_stages: in_series`.

Decode, 16 sequences, 4,096 tokens, reduction in the switch, latency fitted on A100s:

| | One chip, now | Even split | Own share, before | Own share, now | Efficiency, before | Now | Older chip |
|---|---|---|---|---|---|---|---|
| Qwen3-8B, tensor, 8 chips | 60.84 ms | 7.60 | 10.93 | 9.49 | 73% | 73% | 57% |
| Qwen3-8B, tensor, 16 | | 3.80 | 8.21 | 8.21 | 47% | 41% | 37% |
| Qwen3-8B, tensor, 32 | | 1.90 | 6.74 | 6.27 | 28% | 26% | 22% |
| Qwen4-35B-A3B, tensor, 16 | 51.03 | 3.19 | 13.88 | 13.01 | 22% | 23% | 22% |
| Qwen4-35B-A3B, expert, 64 | | 51.03 | 40.08 | 38.27 | 77% | 77% | 57% |
| Mixtral-8x7B, expert, 8 | 103.21 | 103.21 | 110.78 | 103.21 | 97% | 97% | 155% |

**What does not split.** Qwen3-8B has 8 key-value heads. Up to 8 chips attention shrinks with the chips and gains from the overlap (4.92 to 3.47 ms on 8). Beyond that each chip still loads a whole head's keys and values and streams two query rows through them, so loading tiles sets the pace:
3.71 ms on 16 chips and 3.69 on 32, before and now. The overlap makes one chip faster and 16 chips no faster, so efficiency on 16 falls.
Expert parallelism does not help Mixtral on this chip: each chip reads one expert in place of eight, but the reads were already hidden behind the arrays' SRAM.

**First round, predicted and found.** Qwen3-8B on 16 chips above 55%: 47%, a miss; the network's share fell from 27% to 11%, but the chip's own share is 1.89 times an even split and the prediction had carried only its repeated part. Repeated share of Qwen3-8B between 5 and
10%: 6.0%. Qwen4's falls: it rose from 19.0% to 21.4%, a miss.

**Second round.** Repeated share of Qwen3-8B on 16 chips falls to 3 to 5%: it rose to 7.7%, a miss, and in the wrong direction. One chip's share on 16 chips about 7 ms: unchanged at 8.21, a miss. On 32 chips 5.5 to 6 ms: 6.27, a miss; the gain is in the feed-forward product and not in attention.
Efficiency on 16 chips up by 0 to 4 points: down by 6, a miss. Attention still stops shrinking past 8 chips: found. Qwen4 tensor on 16 within 2 points: found. Expert parallel up by 1 to 3 points: 0 to 1, a near miss.
The common error: the overlap was expected to save fill and drain on every chip. It saves time only where the plan waited for its next block; a chip that streams two rows through a tile of 64 waits for the tile itself.

## 4. Echoes later than 30 symbols on the measured backplanes

81 to 94% of the residual interference on the two measured 802.3ck boards arrives more than 30 symbols late. It is real. `python repro/late_echoes.py CHANNELS`, stored in `data/serdes/late_echoes.json`:

| Board, package | Residual | Filled as a line | As conductor loss | Finer grid | Later than 30 symbols | Of that, slower than 0.6 ns |
|---|---|---|---|---|---|---|
| Short, 12 mm | 3.314 mV | 3.315 | 3.315 | 3.314 | 91% | 0.4% |
| Short, 31 mm | 2.093 | 2.094 | 2.095 | 2.093 | 81% | 1.3% |
| Long, 12 mm | 2.143 | 2.144 | 2.145 | 2.142 | 94% | 2.5% |
| Long, 31 mm | 1.306 | 1.308 | 1.310 | 1.306 | 83% | 3.1% |

The files start at 10 MHz. How the gap to zero is filled moves the result by 0.3% at most, and an error there would be a slow offset, which is not what arrives. The late part is a set of sharp peaks at the same symbols on both boards: 49, 53, 54, 67, 74.
Those are 0.92 to 1.39 ns. The bare boards, without packages, reflect at 0.99, 1.27, 1.39 and 1.43 ns round trip from either end: a structure 0.5 to 0.7 ns inside each end, common to boards of different length, so most likely the daughter card's connector.
The signal bounces between it and the package. The receiver's feedback taps in the stored run reach 25 symbols and cannot remove it. A better match at the package or the connector would; more taps near the main one would not.

Predicted: mostly real, found so. Also predicted: over 70% of the late power in separate peaks. The eight largest samples hold 50 to 62%: each reflection is spread over several symbols and there are more than eight.

## 5. Other stored results of the older chip

The token mixers of `docs/results/arch_models` on the realistic chip (`docs/results/arch_models/nw45_vlsr_realistic.json`, with its command), tokens per second at 16 sequences. Before and now as in section 3:

| Every layer | 4,096 tokens, before | Now | 32,768, before | Now | Older chip, 4,096 | 32,768 |
|---|---|---|---|---|---|---|
| Grouped attention | 820 | 1,032 | 64 | 243 | 2,670 | 139 |
| Latent attention | 472 | 687 | 75 | 124 | 1,131 | 179 |
| Sparse attention | 509 | 615 | 415 | 483 | 1,314 | 946 |
| Gated DeltaNet | 1,223 | 1,223 | 1,223 | 1,223 | 3,312 | 3,312 |
| Kimi Delta Attention | 1,203 | 1,203 | 1,203 | 1,203 | 3,249 | 3,249 |
| Mamba-2 | 1,499 | 1,499 | 1,499 | 1,499 | 3,418 | 3,418 |

Predicted: grouped attention gains 10 to 25% at 4,096 tokens, found 26%, and more at 32,768, found 3.8 times. Latent and sparse 5 to 20%: 45 and 21%, both above. The recurrent mixers 2 to 10%: nothing, a miss; their feed-forward gate waits on the SRAM's port either way. The order stays at 4,096 tokens; at 32,768 grouped attention passes
latent attention. At 32,768 tokens grouped attention is faster here than on the older chip file, which had single key blocks.

## 6. Array designs on the realistic chip

42 points: Qwen4-35B-A3B and Qwen3.5-2B, decoding, 16 sequences, 4,096 tokens of context, die at 25 C. Every design has 32,768 int8 multipliers and, unless the row says otherwise, a loader that writes 8 rows a clock. `compute.arrays.in_use: best` on every point. A last pair of designs, added after the first shapes were known,
has 128 rows and a loader of 16. Tokens per second, mJ per token in brackets:

| Array, INT8 rows x columns | Arrays | Qwen4-35B-A3B | Qwen3.5-2B | Qwen4 waits longest on |
|---|---:|---:|---:|---|
| 16 x 16 | 128 | refused, 865.5 mm² | refused | |
| 32 x 32 | 32 | 255.5 (196), 22 in use | 754.8 (64), 16 in use | SRAM at the arrays |
| 32 x 64 | 16 | refused, 842.3 mm² | refused | |
| 32 x 128 | 8 | refused, 867.5 mm² | refused | |
| 64 x 32 | 16 | 313.5 (178) | 1,221.5 (46) | arrays |
| **64 x 64, the chip file** | 8 | 313.5 (180) | 1,271.9 (45) | arrays |
| 64 x 128 | 4 | 312.7 (185) | 1,304.1 (46) | arrays |
| 128 x 32 | 8 | 251.6 (223) | 1,272.0 (47) | arrays |
| 128 x 64 | 4 | 252.4 (225) | 1,232.2 (48) | arrays |
| 128 x 128 | 2 | 251.1 (230) | 1,183.3 (51) | arrays |
| 128 x 256 | 1 | 246.5 (241) | 1,061.1 (57) | arrays |
| 256 x 32 | 4 | 111.6 (442), 3 in use | 662.0 (82) | arrays |
| 256 x 128 | 1 | 141.9 (379) | 603.8 (90) | arrays |
| 64 x 64, 16 rows a clock | 8 | refused, 847.6 mm² | refused | |
| 64 x 64, 4 rows a clock | 8 | 227.9 (239) | 1,156.9 (49) | arrays |
| 64 x 64, 1 row a clock, shifted in | 8 | 76.7 (679) | 438.1 (121) | arrays |
| 64 x 64, second weight buffer | 8 | refused, 932.3 mm² | refused | |
| 64 x 64, one weight buffer, 32 rows a clock | 8 | refused, 927.5 mm² | refused | |
| 64 x 64, output stationary | 8 | 125.7 (417) | 640.2 (85) | arrays |
| 128 x 64, 16 rows a clock | 4 | 361.0 (167) | 1,387.7 (44) | arrays |
| 128 x 128, 16 rows a clock | 2 | 358.3 (172) | 1,314.5 (47) | arrays |

The die limit is 840 mm². The chip's own 8 rows a clock is the base point and the "8 rows" point of the sweep, and all three agree to the last digit. Rows, times and energies: `docs/results/arch_arrays_realistic.json`, from `python tools/array_sweep.py base shape buffer dataflow tall --chip realistic --batches 16`.

**The loader and the height have to be chosen together.** A tile holds its array for max(M, R / rows a clock) clocks, with M input rows and R array rows. An expert of Qwen4 sees one or two of the 16 rows, so at 8 rows a clock its time is the load: 8 clocks at 64 rows, 16 at 128. Four arrays of
128 x 64 hold as many tiles each as eight of 64 x 64, so the time doubles: the experts' gate products take 9.4 ms of the step on 64 x 64 and 18.8 on 128 x 64, and output drops 19.5%. At 16 rows a clock the load is 8 clocks again, each sum visits the SRAM half as often, and 128 x 64 passes 64 x 64 by 15%. On 64 x 64 the same loader does not fit
the die: its delay registers bring the logic to 847.6 mm².

These runs assume that a partial sum can be read back at once. With the wait counted, and four sums for each output block, `docs/results/sum_readback.md` gives 309 tok/s for 64 x 64 and 351 for 128 x 64 at 16 rows a clock on Qwen4, so the order holds.

Predicted, and found:

- 64 x 64 is the best design or within 5% of it: yes at 8 rows a clock. 64 x 128 is 2.5% faster on Qwen3.5-2B, and 64 x 32 ties on Qwen4 with 1% less energy. It is not true of the faster loader, with which 128 x 64 is 15% and 9% faster.
- Taller arrays lose more than on the older chip: on Qwen4 yes, 128 x 64 loses 19.5% where it lost 4%. On Qwen3.5-2B no, 3% where it lost 5%: it has no experts, and its weight tiles see 16 rows.
- `in_use: best` changes nothing for these counts: wrong for three points. 32 x 32 runs with 22 or 16 of its 32 arrays, for less than 0.2% of speed and 2 to 3% more energy. 256 x 32 runs Qwen4 only with 3 of its 4 arrays; with 4 its staging and scratch data do not fit in the local SRAM.
- 128 x 64 at 16 rows passes 64 x 64 by 5 to 20% on Qwen4, found 15%, and by 10 to 25% on Qwen3.5-2B, found 9%, a miss. 128 x 128 is within 5% of 128 x 64: 0.7% behind on Qwen4, 5.3% on Qwen3.5-2B, a miss.
