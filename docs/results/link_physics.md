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
| 576 chips, NVLink domains and a leaf and spine network | 1,554.0 mJ/token | 1,558.2 (+0.3%) |
| 64 chips, 4 x 4 x 4 torus, a quarter of the links through optical switches | 371.6 | 376.2 (+1.2%) |

## 2. Switches and copper (`switch_chips: published`, `copper_loss: by_length`)

**A chip file's network options were dropped.** `switch_chips`, `optics` and `nvlink5_latency` worked only as `vlsr rack --accuracy`: written in a chip file they were read while the chip was simulated and gone when its rack was priced.
Now `vlsr rack`, `vlsr roofline --chips`, the simulated splits and Circuit to token read them (`accuracy.network`). The command line's choice wins. No shipped chip file states one, so no stored number moves.

`copper_loss: by_length` prices a cabled rack's lanes at the fit of the IEEE cable files, 0.80 m long with 4 + 4 dB hosts, at the switch's lane rate: 13.4 dB and 1.38 pJ/bit at 100 Gb/s, 21.4 dB and 1.82 at 200 Gb/s, in place of 15 dB and 1.47.
The mean run is 0.4 m (1.65 pJ/bit at 200 Gb/s). Boards keep 15 dB: no length was read for them.

| Qwen3-8B, 32 chips, tensor parallel, reduction in the switch | Switch chips | Switches | Copper lanes | Rack | mJ/token |
|---|---|---|---|---|---|
| Default | 18 | 6.72 kW | 338 W | 8.97 kW | 1,772 |
| `switch_chips` | 8 | 3.36 | 338 | 5.61 | 1,108 |
| `copper_loss` | 18 | 6.72 | 318 | 8.95 | 1,768 |
| Both | 8 | 3.36 | 419 | 5.69 | 1,124 |

Speed does not move. Against a torus of the same bandwidth (64 chips, 4 x 4 x 4, one model a chip) the options change the torus from 333 to 344 mJ/token: it has no switch chips, only lanes.

The power of the published switch chip is still our assumption, 420 W by lane count from a switch whose lanes run at half the rate. At twice that, both options together give 1,788 mJ/token, no better than the default.

Predicted: 1,120 mJ/token, found 1,124. Predicted 6.3 pJ/bit and under 2% for a rack with optics, found 6.30 and 0.3%.

## 3. The stored rank steps

`data/rack/arch_scale*.json` came from a chip file whose Qwen3-8B step is 22 ms. The same runs on `examples/chips/nw45_vlsr_realistic.yaml`, 69 ms, are in `arch_scale_steps_realistic.json` and `arch_scale_realistic.json`, each with its date, command and engine commit.
The older files stay and reproduce byte for byte. Every table: [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md).

Decode, 16 sequences, 4,096 tokens, reduction in the switch, latency fitted on A100s:

| | One chip | Even split | Own share, simulated | Efficiency | Older chip |
|---|---|---|---|---|---|
| Qwen3-8B, tensor, 8 chips | 69.34 ms | 8.67 | 10.93 | 73% | 57% |
| Qwen3-8B, tensor, 16 | | 4.33 | 8.21 | 47% | 37% |
| Qwen3-8B, tensor, 32 | | 2.17 | 6.74 | 28% | 22% |
| Qwen4-35B-A3B, tensor, 16 | 52.84 | 3.30 | 13.88 | 22% | 22% |
| Qwen4-35B-A3B, expert, 64 | | 52.84 | 40.08 | 77% | 57% |
| Mixtral-8x7B, expert, 8 | 110.78 | 110.78 | 110.78 | 97% | 155% |

Past 8 chips attention stops shrinking, 3.71 ms on 16 chips and 3.69 on 32: Qwen3-8B has 8 key-value heads, and beyond that chips hold copies. Expert parallelism no longer helps Mixtral on this chip: each chip reads one expert in place of eight, but
the reads were hidden behind the arrays' SRAM already.

Predicted for Qwen3-8B on 16 chips: above 55%. Found 47%, a miss: the network's share did fall, 27% to 11%, but the chip's own share is 1.89 times an even split and the prediction had carried only its repeated part. Predicted the repeated share of Qwen3-8B between 5 and
10%: found 6.0%. Predicted that Qwen4's falls: it rose, 19.0% to 21.4%, a miss. The residual streams slowed with the corner as much as the products did.

Other stored results of the older chip that Circuit to token reads: the token mixers' speeds (`vlsr/stack/steps/model.py`) and the array designs (`docs/results/arch_arrays.json`), see section 5.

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

The token mixers of `docs/results/arch_models` on the realistic chip (`docs/results/arch_models/nw45_vlsr_realistic.json`, with its command), tokens per second, 16 sequences, against the older chip file:

| Every layer | 4,096 tokens | 32,768 | Older, 4,096 | Older, 32,768 |
|---|---|---|---|---|
| Grouped attention | 820 | 64 | 2,670 | 139 |
| Latent attention | 472 | 75 | 1,131 | 179 |
| Sparse attention | 509 | 415 | 1,314 | 946 |
| Gated DeltaNet | 1,223 | 1,223 | 3,312 | 3,312 |
| Kimi Delta Attention | 1,203 | 1,203 | 3,249 | 3,249 |
| Mamba-2 | 1,499 | 1,499 | 3,418 | 3,418 |

The order of the mixers is unchanged. All are 2.2 to 3.3 times slower.
