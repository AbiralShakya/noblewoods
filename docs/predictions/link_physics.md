# Predictions: light, copper and switches of a rack, written before the change

Dec 22 2026. Three corrections, each an option of `accuracy:` that is off unless a chip file or `vlsr rack --accuracy` asks for it. Off, every stored number stays bit for bit.

## 1. Modulation amplitude (`optics: modulation_amplitude`)

The receiver is rated at -8.2 dBm of optical modulation amplitude (Patel et al., JSSC 2022, section VI: "the sensitivity of -8.2-dBm OMA at the pre-FEC SER limit of 4.8 x 10^-4"). The paper does not
write "outer", but it states the modulator's outer extinction ratio beside it; the outer amplitude is taken. The budget sets this figure against the laser's steady power less the modulator's insertion loss.
What arrives as amplitude is less: P (T_high - T_low).

- Ring (Yuan et al., Nature Communications 2024): the levels follow from the measured dip (5.7 nm, 0.35 nm, 16 dB), the 0.1 nm detuning and 1.6 V on 27.3 pm/V. Seen before this: 0.265 and 0.117 of the light, so 8.3 dB, and 9.2 dB
  with the 0.9 dB off resonance. The levels are 3.55 dB apart; the paper measures an outer extinction ratio of 3.6 dB, which did not enter. If its -6 dB point is the mean of the levels the loss is 8.0 dB, if the top level 9.4.
- Mach-Zehnder (Perez-Galacho et al., 2017): 3.6 dB insertion and 5 dB extinction, so 1.65 dB more, 5.25 dB.

Prediction: laser 5.2 times on a ring and 1.5 times on a Mach-Zehnder. A ring link from parts at 112 Gb/s goes from 2.97 to 7.1 pJ/bit with the heater, clocking and digital terms `measured_ring` already adds (6.79 there).
The rack starts from measured engines, so 5.70 becomes 6.3 pJ/bit. Energy per token of a 576-chip rack with a leaf and spine network moves by under 2%, because its switches draw more than its light.

## 2. Switches and copper (`switch_chips: published`, `copper_loss: by_length`)

`switch_chips` exists. A chip file that states it is priced without it: the option is read while the chip is simulated and gone when the rack is. The four places that price a rack of a chip will read the file's network options.
Prediction: `vlsr rack` with the flag does not move; the tab and `vlsr roofline --chips` do.

`copper_loss: by_length`: a lane in the rack is priced at the loss of its cable, the least-squares fit on the IEEE channel files (7.56 dB/m, 7.5 dB of connectors, 4 + 4 dB hosts at 200 Gb/s), at the longest run between trays, 0.80 m,
and at the rate of the lanes the switch has. Seen before this: 13.4 dB at 100 Gb/s and 21.4 dB at 200 Gb/s, against 15 dB assumed for both. So 1.47 pJ/bit becomes 1.38 with the older switch and 1.82 with the published one.
Boards (four A100s, eight H100s) keep 15 dB: no length was read for them.

Prediction, Qwen3-8B on 32 of `nw45_vlsr_realistic`, tensor parallel, reduction in the switch: 18 switch chips become 8, their power halves to 3.4 kW, the lanes go from 340 to 420 W, and energy per token falls from 1,772 to about 1,120 mJ.
Speed does not move.

## 3. The stored rank steps

`data/rack/arch_scale*.json` were simulated on a chip whose own step is 22 ms for Qwen3-8B; the realistic chip takes 69 ms. Prediction: the network's share falls about three times, so tensor efficiency on 16 chips rises from 37% to above 55%;
the repeated share of Qwen3-8B stays between 5 and 10%, and Qwen4's falls, because its vector work on residual streams (which repeats) slowed by the corner alone and its products by more.

## 4. Echoes later than 30 symbols

On the measured 14 dB backplane 91% of the residual interference arrives more than 30 symbols late. The file starts at 10 MHz or above and the program holds its lowest amplitude down to zero frequency.
Prediction: mostly real. An error at the lowest frequencies is slow, so it would show as a flat offset over hundreds of symbols; reflections of a connector 1 to 2 ns away show as separate peaks. Expect over 70% of the late power in separate peaks.

## 5. The same runs after two changes of the chip file

Written before any of these runs. `nw45_vlsr_realistic` gets `choices.attention_folds: overlapped` (the next key block loads while the present one works) and `accuracy.fused_stages: in_series` (a product fused with a gate or a softmax runs its own
SRAM traffic beside the arrays). Known: Qwen3-8B on one chip goes from 230.7 to 263.0 tok/s, Qwen4-35B-A3B from 302.8 to 313.5, at 16 sequences.

- **Rack steps.** Attention gets cheaper, so what does not split falls. Past 8 chips each chip still loads a whole key-value head, and overlapping saves its fill and drain, not the load. Qwen3-8B: the repeated share on 16 chips falls from 6.0% to between 3 and 5%; one chip's share on 16
  chips from 8.21 to about 7 ms, on 32 from 6.74 to 5.5 to 6; attention still stops shrinking past 8 chips. Efficiency on 16 chips rises from 47% by 0 to 4 points, because the one-chip step falls too. Qwen4 tensor on 16 chips moves by 2 points at most: residual streams and vector work repeat, and neither
  setting touches them. Expert parallel: the step falls by the same milliseconds as on one chip, so efficiency rises by 1 to 3 points.
- **Mixers.** Grouped attention gains most, 10 to 25% at 4,096 tokens and more at 32,768, where the arrays bound it. Latent and sparse attention gain 5 to 20%. The recurrent mixers have no key blocks and gain only from the feed-forward gate, 2 to 10%. The order stays.
- **Array designs.** Against the few points of the stopped sweep (Qwen4-35B-A3B: 32 x 32 246.8 tok/s, 64 x 64 302.8), 64 x 64 stays the best design or within 5% of it, and taller arrays lose more than they did on the older chip, whose loader wrote 32 rows a cycle and not 8: a block of 128 rows takes 16
  cycles to load, as long as 16 sequences take to stream. `in_use: best` moves only designs whose array count is not a power of two; the sweep's counts all are, so it changes nothing for them.
- **Tall arrays with a faster loader** (added before these two designs ran, with the first four shapes known: 128 x 64 at 8 rows a cycle gives 252.4 tok/s on Qwen4-35B-A3B). At 16 rows a cycle a block of 128 rows loads in 8 cycles, as a block of 64 does today, and each sum visits the SRAM half as often. 128 x 64 passes
  64 x 64 by 5 to 20% on Qwen4-35B-A3B and by 10 to 25% on Qwen3.5-2B, less than the 25% of Qwen3-8B because experts see few rows a tile. 128 x 128 lands within 5% of 128 x 64.
