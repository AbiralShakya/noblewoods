# A machine of your own: what can be said, what it was checked against, where it is wrong

23 December 2026. Predictions, committed first: [ideas_machine.md](../predictions/ideas_machine.md). Every table below comes from

```bash
python -m vlsr.ideas.library.machine_published      # published machines beside their measurements, 5 seconds
python -m vlsr.ideas.library.machine_start_here     # a machine to copy, 10 seconds
pytest tests/test_ideas_machine.py                  # a minute
```

## What a machine is

Units, memories and wires in a list, and a loop nest for its products. `machine()` returns the dict a chip file gives. Area, energy, leakage and latency come from the process pack. DRAM and package interfaces are not in the pack, so they are stated and need a source.

```python
chip = machine("mine", node=7, clock_ghz=1.0, parts=[
    simd("core", lanes=16, count=1024, packed={"bf16": 2, "int8": 4}),
    sram("local", "4MiB", count=1024, bytes_per_clock=192, resident=EVERYTHING, workspace="1MiB"),
    mesh("noc", 32, 32, bytes_per_clock=32, stop_mm=1.2)])
chip = dataflow(chip, ".*", [
    {"level": "local", "remote": True, "keep": ["A", "B"], "via": "noc", "for": [["G", "rest"], ["K", "min(K, 32)"]], "spread": [["M", "min(M, 32)", "y"], ["N", "min(N, 32)", "x"]]},
    {"level": "local", "for": [["M", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["K", "min(K, lanes)"]]}])
```

| Verb | Does |
|---|---|
| `resize`, `add`, `remove` | change a part and derive it again. A vendor's typed numbers move by the pack's ratio of the two sizes |
| `place`, `bypass` | say where a tensor class lives, and which level a nest does not hold a tensor at |
| `dataflow` | give operations a nest, by name. `chosen(result)` shows what ran; `as_nest` turns the engine's own tile plan into a nest |
| `split` | run one product in parts on two units at the same time |

A nest is refused, with the reason, when its loops do not cover a dimension, a tile does not fit, the array or network has too few stops, a level is not built for a tensor, a name does not exist, or an input is said to be in place and is not.

Tables from any run, on any chip (`vlsr.tables`, `vlsr roofline --data DIR`): `traffic` (bytes of each operation, tensor and level), `occupancy`, `working_set` (traffic to the next level against capacity, by phase), `mapping` (nest or tile, utilization, and what the other multiplier-clocks waited for).

## The counting

For a tensor kept at two levels, the bytes between them are those that enter the inner box as the loops walk it over the tensor (equation in the predictions). It was compared with a program that takes every turn of every loop and names every element: 240 random nests in the tests and about 3,000 while building, products and strided convolutions. All equal.

The engine's own plan for a product on `nw45_vlsr_realistic`, given back as a nest, moves the same bytes of weights and inputs at every level. Sums differ by one read before the first fold, which the engine charges on some plans and the RTL does not need. Energy is within 0.6%. With the option that counts the wait for a sum, the nest is 5 to 16% shorter on six products, because the engine rounds each wait up to whole tiles.

## Against machines that exist

**TPU v1** ([ISCA 2017](https://arxiv.org/abs/1704.04760), Tables 1 and 3). Equal square layers, since shapes are not published. Shares are of matrix time.

| | TOPS | Published | Active / shifting / waiting for weights | Published |
|---|---:|---:|---|---|
| MLP0 | 13.4 | 12.3 | 15.4 / 19.7 / 65.0 | 15.4 / 19.3 / 65.3 |
| MLP1 | 11.0 | 9.7 | 15.8 / 24.0 / 60.2 | 15.6 / 19.7 / 64.9 |
| LSTM0 | 4.3 | 3.7 | 5.1 / 20.3 / 74.6 | 10.0 / 19.2 / 70.8 |
| LSTM1 | 6.3 | **2.8** | 7.8 / 20.7 / 71.5 | 11.7 / 19.1 / 69.2 |
| CNN0 | 84.8 | 86.0 | compute bound | compute bound |

TOPS leaves out the 10 to 32% of cycles the paper calls non-matrix. LSTM1 is 2.2 times too fast: 40% of its matrix unit holds no weight in the paper, and equal squares leave 13% empty. CNN1 was not tried, because its answer is in shapes the paper does not give.

**Eyeriss** ([JSSC 2017](https://eems.mit.edu/wp-content/uploads/2016/11/eyeriss_jssc_2017.pdf)). The mapping of Table III as a nest, against Table V and Fig. 9 (DRAM before compression).

| AlexNet | Cells busy | Published | DRAM MB | Published | Buffer MB | Published | Processing ms | Published | Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CONV1 | 154 | 154 | 6.08 | 6.05 | 20.0 | 18.5 | 15.3 | 16.5 | -7% |
| CONV2 | 135 | 135 | 5.43 | 5.43 | 79.0 | 77.6 | 34.7 | 39.2 | -11% |
| CONV3 | 156 | 156 | 5.05 | 5.07 | 72.0 | **50.2** | 21.9 | 21.8 | 0% |
| CONV4 | 156 | 156 | 3.92 | 3.93 | 39.4 | 37.4 | 15.2 | 16.0 | -5% |
| CONV5 | 156 | 156 | 2.61 | 2.61 | 26.3 | 24.9 | 10.1 | 10.0 | +1% |

CONV3's buffer bytes are 43% above the paper's. Table III gives CONV3 four channels a pass and CONV4 six, yet Table V has the same buffer bytes a product in both (0.084). The two tables cannot both hold by this count. The time favours Table III: at four channels the 64-bit psum network is the limit, and that gives the measured 21.8 ms.

**A wafer of cores** ([WaferLLM, OSDI 2025](https://arxiv.org/abs/2502.04563); network model of [Luczynski et al., HPDC 2024](https://arxiv.org/abs/2404.15888)). Clocks of a matrix-vector product, WSE-2, nest over measured:

| P x P cores | 120 | 240 | 360 | 480 | 600 |
|---|---:|---:|---:|---:|---:|
| 4K, chain reduce and broadcast | 0.95 | 0.93 | 1.06 | 1.06 | 1.00 |
| 8K | 1.03 | 1.00 | 0.97 | 0.94 | 0.99 |
| 16K | 1.01 | 0.99 | 0.97 | 1.00 | 0.94 |
| 4K, two-phase reduce | 0.84 | 0.76 | 0.94 | 0.96 | 0.95 |
| 8K | 0.97 | 0.87 | 0.87 | 0.85 | 0.83 |
| 16K | 0.98 | 0.93 | 0.91 | 0.92 | 0.88 |
| **4K, slowest resource alone** | 0.40 | 0.08 | 0.03 | 0.01 | **0.007** |

| Llama 3 8B, one user, whole step, tokens/s | 420 | 540 | 660 |
|---|---:|---:|---:|
| Measured decode (Table 4) | 2,700 | 2,502 | 2,243 |
| Every product fetches its input | 2,640 | 2,271 | 1,958 |
| q, k and v share one fetch | 2,826 (+5%) | 2,448 (-2%) | 2,119 (-6%) |

| Prompt of 4,096 tokens (Table 3) | 480 | 600 | 720 |
|---|---:|---:|---:|
| Measured | 20,321 | 25,037 | 27,687 |
| Nest | 45,600 | 70,313 | 98,366 |
| Too fast by | **2.2** | **2.8** | **3.6** |

The WSE-3 preset gave 373,500 tokens/s on Llama 3.1 8B where [Cerebras publishes 1,800](https://www.cerebras.ai/press-release/cerebras-launches-the-worlds-fastest-ai-inference). With `distance(side)` it gives 2,907, 2,499 and 1,247 on regions of 180, 360 and 948 cores a side. The region Cerebras uses is not published, so this is a range (0.7 to 1.6 times) and not a match.

**Arrays.** The RTL of [array_rtl.md](array_rtl.md): dense products -1.1% and -2.5%, expert products -6.7 to -8.4%. In the second group 6 to 7% is DRAM refresh, which a nest does not have, and the rest is the loader's ramp. These are the engine's own errors, reached from the nest. The value product that waits for its sums ([attention_rtl.md](attention_rtl.md)): -2.2 to +7.5% on eight cases. SCALE-Sim v3, 37 products of full tiles in three dataflows: within 1.6%. Part tiles differ by up to 42%, because SCALE-Sim loads and crosses the whole array and a nest only the cells it uses.

**Parts.** Eyeriss's 108 KB buffer from the pack is 1.29 mm2 at 45 nm; the chip's, moved from 65 nm by the square of the node, is 1.10 (+17%). Its power (Fig. 16) over its bytes is 0.52 pJ a bit in CONV1 and 0.36 in CONV5, at 65 nm and 1 V. The pack gives 0.19 to 0.21 at 45 nm, 0.27 to 0.30 if moved to 65 by length alone. So against this one chip SRAM energy is 15 to 50% low; the chip's figure includes its leakage and clocking. Against 18 chips it is 0.84 of silicon with a spread of 2.2 times, and lowest for large macros and at 28 nm and below ([circuits.md](../studies/circuits.md)).

## Where the slowest resource of an operation is the wrong model

1. **One-shot stages.** On a mesh, the input arrives, the cores compute and the sums return, once. The time is the sum of the three. The largest of them is up to 150 times too fast (last row of the first wafer table).
2. **A sum that is needed again.** Two folds of one output block wait for the adders between them: 12,632 clocks where the multipliers need 2,048.
3. **Serial loads.** Eyeriss loads its filters before a pass: 4 to 10% of its time, invisible as a bandwidth.
4. **Short vectors.** Not in the nest either. In WaferLLM's matrix-matrix product, what is left of a turn is 767 clocks at tiles of 12, in three runs with different matrices and core counts, and 409 at tiles of 6, in two. It is instruction start-up, which the paper names and does not measure. It explains the prompts above. A nest takes it as `start`; no published value was found, and none was fitted.

On a systolic array fed by a stream, the first three cost under 3% and the slowest resource is a good model.

## Where the engine assumes a systolic chip

| Assumption | Now |
|---|---|
| One path of memories for all units | A nest names its levels; a unit or memory can sit `at` another memory, and pays only the wires it crosses |
| `count x bandwidth` from anywhere to anywhere | `remote` levels over a network with distance, ramp and adders. Presets still assume it unless they get a mesh |
| The first unit in the file takes every product | A rule names the unit |
| Three dataflows, one array | Any nest, any number of dimensions |
| A product on SIMD reads each operand once, at peak | Counted when it has a nest. Without one, as before |
| Units overlap only in declared pairs, and a shared port is held for a whole operation | `operations="dataflow"` starts what is ready, with the port's total load as a floor (10% on a training step of `two_arrays`) |
| Element operations have no layout | Reductions can have a nest. Other element operations still run at full rate wherever their data is |
| Fused attention is planned for the systolic chip only | **Still so.** A product with a nest leaves the fused plan |
| A chip spec (`chip:`, `base:`) has fixed parts | **Still so.** Its products take nests, its parts only `resize` |

## Five attacks

1. *The wafer's two constants were picked after seeing the figure.* They were in view. With a ramp of 1, 3 or 7 clocks in place of the published 2, the mean error over the 15 vendor points goes from 3% to 22, 20 and 104%. With 1 or 4 products a clock in place of 2, to 23 and 15%. Whole decode steps were run before being compared, and the hand estimate made first was 14 to 32% too fast because it forgot that every product fetches its input.
2. *Averages hide bursts.* A tile's transfers are spread evenly over the turns that use it. For one tensor and a double buffer this is exact: 16 cases against a turn-by-turn model of events, equal. (The equation in the predictions was up to 16% too slow when loading sets the pace and a tile serves several turns. The latency now is $a + rS + o - \max(a, rS, o)$ for a tile that serves $r$ turns.) For two tensors on one port it assumes that inputs pass between the words of a weight tile. **A port that finishes each burst first is up to 28% slower**, worst where the port is about as busy as the multipliers.
3. *Networks do not meet.* Two tensors on one lane add up, and different operations do not share a mesh at the same moment. Bank conflicts, arbitration and deadlock are not modelled. An overloaded mesh will be worse than this.
4. *The search is small.* `"fit"` tries powers of two for the sizes left open, in the loop order given. It does not reorder loops. `product_curve` tries all orders of one level: for 512 cubed it stays within 2.5 times of the bound no schedule can beat, and meets it when everything fits.
5. *7 nm numbers come from 45 nm.* They do, with the bands of `vlsr.node_scaling`. exp and rsqrt on `simd` are counted as eight and four FMAs, and a narrow format shares an FP32 lane's energy. Neither was laid out. The clock is the user's: the pack's own arrays close at 0.32 GHz, and the part says so.

## Three ideas, for scale

| | Machine and step | Time | Energy | What to know |
|---|---|---:|---:|---|
| Attention on the HBM base die | `two_arrays`, Llama 3.1 8B decode, 4K | 0.81 | 1.00 | Only 3% fewer interface bytes: keys and values are 0.5 GB of a 15.5 GB step. Most of the time comes from DRAM four times faster than the pins, which then never wait for it |
| 81% of the rows on one array, the rest on the other | `two_arrays`, SmolLM2 prefill, 1K | 0.92 | 0.90 | Each part reads the whole matrix |
| Weights skip the buffer | `wide`, the same | 1.00 | 1.38 | 16 times the interface bytes |

## Also wrong or missing

- The report shares the FLOPs of a kernel on two matrix units equally between them. Time and energy use the right split.
- A nest cannot say that different cores hold different tiles at one moment (Cannon's shifts). It prices the pipelined broadcast, which moves the same bytes the same distance.
- What two operations leave in place for each other must be said (`carried`), and is checked for layout and not for room.
- The engine still reads each partial sum once before its first fold. The RTL showed that it need not.
- Heat of a part `at` a DRAM stack is not computed.

## Against the predictions

| Predicted | Found |
|---|---|
| TPU v1 shares within a few points, LSTM1 off by two | Yes; TOPS 9 to 15% above published, 5.7 predicted for LSTM1 and 6.3 found |
| Eyeriss DRAM equal, CONV3 buffer 37% high | Yes, and 43% |
| 30 wafer points within 25%, two-phase always low | Yes, worst -24% |
| Decode 3,570, 3,010, 2,560 tokens/s | **Wrong**: 2,826, 2,448, 2,119, and closer to the measurement |
| WSE-3 at 1,000 to 2,600 | 1,247 to 2,907 |
| Matrix-matrix 10 to 40% too fast, 3 times on small tiles | **Wrong on small tiles**: up to 12 times |
| Prompts 2 to 3 and 3 to 5 times too fast | 2.2 and 3.6 |
| RTL within 3% on dense products, experts 6 to 8% fast | Yes; one shape of experts 8.4% |
| SCALE-Sim within 2% | Yes on full tiles |
| Twice the SRAM: 1.2 to 1.5 times the energy of a bit | 1.09 at 256 KiB, 1.22 at 4 MiB, 1.32 at 32, 1.47 at 256 |

Ordinary runs have not moved: four full reports (A100 and `nw45_vlsr_realistic` decode, TPU v5e prefill, WSE-3 decode; 3 to 26 MB) are the same in every field before and after.
