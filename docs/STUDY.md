# A study: change something, and see what it does at every level

```python
import vlsr
base = vlsr.study("nw45_vlsr_realistic", "qwen4_35b_a3b", users=16, context=4096, work="generate")
new = base.change(chip={"local_sram.ports": 512})
print(new.against(base))
print(new.why(base))
print(new.turns_at("users", base, between=(1, 64)))
new.save("my_study"); vlsr.open_study("my_study")
```

The first answer takes 10 to 60 seconds, and then it is kept until the engine changes. A study is a value: every call returns a new one. The engine is the one `vlsr run` uses.

| Call | What it does |
|---|---|
| `study(chip, model, users, context, work)` | `chip`: a name, a file or its contents. `model`: a name, a config.json, its contents, or a Hugging Face id. `work`: generate, prompt, forward, backward, train |
| `change(chip={}, model={}, scale={}, users=, context=, work=)` | by the names of `vlsr/knobs.py`; `values()` says what this study has |
| `replace("sram", {...})` | your macro in place of ours. Also `"array"`, `"cell"`, `"link"`, `"memory"`, `"kernel time"`, `"power curve"`: each asks for its numbers by name. `replace("mapper", "analytic")` |
| `run()` | `tokens_per_s`, `j_per_token`, `watts`, `used_mm2`, `operations`, `tensors`, `sources`. After `change(scale={"chips": 64, "split": "dp"})` the first three are those of all 64 chips, an estimate; `network` names what joins them. Every chip gets the same one, `nvl72`, unless you say otherwise: `scale={"network": "dgx_h100_nvswitch"}` is the board an H100 is sold on, and a backward pass of Qwen3-8B on 64 of them then takes 824 ms, not 461 |
| `against(base)` | circuit, tile, kinds of layer, chip, 8 and 64 chips: before, after, limit, next limit, kind of number |
| `why(base)` | `moved`, `unmoved`, `crossed` (tensors in another memory), `off_chip`, `limits` |
| `turns_at(knob, base, between=(a, b))` | where faster turns into the same or slower: sought on the estimate, bracketed by the engine. Within 3% counts as the same |
| `best("area", over=[...], among=[...])` | the best designs on this die: a frontier. `best("watts", most=65, over=[...])` under a limit of power. Searched on the estimate; those given back were run by the engine. Minutes: [an example](results/best_split.md) |

What each number is: tiles, clocks, areas and every rack are estimates; layers and the chip are simulations. No chip of ours exists. A gap under 14% between two of our designs is not settled by the engine: [COMPARE.md](COMPARE.md).

## Your own SRAM macro

```python
mine = {"name": "two ports", "capacity": "4KiB", "ports": 2, "area_mm2": 0.062, "read_pj": 18.6, "write_pj": 20.2, "access_ns": 1.6, "leakage_w": 5.1e-4,
        "source": "layout of March, run 12", "kind": "layout"}
new = base.replace("sram", mine)              # the local SRAM; at="shared_sram" for the other
```

For one macro. A number that is missing is asked for by name, and one that looks like another unit is refused. Three may be left out, and are then listed as assumed: `word_bits` (64), `cycle_ns` (the access time: one access at a time) and `corner` (typical: the chip's slow corner makes it 1.92 times as long).
What stays ours is listed too: the wires from the macros to the arrays, and how many macros work in a clock. `new.sources` has both.

- An access longer than a clock of the arrays makes each partial sum wait a clock more. A cycle longer than a clock takes ports away.
- Our own macro given in this form returns the same speed and power to twelve digits (`tests/test_study_parts.py`).

## A study that does not fit

`StudyError.fixes` holds studies close to it that do, nearest first. They are found by compiling, and each is a study you can run.

## A machine of your own tables

`vlsr.study_machine.tables(name, die=, array=, lanes=, sram=, memory=)` takes five tables and asks for each number that is missing. None of ours is in it. `study()` takes what it returns, and the knobs `arrays`, `array.rows`, `array.columns`, `array.load_rows`, `lanes`, `shared_sram.size`, `shared_sram.ports` and `memory.bandwidth` work on it.
INT8 products only so far. A whole example with invented numbers: `examples/experiments/phone_sram_or_array.py`, and [what it found](results/phone_sram_or_array.md).
