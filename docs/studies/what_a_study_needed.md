# What a researcher could not do without reading our source

26 December 2026, before `vlsr.study`. Each line was tried by hand.

| They want to | What they met | Now |
|---|---|---|
| Change a chip by name | Ports of the local SRAM are `overrides: hardware.tiers.local.regions` and `active_banks_per_region`, which must follow the number of arrays. `repro/fixed_area/study.py` knew the rule | `change(chip={"local_sram.ports": 512})`, one table in `vlsr/knobs.py` |
| Change a model | Edit config.json: 256 a side of the recurrent state is two fields, no recurrent layers is a list of 40 words | `change(model={"recurrent.state": 256})` |
| Use a model we do not ship | The app and `vlsr.stack.point` refuse it | `study()` takes a path, a dict or a Hugging Face id |
| See every level at once | Four scripts: the tile's equation, the operations, `vlsr compare`, `vlsr rack` | `new.against(base)` |
| Know why | `vlsr.ideas.compare` lists bytes and times. Which tensor moved, which limit gave way, is worked out by eye | `new.why(base)` |
| Bring a macro | `circuits: parts: sram` takes numbers for a bit, has no ports, applies to every SRAM of the chip, and keeps ours for what is missing | `base.replace("sram", {...})`: for a macro, asks for each number, and lists what stays ours |
| Find where it turns | A loop, by hand | `new.turns_at("users", base, between=(1, 64))` |
| Know what to do when it does not fit | "needs 2116.7 mm2" | the refusal names studies that fit |
| Give it to somebody | `vlsr bundle` holds one run, not a change or whose numbers it stands on | `save`, `open_study` |
| Describe a machine without our 45 nm numbers | `vlsr.ideas.machine` derives every part from our process pack | `vlsr.study_machine.tables`: five tables, each number asked for |

**Possible since:** the best split of a fixed area in one call (`best`); a cell, a link, the memory, a kernel's time or a power curve of one's own (`replace`); more clocks for an access to the SRAM of a machine of tables (`local_sram.clocks`).
**Still not possible:** an LPDDR chip of ours to start from; knobs of a published chip; BF16 products on a machine of tables; the network by a measured one.
