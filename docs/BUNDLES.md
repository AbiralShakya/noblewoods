# Bundles: a number with everything it rests on

```bash
vlsr bundle --list                                                  # the 18 named experiments
vlsr bundle nw45_vlsr_realistic_128.qwen4_35b_a3b.b16               # runs one, writes bundles/NAME
vlsr bundle qwen3_8b my_chip.yaml --batch 16 --against nw45_vlsr_realistic      # your own
vlsr bundle --check bundles/nw45_vlsr_realistic_128.qwen4_35b_a3b.b16           # runs it again and compares every number
```

A step takes half a minute to two minutes. The bundles behind our main claims, in one table: [bundles/README.md](../bundles/README.md).

## What is in the folder

| File | What |
|---|---|
| `README.md` | one page: the result, who planned it, area, timing, what is left out |
| `bundle.json` | the same for a program: the experiment, hashes, engine, mapper, quantities with their kind, both energies |
| `chip.yaml`, `model.json` | the exact inputs. `--check` runs these, not the files that ship today |
| `operations.csv` | the ledger, one row an operation: work, bytes at every boundary, the time each boundary asks, the one that bound it, the mapper, why not the default mapper, the tile |
| `resources.csv`, `background.csv` | each boundary and unit: load, rate, floor, busy time, energy; and the standing watts |
| `mapping.csv` | every product: loop nest or tile, utilization |
| `sources.csv` | every physical input, what it rests on, and its source |
| `report.json` | the roofline report ([schema](roofline_schema.md)) |

## What a number is

| Kind | Meaning |
|---|---|
| floor | no schedule of this work on this chip can beat it, given the inputs |
| estimate | a formula of ours, from the inputs in `sources.csv` |
| simulation | from a circuit or memory simulator |
| layout | from a placed and routed block |
| measurement | from hardware that exists |

**Every speed and energy of our own chips is an estimate**, whatever its inputs are. Inputs can also be *assumed*, *chosen* (a count or a shape of the design) or *published*. No quantity of a bundle of ours is a measurement.

## Two energies

*Never idle* divides the step's energy by its tokens. *Same traffic* gives this chip and a reference one batch each at the pace of the slower: the one that waits pays leakage and memory standby
([COMPARE.md](COMPARE.md#two-energies)). The reference and its pace are in `bundle.json`.

## Who planned the step

AccelForge plans plain matrix products. It declines three kinds of work, and the analytic mapper then plans them: products that read a chosen set of experts, attention joined with its softmax, and
everything on the vector lanes. On Qwen4-35B-A3B with 16 users the analytic mapper plans two thirds of the time of the arrays' operations, so "mapped with AccelForge" is true of the smaller part of that result.

**Without AccelForge the analytic mapper plans everything, and every answer of every command says so**, on its last lines or as `mapper_warning` in `--json`. `--check` of a bundle made with AccelForge then fails and names
the mapper.

## The check

`--check` fails when a file in the folder was edited, or any number of the report or any operation differs by more than one part in a billion. It also says whether the engine's source, the mapper
or the chip file that ships today has changed. The Python and tool versions are recorded and do not decide.

## Pages against bundles

```bash
python scripts/check_docs_against_bundles.py            # README.md and docs/: every number that disagrees with its bundle
python scripts/check_docs_against_bundles.py --all      # and those it set aside, with the reason
```

**Stated sources.** For the pages a reader meets first, [number_sources.json](number_sources.json) says outright where a number comes from: a bundle, or a JSON file that a named script writes. The page must then say what the source says, to the digit.
If either moves, or the sentence is reworded and the entry is not, the check fails (`tests/test_number_sources.py`). `--share` prints how many numbers of each page have a source.

| Source | Written by |
|---|---|
| `bundles/*/bundle.json` | `repro/claim_bundles.py` |
| `repro/front_page_numbers.json` | `repro/front_page_numbers.py`: the commands that README, LEARN, COMPARE and FOLLOW print |
| `repro/front_page_scores.json` | `repro/front_page_scores.py`: predictions against measured A100 runs |
| `repro/fixed_area/points.json` | `repro/fixed_area/export.py`, after `run.py` |
| `repro/expert_tokens/*.json` | `steps.py` and `traces.py` beside them |
| `repro/headline_gpus*.json` | `repro/headline_numbers.py run`; `_public` is the release of 22 December (33dea63f) run by the same script |

A stated source shows that a page repeats what was computed. It does not show that the computation is right. How much of each page is tied, and what is not: [number_sources.md](results/number_sources.md).

**Everything else.** The script judges a number only when the words around it name one chip, model, number of users and unit. What it cannot place it counts and does not judge: a pass is not a proof that a page is right.
Pages that record an older engine carry `<!-- bundles: dated, REASON -->` and say so in their text.
