# The book's numbers against their sources

27 December 2026 (UTC). The book is the branch `vlsr-book`, read at commit ea61a5b and not changed. Its pages were held against the [bundles](../../bundles/README.md), the stored runs of this repository and a few fresh runs. File and line are those of that commit.
Everything about our own chips is a simulation; no such chip exists.

**What agrees.** Every speed and energy of the three chips at 1, 16 and 64 users in Parts 3 and 4, the ledger of the 16-user step (`vlsr.md:45-54`), the one-user floors (`system.md:58-64`), the energy split (`figures.js:1232-1251`) and the shares of the step each boundary sets come out of the bundles to the digit shown.
The A100 training times in `figures.js:1407-1412` are those of `data/validation/a100_training_steps.json`.

## Wrong or out of date

| Where | The book says | Right value | Source |
|---|---|---|---|
| `system.md:209` | 0.180 J a token on one chip | 0.187 J | bundle `nw45_vlsr_realistic.qwen4_35b_a3b.b16` |
| `system.md:209` | "more than 3.5 times" | 3.5 times: 0.651 over 0.187 is 3.48 | the two numbers beside it |
| `system.md:209` | 0.647 J a token in the rack | 0.651 J | `data/rack/arch_scale_realistic.json`, printed in [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md), expert split, 64 chips. An estimate |
| `system.md:241` | 0.647 to 0.188 J a token with an eighth of the port | 0.651 to 0.190 | `data/rack/arch_scale_realistic.json`, printed in [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md), expert split, 64 chips. An estimate |
| `assets/js/figures.js:1398` | 0.647 to 0.188 J | 0.651 to 0.190 | `data/rack/arch_scale_realistic.json`, printed in [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md), expert split, 64 chips. An estimate |
| `assets/js/figures.js:1387` | 0.113 J for the chips and 0.0256 for the links, so the bar adds up to 0.648 | 0.114 and 0.0257, together 0.651 with the switches | `data/rack/arch_scale_realistic.json`, printed in [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md), expert split, 64 chips. An estimate |
| `system.md:260` | 0.39 J a token for 18 switches | 0.383, so 0.38 | `data/rack/arch_scale_realistic.json`, printed in [arch_scale_tables_realistic.md](arch_scale_tables_realistic.md), expert split, 64 chips. An estimate, half port |
| `model.md:122` | 1,300 (latent) against 869 (grouped) tokens/s on an A100 | 1,521 against 945 | `mla on a100` and `gqa on a100` in `repro/front_page_numbers.json`. A simulation. The 124 against 241 on our chip in the same sentence agrees |
| `chip.md:275` | 328.5 tokens/s for the model, 128x64, four sums | 326.7 with as many sums as pay; 328.5 was the engine before it counted refresh | bundle `nw45_vlsr_realistic_128.qwen3_8b.b16` |
| `vlsr.md:74` | the 90% interval -10% to +11%, one user | -9% to +12% | `compare 64 and 128 rows` in `repro/front_page_numbers.json`, as in [COMPARE.md](../COMPARE.md) |
| `vlsr.md:76` | the 90% interval +7% to +31%, 64 users | +7% to +32% | `compare 64 and 128 rows` in `repro/front_page_numbers.json`, as in [COMPARE.md](../COMPARE.md) |

## No source found

The value is in no bundle and in no stored result that names this case with today's engine. It may be right.

| Where | The book says | What is known |
|---|---|---|
| `vlsr.md:87` | 314.5 tokens/s and 180.0 mJ with sums of exact width | no stored run on today's engine; [number_formats.md](number_formats.md) has older ones |
| `vlsr.md:88` | 312.4 tokens/s and 169.2 mJ with INT4 weights, and the +2.2% and 9.4% in `model.md` | as above |
| `vlsr.md:103` | 392.6 against 300.1 tokens/s with the stricter circuits | [one_corner.md](one_corner.md) has 396.6 and 308.3, from an older base |
| `vlsr.md:103` | 898.5 and 907.6 mm2 with the skewed loader | no stored run; one_corner.md has 887 for the second chip, older |
| `chip.md:303` | 300.1 tokens/s and 206.1 mJ, and 898.5 mm2 | as above |
| `chip.md:289` | 174.9 tokens/s at the stricter corner | one_corner.md says 175, on an older base |
| `chip.md:242` | 98, 237, 266; 101, 300, 371 and 64, 243, 346 tokens/s for the arrays of 32x32, 64x32 and 256x128 | no result was stored. Priced again at 1 and 16 users (`repro/book_variants.json`): 98 and 237, 101 and 300, 64 and 243. **They agree**; 64 users was not run again |
| `assets/js/figures.js:1454` | the half-rate loader and the single vector bank, 1 and 16 users | no result was stored. Priced again (`repro/book_variants.json`): 70.5 and 227.9, 74.1 and 121.3 tokens/s. **They agree**, energies too |
| `vlsr.md:39` | 300.5 and 430.8 tokens/s with the analytic mapper, and 21% at one user | no result was stored. Priced again (`repro/book_variants.json`): 300.5 and 430.8, and 137.5 against 113.5 at one user, which is +21% |
| `vlsr.md:92` | 1.9% less energy with 2 MiB of shared SRAM, and 172 mm2 | no result was stored. Priced again: 305.7 tokens/s and 183.3 mJ, -1.9% energy. The area is 171 mm2 in the tables of fixed_area.md |
| `assets/js/figures.js:1269` | the first seven steps of the ladder, 624 to 314 tokens/s, their energies and shares | no stored run: each is an older engine or chip file. The last two agree with the bundles |
| `system.md:74` | 10 to 15% lost without the special-function unit | no stored run found |

## How it was checked

By hand from the bundles' `report.json`, `operations.csv` and `resources.csv`, then by a search of every speed, energy, time, power and area in the five pages for the same digits in `docs/`, `bundles/` and `examples/chips/`.
The derivations of Parts 1 and 2 from wire, SRAM and model constants were not repeated, and neither were the figures that compute their values from those formulas. `assets/js/viz.js` holds older numbers (313.5 tokens/s, 180 mJ) but no page loads it.
