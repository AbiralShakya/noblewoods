# Mixer study: every table

Written by `report.py` from `runs/*.json`. Modelled, 25 C. "no fit": the caches, weights and activations exceed the HBM.
"not priced": the engine holds the DSA index's whole score matrix, which a blocked kernel would not; no number is given.

## decode, nw45_vlsr, batch 1

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 742; 0.151 J; memory bus 73% | 48; 1.54 J; matrix arrays 100% | 12; 5.87 J; matrix arrays 100% |
| GQA, key blocks overlapped | 805; 0.148 J; memory bus 70% | 269; 0.472 J; memory bus 96% | 81; 1.59 J; memory bus 99% |
| MLA | 583; 0.159 J; matrix arrays 96% | 133; 0.542 J; matrix arrays 99% | 37; 1.86 J; matrix arrays 100% |
| DSA | 627; 0.148 J; memory tail 62% | 521; 0.192 J; memory tail 45% | 337; 0.336 J; matrix arrays 63% |
| Gated DeltaNet | 1,122; 0.103 J; vector lanes 43% | 1,122; 0.103 J; vector lanes 43% | 1,122; 0.103 J; vector lanes 43% |
| KDA | 1,089; 0.105 J; vector lanes 39% | 1,089; 0.105 J; vector lanes 39% | 1,089; 0.105 J; vector lanes 39% |
| Mamba-2 | 901; 0.111 J; vector lanes 74% | 901; 0.111 J; vector lanes 74% | 901; 0.111 J; vector lanes 74% |

## decode, nw45_vlsr, batch 16

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 2,670; 0.0433 J; memory bus 73% | 139; 0.483 J; matrix arrays 100% | no fit |
| GQA, key blocks overlapped | 2,670; 0.0433 J; memory bus 73% | 352; 0.258 J; memory bus 96% | no fit |
| MLA | 1,131; 0.0681 J; matrix arrays 99% | 179; 0.413 J; matrix arrays 100% | 46; 1.6 J; matrix arrays 100% |
| DSA | 1,314; 0.0573 J; local SRAM 87% | 946; 0.0994 J; local SRAM 52% | 462; 0.25 J; matrix arrays 64% |
| Gated DeltaNet | 3,312; 0.0235 J; vector lanes 61% | 3,312; 0.0235 J; vector lanes 61% | 3,312; 0.0235 J; vector lanes 61% |
| KDA | 3,249; 0.0239 J; vector lanes 60% | 3,249; 0.0239 J; vector lanes 60% | 3,249; 0.0239 J; vector lanes 60% |
| Mamba-2 | 3,418; 0.0233 J; vector lanes 71% | 3,418; 0.0233 J; vector lanes 71% | 3,418; 0.0233 J; vector lanes 71% |

## decode, nw45_vlsr, batch 64

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 2,866; 0.0397 J; memory bus 71% | no fit | no fit |
| GQA, key blocks overlapped | 2,866; 0.0397 J; memory bus 71% | no fit | no fit |
| MLA | 1,143; 0.0648 J; matrix arrays 100% | 180; 0.41 J; matrix arrays 100% | no fit |
| DSA | 1,383; 0.052 J; local SRAM 83% | 957; 0.096 J; local SRAM 52% | no fit |
| Gated DeltaNet | 3,562; 0.0251 J; vector lanes 62% | 3,562; 0.0251 J; vector lanes 62% | 3,562; 0.0251 J; vector lanes 62% |
| KDA | 3,481; 0.0257 J; vector lanes 61% | 3,481; 0.0257 J; vector lanes 61% | 3,481; 0.0257 J; vector lanes 61% |
| Mamba-2 | 3,412; 0.0222 J; vector lanes 65% | 3,412; 0.0222 J; vector lanes 65% | 3,412; 0.0222 J; vector lanes 65% |

## decode, nw7_vlsr, batch 1

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 836; 0.0985 J; HBM 74% | 54; 0.746 J; matrix arrays 100% | 14; 2.78 J; matrix arrays 100% |
| GQA, key blocks overlapped | 896; 0.0967 J; HBM 72% | 294; 0.309 J; HBM 96% | 88; 1.04 J; HBM 99% |
| MLA | 648; 0.0916 J; matrix arrays 96% | 146; 0.26 J; matrix arrays 99% | 40; 0.838 J; memory tail 99% |
| DSA | 695; 0.0886 J; memory tail 63% | 580; 0.109 J; memory tail 47% | 379; 0.171 J; matrix arrays 62% |
| Gated DeltaNet | 1,275; 0.0678 J; vector lanes 43% | 1,275; 0.0678 J; vector lanes 43% | 1,275; 0.0678 J; vector lanes 43% |
| KDA | 1,237; 0.0687 J; vector lanes 39% | 1,237; 0.0687 J; vector lanes 39% | 1,237; 0.0687 J; vector lanes 39% |
| Mamba-2 | 1,023; 0.0728 J; vector lanes 74% | 1,023; 0.0728 J; vector lanes 74% | 1,023; 0.0728 J; vector lanes 74% |

## decode, nw7_vlsr, batch 16

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 2,860; 0.0238 J; local SRAM 86% | 158; 0.224 J; matrix arrays 100% | no fit |
| GQA, key blocks overlapped | 2,860; 0.0238 J; local SRAM 86% | 753; 0.128 J; local SRAM 98% | no fit |
| MLA | 1,219; 0.0296 J; matrix arrays 99% | 193; 0.175 J; memory tail 99% | 50; 0.674 J; memory tail 100% |
| DSA | 1,382; 0.0274 J; local SRAM 86% | 1,033; 0.0459 J; local SRAM 54% | 516; 0.115 J; matrix arrays 63% |
| Gated DeltaNet | 3,432; 0.0123 J; vector lanes 58% | 3,432; 0.0123 J; vector lanes 58% | 3,432; 0.0123 J; vector lanes 58% |
| KDA | 3,373; 0.0125 J; vector lanes 57% | 3,373; 0.0125 J; vector lanes 57% | 3,373; 0.0125 J; vector lanes 57% |
| Mamba-2 | 3,762; 0.0118 J; vector lanes 71% | 3,762; 0.0118 J; vector lanes 71% | 3,762; 0.0118 J; vector lanes 71% |

## decode, nw7_vlsr, batch 64

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 3,057; 0.0211 J; local SRAM 86% | no fit | no fit |
| GQA, key blocks overlapped | 3,067; 0.0212 J; local SRAM 86% | no fit | no fit |
| MLA | 1,232; 0.0272 J; matrix arrays 100% | 193; 0.173 J; memory tail 99% | no fit |
| DSA | 1,483; 0.023 J; local SRAM 84% | 1,044; 0.0434 J; local SRAM 54% | no fit |
| Gated DeltaNet | 3,904; 0.0136 J; vector lanes 62% | 3,904; 0.0136 J; vector lanes 62% | 3,904; 0.0136 J; vector lanes 62% |
| KDA | 3,817; 0.0141 J; vector lanes 61% | 3,817; 0.0141 J; vector lanes 61% | 3,817; 0.0141 J; vector lanes 61% |
| Mamba-2 | 3,756; 0.0107 J; vector lanes 65% | 3,756; 0.0107 J; vector lanes 65% | 3,756; 0.0107 J; vector lanes 65% |

## decode, a100, batch 1

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 267; 0.947 J; HBM 57% | 222; 1.27 J; HBM 88% | 138; 2.37 J; HBM 95% |
| MLA | 250; 0.956 J; kernel start 57% | 217; 1.18 J; HBM 69% | 144; 1.97 J; HBM 86% |
| DSA | 211; 1.02 J; kernel start 74% | 204; 1.09 J; kernel start 65% | 186; 1.33 J; kernel start 54% |
| Gated DeltaNet | 282; 0.898 J; HBM 67% | 282; 0.898 J; HBM 67% | 282; 0.898 J; HBM 67% |
| KDA | 269; 0.915 J; HBM 56% | 269; 0.915 J; HBM 56% | 269; 0.915 J; HBM 56% |
| Mamba-2 | 281; 0.905 J; HBM 68% | 281; 0.905 J; HBM 68% | 281; 0.905 J; HBM 68% |

## decode, a100, batch 16

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 2,907; 0.107 J; HBM 92% | 869; 0.429 J; HBM 99% | no fit |
| MLA | 3,169; 0.0929 J; HBM 74% | 1,300; 0.305 J; HBM 94% | 430; 1.03 J; HBM 98% |
| DSA | 2,828; 0.1 J; HBM 44% | 2,006; 0.169 J; tensor cores 51% | 953; 0.432 J; tensor cores 76% |
| Gated DeltaNet | 4,033; 0.0689 J; HBM 80% | 4,033; 0.0689 J; HBM 80% | 4,033; 0.0689 J; HBM 80% |
| KDA | 3,863; 0.07 J; HBM 70% | 3,863; 0.07 J; HBM 70% | 3,863; 0.07 J; HBM 70% |
| Mamba-2 | 3,903; 0.0735 J; HBM 84% | 3,903; 0.0735 J; HBM 84% | 3,903; 0.0735 J; HBM 84% |

## decode, a100, batch 64

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 5,617; 0.0652 J; HBM 97% | no fit | no fit |
| MLA | 7,602; 0.0499 J; HBM 88% | 1,709; 0.262 J; HBM 98% | no fit |
| DSA | 7,609; 0.0539 J; HBM 51% | 3,442; 0.129 J; tensor cores 68% | no fit |
| Gated DeltaNet | 12,337; 0.0273 J; HBM 89% | 12,337; 0.0273 J; HBM 89% | 12,337; 0.0273 J; HBM 89% |
| KDA | 11,928; 0.0276 J; HBM 83% | 11,928; 0.0276 J; HBM 83% | 11,928; 0.0276 J; HBM 83% |
| Mamba-2 | 10,711; 0.0322 J; HBM 92% | 10,711; 0.0322 J; HBM 92% | 10,711; 0.0322 J; HBM 92% |

## prefill, nw45_vlsr, batch 1

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 2,918; 0.0231 J; local SRAM 98% | 701; 0.0851 J; local SRAM 100% | . |
| MLA | 3,044; 0.0224 J; matrix arrays 99% | 846; 0.0729 J; matrix arrays 100% | 243; 0.254 J; matrix arrays 100% |
| DSA | 2,926; 0.0214 J; memory tail 59% | 1,527; 0.0447 J; local SRAM 61% | not priced |
| Gated DeltaNet | 4,649; 0.0136 J; matrix arrays 78% | 4,622; 0.0156 J; matrix arrays 78% | 4,652; 0.0136 J; matrix arrays 78% |
| KDA | 4,549; 0.0138 J; matrix arrays 73% | 4,521; 0.0158 J; matrix arrays 73% | 4,552; 0.0138 J; matrix arrays 73% |
| Mamba-2 | 4,293; 0.0138 J; local SRAM 74% | 4,342; 0.0152 J; local SRAM 74% | 4,342; 0.0152 J; local SRAM 74% |

## prefill, nw7_vlsr, batch 1

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| MLA | 3,299; 0.0108 J; memory tail 78% | 915; 0.0307 J; memory tail 97% | 263; 0.106 J; memory tail 99% |
| DSA | 3,089; 0.00979 J; memory tail 58% | 1,626; 0.0201 J; local SRAM 63% | . |
| Gated DeltaNet | 5,055; 0.00628 J; matrix arrays 78% | 5,027; 0.00796 J; matrix arrays 78% | 5,058; 0.00627 J; matrix arrays 78% |
| KDA | 4,952; 0.0064 J; matrix arrays 73% | 4,921; 0.00808 J; matrix arrays 73% | . |
| Mamba-2 | 4,478; 0.00666 J; local SRAM 77% | 4,619; 0.00764 J; local SRAM 77% | . |

## prefill, a100, batch 1

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 69,828; 0.00609 J; tensor cores 85% | 24,950; 0.0167 J; tensor cores 98% | 7,721; 0.0536 J; tensor cores 99% |
| MLA | 59,093; 0.00715 J; tensor cores 96% | 16,063; 0.0259 J; tensor cores 100% | 4,571; 0.0905 J; tensor cores 100% |
| DSA | 40,478; 0.0106 J; tensor cores 81% | 9,035; 0.0475 J; tensor cores 69% | not priced |
| Gated DeltaNet | 92,906; 0.00459 J; tensor cores 70% | 93,262; 0.00459 J; tensor cores 66% | 93,573; 0.00458 J; tensor cores 66% |
| KDA | 90,416; 0.00472 J; tensor cores 68% | 90,144; 0.00476 J; tensor cores 59% | 90,436; 0.00475 J; tensor cores 60% |
| Mamba-2 | 87,661; 0.00491 J; tensor cores 54% | 89,235; 0.00482 J; tensor cores 56% | 89,476; 0.00481 J; tensor cores 56% |

## prefill, a100, batch 16

| mixer in every layer | 4k: tok/s; J/token; what binds the mixer | 32k: tok/s; J/token; what binds the mixer | 128k: tok/s; J/token; what binds the mixer |
|---|---|---|---|
| GQA | 71,401; 0.00594 J; tensor cores 84% | 24,957; 0.0167 J; tensor cores 97% | no fit |
| MLA | 60,342; 0.00698 J; tensor cores 97% | 16,075; 0.0258 J; tensor cores 100% | no fit |
| DSA | 41,047; 0.0104 J; tensor cores 82% | no fit | no fit |
| Gated DeltaNet | 93,378; 0.00459 J; tensor cores 66% | 93,636; 0.00457 J; tensor cores 66% | no fit |
| KDA | 90,235; 0.00476 J; tensor cores 59% | 90,477; 0.00474 J; tensor cores 59% | no fit |
| Mamba-2 | 89,350; 0.00482 J; tensor cores 55% | 89,543; 0.00481 J; tensor cores 56% | no fit |

## Mixer alone, one decode step at batch 16

| chip | mixer | context | ms | of the step | HBM GB | time bound by | switching energy, largest |
|---|---|---|---|---|---|---|---|
| nw45_vlsr | GQA | 4k | 3.31 | 55% | 6.80 | memory bus 73%, local SRAM 13%, matrix arrays 13% | hbm 58%, compute 29% |
| nw45_vlsr | GQA | 32k | 112.39 | 98% | 26.12 | matrix arrays 100%, local SRAM 0%, vector lanes 0% | hbm 49%, compute 40% |
| nw45_vlsr | MLA | 4k | 11.47 | 81% | 2.17 | matrix arrays 99%, vector lanes 1%, HBM 0% | compute 77%, hbm 17% |
| nw45_vlsr | MLA | 32k | 86.46 | 97% | 14.85 | matrix arrays 100%, vector lanes 0%, HBM 0% | compute 79%, hbm 15% |
| nw45_vlsr | DSA | 4k | 9.15 | 75% | 2.29 | local SRAM 87%, matrix arrays 10%, vector lanes 2% | compute 62%, hbm 29% |
| nw45_vlsr | DSA | 32k | 14.24 | 84% | 8.91 | local SRAM 52%, matrix arrays 41%, vector lanes 7% | compute 55%, hbm 36% |
| nw45_vlsr | Gated DeltaNet | 4k | 1.82 | 38% | 0.91 | vector lanes 61%, local SRAM 37%, matrix arrays 2% | hbm 51%, compute 36% |
| nw45_vlsr | Gated DeltaNet | 32k | 1.82 | 38% | 0.91 | vector lanes 61%, local SRAM 37%, matrix arrays 2% | hbm 51%, compute 36% |
| nw45_vlsr | KDA | 4k | 1.91 | 39% | 0.96 | vector lanes 60%, local SRAM 35%, matrix arrays 5% | hbm 51%, compute 35% |
| nw45_vlsr | KDA | 32k | 1.91 | 39% | 0.96 | vector lanes 60%, local SRAM 35%, matrix arrays 5% | hbm 51%, compute 35% |
| nw45_vlsr | Mamba-2 | 4k | 2.00 | 43% | 1.26 | vector lanes 71%, matrix arrays 29% | hbm 54%, compute 30% |
| nw45_vlsr | Mamba-2 | 32k | 2.00 | 43% | 1.26 | vector lanes 71%, matrix arrays 29% | hbm 54%, compute 30% |
| nw7_vlsr | GQA | 4k | 3.10 | 55% | 6.80 | local SRAM 86%, matrix arrays 12%, vector lanes 2% | hbm 89%, compute 6% |
| nw7_vlsr | GQA | 32k | 98.64 | 98% | 26.12 | matrix arrays 100%, local SRAM 0%, vector lanes 0% | hbm 85%, compute 9% |
| nw7_vlsr | MLA | 4k | 10.63 | 81% | 2.17 | matrix arrays 99%, vector lanes 0%, HBM 0% | hbm 60%, compute 35% |
| nw7_vlsr | MLA | 32k | 80.38 | 97% | 14.85 | memory tail 99%, matrix arrays 1%, vector lanes 0% | hbm 57%, compute 38% |
| nw7_vlsr | DSA | 4k | 8.58 | 74% | 2.31 | local SRAM 86%, matrix arrays 11%, vector lanes 2% | hbm 72%, compute 23% |
| nw7_vlsr | DSA | 32k | 12.99 | 84% | 8.91 | local SRAM 54%, matrix arrays 39%, vector lanes 7% | hbm 78%, compute 16% |
| nw7_vlsr | Gated DeltaNet | 4k | 1.68 | 36% | 0.91 | vector lanes 58%, local SRAM 40%, matrix arrays 2% | hbm 85%, compute 9% |
| nw7_vlsr | Gated DeltaNet | 32k | 1.68 | 36% | 0.91 | vector lanes 58%, local SRAM 40%, matrix arrays 2% | hbm 85%, compute 9% |
| nw7_vlsr | KDA | 4k | 1.76 | 37% | 0.96 | vector lanes 57%, local SRAM 38%, matrix arrays 5% | hbm 85%, compute 9% |
| nw7_vlsr | KDA | 32k | 1.76 | 37% | 0.96 | vector lanes 57%, local SRAM 38%, matrix arrays 5% | hbm 85%, compute 9% |
| nw7_vlsr | Mamba-2 | 4k | 1.76 | 41% | 1.26 | vector lanes 71%, matrix arrays 29% | hbm 86%, compute 8% |
| nw7_vlsr | Mamba-2 | 32k | 1.76 | 41% | 1.26 | vector lanes 71%, matrix arrays 29% | hbm 86%, compute 8% |
| a100 | GQA | 4k | 2.83 | 54% | 3.89 | HBM 92%, kernel start 8%, L2 0% | sram 81%, hbm 15% |
| a100 | GQA | 32k | 15.73 | 87% | 26.44 | HBM 99%, kernel start 1%, L2 0% | sram 81%, hbm 16% |
| a100 | MLA | 4k | 2.38 | 50% | 2.48 | HBM 74%, kernel start 26% | sram 72%, compute 14% |
| a100 | MLA | 32k | 9.63 | 80% | 15.16 | HBM 94%, kernel start 6% | sram 71%, compute 16% |
| a100 | DSA | 4k | 2.95 | 55% | 1.96 | HBM 44%, kernel start 43%, tensor cores 14% | sram 74%, compute 16% |
| a100 | DSA | 32k | 5.30 | 69% | 4.81 | tensor cores 51%, kernel start 25%, HBM 24% | sram 60%, compute 31% |
| a100 | Gated DeltaNet | 4k | 1.23 | 33% | 1.16 | HBM 80%, kernel start 19%, L2 2% | sram 77%, hbm 14% |
| a100 | Gated DeltaNet | 32k | 1.23 | 33% | 1.16 | HBM 80%, kernel start 19%, L2 2% | sram 77%, hbm 14% |
| a100 | KDA | 4k | 1.41 | 36% | 1.18 | HBM 70%, kernel start 29%, L2 1% | sram 77%, hbm 14% |
| a100 | KDA | 32k | 1.41 | 36% | 1.18 | HBM 70%, kernel start 29%, L2 1% | sram 77%, hbm 14% |
| a100 | Mamba-2 | 4k | 1.42 | 37% | 1.54 | HBM 84%, kernel start 15%, L2 1% | sram 78%, hbm 15% |
| a100 | Mamba-2 | 32k | 1.42 | 37% | 1.54 | HBM 84%, kernel start 15%, L2 1% | sram 78%, hbm 15% |

## One block swapped in Qwen3.5-2B, decode at 4k, tok/s

| change | nw45_vlsr, batch 1 | nw45_vlsr, batch 16 | nw45_vlsr, batch 64 | nw7_vlsr, batch 1 | nw7_vlsr, batch 16 | nw7_vlsr, batch 64 | a100, batch 1 | a100, batch 16 | a100, batch 64 |
|---|---|---|---|---|---|---|---|---|---|
| as released | 954 | 2,992 | 2,962 | 1,081 | 3,274 | 3,236 | 267 | 3,468 | 8,628 |
| 8 of 128 experts, same active parameters | 694 | 1,293 | 1,945 | 744 | 1,350 | 2,050 | 251 | 1,032 | 2,623 |
| 4 hyper-connection streams | 688 | 2,311 | 2,321 | 782 | 2,553 | 2,553 | 191 | 2,595 | 7,063 |
| 4 mHC streams | 477 | 2,140 | 2,297 | 542 | 2,369 | 2,537 | 199 | 2,706 | 7,288 |
| 12 layers stored, run twice | 977 | 2,992 | 3,090 | 1,108 | 3,274 | 3,378 | 250 | 3,321 | 8,420 |

## Released models as they are, decode, batch 16

| model | chip | ms per token, 4k | 32k | J per token, 4k | HBM GB per token | mixers' share | time bound by, 4k |
|---|---|---|---|---|---|---|---|
| Qwen3-8B: dense, GQA | nw45_vlsr | 1.38 | 32.2 | 0.154 | 1.68 | 48% | local SRAM 70%, matrix arrays 28%, vector lanes 2% |
| Qwen3-8B: dense, GQA | a100 | 1.15 | no fit | 0.388 | 1.55 | 50% | HBM 97%, kernel start 3%, vector units 0% |
| Muse-Glimmer-30B: dense, 16:1 GQA, sliding windows | nw45_vlsr | 3.77 | 8.6 | 0.346 | 2.75 | 30% | local SRAM 67%, matrix arrays 29%, vector lanes 3% |
| Muse-Glimmer-30B: dense, 16:1 GQA, sliding windows | a100 | 2.58 | 2.79 | 0.872 | 3.45 | 22% | HBM 97%, kernel start 3%, vector units 0% |
| Qwen3.5-2B: dense, GDN + GQA | nw45_vlsr | 0.334 | 2.04 | 0.0298 | 0.26 | 50% | matrix arrays 37%, local SRAM 26%, vector lanes 25% |
| Qwen3.5-2B: dense, GDN + GQA | a100 | 0.271 | 0.472 | 0.0849 | 0.32 | 44% | HBM 88%, kernel start 11%, vector units 1% |
| Qwen4-35B-A3B: MoE, GDN + sparse attention, 4 streams | nw45_vlsr | 1.6 | 1.62 | 0.123 | 1.14 | 37% | HBM 34%, local SRAM 32%, vector lanes 21% |
| Qwen4-35B-A3B: MoE, GDN + sparse attention, 4 streams | a100 | no fit | no fit |  |  |  |  |
| Inkling-2-Mini: MoE, 24 layers looped 3 times | nw45_vlsr | 2.83 | 3.67 | 0.234 | 2.49 | 18% | HBM 47%, local SRAM 19%, vector lanes 12% |
| Inkling-2-Mini: MoE, 24 layers looped 3 times | a100 | 3.21 | 3.75 | 1.06 | 4.51 | 12% | HBM 82%, tensor cores 9%, kernel start 8% |
| Nemotron-Cascade-3: MoE, Mamba-2 + GQA | nw45_vlsr | 1.36 | 3.59 | 0.123 | 1.40 | 26% | HBM 49%, matrix arrays 21%, local SRAM 16% |
| Nemotron-Cascade-3: MoE, Mamba-2 + GQA | a100 | 1.57 | 1.67 | 0.54 | 2.32 | 12% | HBM 88%, tensor cores 8%, kernel start 4% |
| GLM-5.3-Flash: MoE, KDA + DSA, mHC * | nw45_vlsr | 8.85 | 9 | 0.754 | 7.93 | 22% | HBM 53%, local SRAM 16%, matrix arrays 13% |
| GLM-5.3-Flash: MoE, KDA + DSA, mHC * | a100 | 10 | 10 | 3.5 | 15.20 | 8% | HBM 89%, tensor cores 9%, kernel start 2% |
| DeepSeek-V4.1-Flash: MoE, compressed attention, mHC * | nw45_vlsr | 9.01 | 9.36 | 0.782 | 8.19 | 11% | HBM 57%, matrix arrays 26%, local SRAM 13% |
| DeepSeek-V4.1-Flash: MoE, compressed attention, mHC * | a100 | 10.6 | 10.7 | not given | 16.15 | 3% | HBM 89%, tensor cores 9%, kernel start 2% |
| Kimi-K3.1-Pro: MoE, KDA + DSA * | nw45_vlsr | 50.5 | 51.8 | 4.5 | 49.93 | 16% | HBM 57%, matrix arrays 29%, local SRAM 8% |
| Kimi-K3.1-Pro: MoE, KDA + DSA * | a100 | 59.4 | 59.8 | 21.3 | 93.30 | 7% | HBM 92%, tensor cores 8%, kernel start 0% |

`*` larger than one chip's memory: priced with the HBM enlarged at the same bandwidth, so a cost of the architecture and not a machine.

## Qwen4-35B-A3B, one setting changed

### nw45_final

| change | 4k, batch 1 | 4k, batch 16 | 32k, batch 1 | 32k, batch 16 |
|---|---|---|---|---|
| as released | 151 (+0.0%); 0.5265 J (+0.0%); vector lanes 46% | 253 (+0.0%); 0.2933 J (+0.0%); vector lanes 58% | 152 (+0.0%); 0.5266 J (+0.0%); vector lanes 46% | 251 (+0.0%); 0.2975 J (+0.0%); vector lanes 58% |
| 4 residual streams to 1 | 161 (+6.6%); 0.4933 J (-6.3%); vector lanes 47% | 272 (+7.4%); 0.2756 J (-6.0%); vector lanes 57% | 161 (+6.3%); 0.4944 J (-6.1%); vector lanes 47% | 269 (+7.3%); 0.2798 J (-5.9%); vector lanes 57% |
| all sparse attention | 166 (+9.9%); 0.4952 J (-5.9%); vector input 28% | 287 (+13.2%); 0.2720 J (-7.2%); vector input 47% | 159 (+4.6%); 0.5170 J (-1.8%); vector input 27% | 275 (+9.6%); 0.2884 J (-3.1%); vector input 45% |
| all Gated DeltaNet | 150 (-0.7%); 0.5289 J (+0.5%); vector lanes 54% | 245 (-3.3%); 0.3002 J (+2.4%); vector lanes 70% | 150 (-1.2%); 0.5289 J (+0.4%); vector lanes 54% | 245 (-2.4%); 0.3002 J (+0.9%); vector lanes 70% |
| 128 experts of 1,024, 4 used | 152 (+0.6%); 0.5237 J (-0.5%); vector lanes 46% | 255 (+0.7%); 0.2916 J (-0.6%); vector lanes 58% | 152 (+0.6%); 0.5239 J (-0.5%); vector lanes 46% | 253 (+0.7%); 0.2959 J (-0.6%); vector lanes 58% |
| 512 experts of 256, 16 used | 149 (-1.2%); 0.5321 J (+1.1%); vector lanes 47% | 250 (-1.3%); 0.2966 J (+1.1%); vector lanes 59% | 150 (-1.2%); 0.5320 J (+1.0%); vector lanes 48% | 248 (-1.3%); 0.3009 J (+1.1%); vector lanes 59% |
| vocabulary 248k to 152k | 162 (+7.4%); 0.4930 J (-6.3%); vector lanes 45% | 259 (+2.2%); 0.2873 J (-2.0%); vector lanes 58% | 162 (+6.9%); 0.4943 J (-6.1%); vector lanes 45% | 256 (+2.2%); 0.2915 J (-2.0%); vector lanes 58% |

### nw45_vlsr

| change | 4k, batch 1 | 4k, batch 16 | 32k, batch 1 | 32k, batch 16 |
|---|---|---|---|---|
| as released | 332 (+0.0%); 0.2598 J (+0.0%); vector lanes 29% | 624 (+0.0%); 0.1231 J (+0.0%); HBM 34% | 332 (+0.0%); 0.2625 J (+0.0%); vector lanes 29% | 618 (+0.0%); 0.1259 J (+0.0%); HBM 34% |
| 4 residual streams to 1 | 348 (+5.0%); 0.2428 J (-6.6%); vector lanes 30% | 662 (+6.1%); 0.1172 J (-4.8%); HBM 36% | 350 (+5.5%); 0.2451 J (-6.6%); vector lanes 30% | 655 (+6.0%); 0.1200 J (-4.7%); HBM 36% |
| all sparse attention | 292 (-11.9%); 0.2813 J (+8.3%); matrix arrays 32% | 525 (-15.8%); 0.1398 J (+13.6%); local SRAM 45% | 281 (-15.2%); 0.2929 J (+11.6%); local SRAM 23% | 508 (-17.7%); 0.1509 J (+19.8%); local SRAM 44% |
| all Gated DeltaNet | 353 (+6.4%); 0.2523 J (-2.9%); vector lanes 34% | 676 (+8.3%); 0.1174 J (-4.6%); HBM 37% | 353 (+6.4%); 0.2523 J (-3.9%); vector lanes 34% | 676 (+9.4%); 0.1174 J (-6.8%); HBM 37% |
| 128 experts of 1,024, 4 used | 336 (+1.4%); 0.2580 J (-0.7%); vector lanes 28% | 627 (+0.4%); 0.1228 J (-0.2%); HBM 34% | 336 (+1.4%); 0.2607 J (-0.7%); vector lanes 28% | 620 (+0.4%); 0.1256 J (-0.2%); HBM 34% |
| 512 experts of 256, 16 used | 322 (-2.8%); 0.2634 J (+1.4%); vector lanes 31% | 619 (-0.8%); 0.1237 J (+0.5%); HBM 34% | 323 (-2.7%); 0.2660 J (+1.3%); vector lanes 31% | 613 (-0.8%); 0.1266 J (+0.5%); HBM 33% |
| vocabulary 248k to 152k | 338 (+2.1%); 0.2507 J (-3.5%); vector lanes 30% | 634 (+1.6%); 0.1209 J (-1.8%); HBM 34% | 337 (+1.7%); 0.2534 J (-3.5%); vector lanes 30% | 627 (+1.5%); 0.1237 J (-1.8%); HBM 34% |

