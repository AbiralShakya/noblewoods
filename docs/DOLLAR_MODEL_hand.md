# Dollar model: hand predictions, written before the code was run (Dec 18, 2026, about 1:30 PM)

## Check 1: an H100-class part

814 mm² logic die on N4/N5-class silicon, 5 HBM3 stacks of 16 GB, a CoWoS-S interposer of about 2,500 mm².

**Logic die.**
* Gross dies per 300 mm wafer, with 3 mm edge exclusion (usable 294 mm):

  $$\pi \cdot 147^2 / 814 - \pi \cdot 294 / \sqrt{2 \cdot 814} \approx 83.4 - 22.9 \approx 60$$

* Yield, negative binomial with $D_0$ = 0.1 /cm² and $\alpha$ = 2:

  $$(1 + 8.14 \cdot 0.1 / 2)^{-2} = 1.407^{-2} = 0.505$$

* At $17,000 per wafer (CSET's 5 nm model): 17,000 / (60 × 0.505) ≈ **$560 per good die**.

**HBM.** 80 GB × $8.33/GB (Silicon Analysts factory-gate, HBM3) ≈ **$670**.

**Interposer.**
* 2,500 mm², with about 20 gross per wafer.
* Yield at $D_0$ = 0.02 /cm²: (1 + 25 × 0.02 / 2)^-2 = 0.64.
* At a $2,000-3,000 65 nm-class wafer, that is about $150-230.

**Package.** Assembly and test are about $300-500 with 2.5D attach yield; Silicon Analysts puts CoWoS-S at about $750
per H100-class package all-in.

**Per package: about $1,900-2,300.** Published teardown-style estimates put H100 cost of goods around $2,500-3,300,
including more test and margin.

## Check 2: $/million tokens

One package; the numbers chosen to make the arithmetic easy:

| input | value |
|---|---|
| package cost | $2,000, 5-year life, 100 % utilization, so capital is $1.27e-5/s |
| power | 700 W × PUE 1.2 × $0.10/kWh, so $2.33e-5/s |
| throughput | 1,000 tok/s |

**$/M tokens:** (1.27e-5 + 2.33e-5) / 1,000 × 1e6 = **$0.036 per million tokens.** That is device-level: no host,
network, building or margin.
