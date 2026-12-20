# Dollar model (`noblewoods/dollar_model.py`, inputs in `presets/fabric/dollar_model.yaml`)

**What it computes:**
* $ per good die;
* $ per good package;
* tok/s per $;
* $ per million tokens.

Every input is a `[low, central, high]` range with its source, and with which end makes hardware cheaper. So
`optimistic` and `pessimistic` pair the ends consistently. The ranges are published estimates and model outputs, not
contract prices; replace any of them with a quote. The hand predictions were written first, in
`DOLLAR_MODEL_hand.md`.

## The model

| piece | formula and inputs |
|---|---|
| logic die | wafer price ÷ (gross dies × negative-binomial yield); gross dies use a 300 mm wafer, 3 mm edge, and the area-plus-edge-loss formula of `noblewoods.cost`; refused above the 858 mm² reticle |
| HBM | stacks × GB × $/GB (factory-gate per-stack basis) |
| interposer | 65 nm-class wafer ÷ (gross × negative-binomial yield at the interposer's defect density) |
| package | (dies + known-good-die test + HBM + interposer + assembly) ÷ assembly yield, where assembly yield = attach yield^(dies + stacks attached) × hybrid-bond yield^(bonded dies). A failed assembly scraps every good part in it. |
| serving | $/M tokens = (package $ + NRE) ÷ (lifetime × utilization) plus power × PUE × $/kWh, all per second, ÷ tok/s × 1e6. Device level: no host, network, building or margin. |

## Checks against the hand numbers (`tests/test_dollar_model.py`)

* **Logic die, H100-class** (814 mm² at 5 nm, $16,988 wafer, $D_0$ 0.1, α 2): 60 gross dies, 50.5 % yield,
  **$561 per good die** (hand $560).
* **H100-class package** (5 × 16 GB HBM, 2,500 mm² interposer): **$1,862** central; **$1,329** optimistic to
  **$3,803** pessimistic. Hand: $1,900-2,300. Silicon Analysts puts the CoWoS-S package alone at about $750; ours
  (interposer + assembly + yield loss) is $570 central.
* **$/M tokens:** $2,000 package, 700 W, PUE 1.2, $0.10/kWh, 5 years, 1,000 tok/s gives **$0.036 per million
  tokens** (hand $0.036). Capital is 35 % of it.

## Flip points (central inputs)

**Die size: one die against two chiplets on an interposer**, at 5 nm, with an interposer twice the logic area for the
split part. Above the flip defect density, the chiplets are cheaper.

| logic area | flip $D_0$ (/cm²) |
|---:|---:|
| 400 mm² | 0.139 |
| 600 mm² | 0.086 |
| 814 mm² | 0.062 |

* Above the 858 mm² reticle, the split is forced.
* At the central $D_0$ of 0.1, the split already wins from about 550 mm².
* Silicon Analysts reports the crossover near 800 mm² at $D_0$ ≈ 0.17-0.20. The gap is mostly their higher CoWoS cost
  ($700-1,000 a package) against our $142-482 interposer plus $150-500 assembly. That is the input to replace with a
  quote.

**Stacking: memory on the logic die against a hybrid-bonded memory die.** Above the flip bond yield, stacking is
cheaper.

| design | planar | stacked at 99 % bond yield | flip bond yield |
|---|---:|---:|---:|
| our 45 nm die (700 mm² logic + 100 mm² SRAM) | $387 | $389 | **99.6 %** |
| 5 nm, 600 mm² logic + 200 mm² SRAM | $864 | $739 | **84.6 %** |

* On a cheap, high-yield node, a bonded memory die does not pay for itself unless bonding is nearly perfect.
* On an expensive node with large dies, stacking wins at any bond yield imec reports for two tiers (≥ 99 %).
* This is cost only. Leakage and performance differences come from the simulator's energy and tok/s.

## What it does not include yet

Host CPU, NIC, board, rack, building, margin, spares, and HBM yield inside the stack (it is folded into the stack
price). The power figure is the user's wall power.
