# The best split of a fixed budget, asked in one call

26 December 2026. Qwen4-35B-A3B, 4,096 tokens, AccelForge, from `nw45_vlsr_realistic`. Speeds and watts are simulations, areas estimates; the search runs on an analytical estimate. No chip exists. Prediction, partly after the fact and marked so: [best_split.md](../predictions/best_split.md).

```python
base.best("area", over=["arrays", "array.rows", "array.columns", "array.load_rows", "array.ports", "lanes"], among=[{"users": 16}, {"users": 1}, {"users": 64}])
```

**It finds both of our published splits without being told of them: D with the engine's arrays, eight 128x64 arrays with the arrays of our slices.** 5,040 designs, 35 or 36 run by the engine, one and a half to three minutes on 16 cores.
**For one user it finds one that no page has: half the arrays, each loaded twice as fast. It is as fast as D or a little faster, on 85% of the area.** That is a tie and not a gain in speed.

| Tokens/s | mm2 | W | 16 users | 1 user | 64 users | Split |
|---|---:|---:|---:|---:|---:|---|
| **Our slices' area,** first at 16 and 64 | 829 | 86.9 | **621.7** | 151.6 | **890.9** | 8 of 128x64, 16 rows, 128 ports each, lanes x3 |
| first at 1 user | 477 | 61.2 | 420.0 | **160.1** | 518.7 | 4 of 64x64, 32 rows, 128 ports each, lanes x2.5 |
| between them | 661 | 69.4 | 524.9 | 156.8 | 695.6 | 8 of 64x64, 32 rows, 128 ports each, lanes x2.5 |
| **The engine's area,** first at 16 and 64 | 826 | 71.1 | **510.3** | 153.7 | **669.4** | D: 8 of 64x64, 16 rows, 64 ports each, lanes x2.5 |
| first at 1 user | 816 | 70.8 | 508.6 | **155.0** | 668.0 | 4 of 128x64, 32 rows, 128 ports each, lanes x2 |

All complete chips: skew registers, 768 KiB of refresh buffer, 2 MiB of shared SRAM. D at the slices' area takes 559 mm2 and gives 154 tokens/s to one user.
Nearly all designs that were run are level with the first by the engine's smallest assumed error (x1.04 a side): 31 of 34 at 16 users with our slices. The call names them. The frontier is a list of designs worth laying out, not a ranking.

**Why four arrays are enough for one user.** A tile that one token passes waits for the bus, which all arrays share, so half the arrays each get their weights twice as fast: experts and the large projections take the same time to the digit. The 2% come from the norms on the lanes (0.92 to 0.59 ms): the lanes are cut into one group an array, and four streams of one token fill four groups and leave the others idle. Dense products with few blocks lose 0.17 ms.

**65 W and our slices' area, 16 users:** 471.8 tokens/s in 572 mm2 at 63.4 W, 16 arrays of 64x32 loaded 32 rows a clock, lanes x1.5. Without the limit 621.7 at 87 W. Between 36 and 64 W every watt buys 12 to 13 tokens/s; there is no knee.

## How it searches, and why it must run the engine

The first version ran the engine once, on the designs the estimate liked best. At one user it then named the wrong one: the estimate is 10 to 25% too fast for many small arrays there, and those filled the list. Now each round of engine runs corrects the estimate near the designs that were run, and the next round is chosen on the corrected one.
What is left is given with the answer: the best design that was not run is expected at 0.93 to 0.97 of the first. That is an estimate, and it is wrong where a kind of design was never run.
The first version also took power from the estimate times one factor, and stopped at 62.3 W and 425.6 tokens/s under a limit of 65. With power corrected in the same way it finds 471.8.

## Against the prediction

- **Right:** D, to the digit, with the engine's arrays. One user: fewer arrays than eight, loaded 32 rows a clock.
- **Miss:** 2 to 5% over D for one user with the engine's arrays. It is 0.8%.
- **Miss:** 480 to 510 tokens/s at 65 W; 472. And no flat part: I expected one after 75 W and the curve does not bend before 64.
- **Miss:** why four arrays win. I expected products of one block and attention. Both lose; the norms on the lanes win.

## The placement, tested

[two_port_macro.md](two_port_macro.md) blamed the state of the convolution for making 64 users of Qwen3.5-2B slower than 16. With all recurrent state in HBM (`state.in`), 64 users run at **1,301.5 tokens/s and not 1,031.7**, and 16 at 1,263.7 against 1,266.0. The reason was right. It is one word in the chip file (`memory.placement`), and the engine's default should be looked at.
