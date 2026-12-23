# How a preset states a number

The presets of chips people can buy (`vlsr/presets/hw/real/`, and a few beside it) follow these rules. A header that says "Conventions" points here.

| Mark | Meaning |
|---|---|
| `Q[S3]: "..."` | A verbatim quote from source S3 of `meta.sources` |
| `DERIVED` | Arithmetic on quoted numbers, written out beside the value or under `evidence:` |
| `REQUIRED-UNKNOWN` | The vendor does not publish it. The value is `null`, and a run that needs it either refuses, prices a stated range, or leaves the term out and says so |
| `assumptions:` | A value somebody chose, with the reason. It appears on the report's assumption card |
| `evidence: ... scope:` | What the number covers. Several presets divide the board's rated power by the peak rate, so `energy_pj_per_mac` holds memory, I/O and idle power too. Such a chip's energy is an envelope, not a sum of parts |

`null` and zero differ: `launch_overhead_us: null` is unknown, and the step is priced without it.

```python
from vlsr.backends import presets_real
presets_real.required_inputs("tenstorrent_wormhole_n150")        # what the vendor does not publish
presets_real.load("tenstorrent_wormhole_n150", overrides={"compute": {"fpu": {"launch_overhead_us": 7.7}}}, override_source="tt-metal GEMM_FLOPS, intercept of three runs")
```

Overridden fields are listed in the result. The format of the file itself: [rate-level hardware](../RATE_HARDWARE.md).
