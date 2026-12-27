# Workload file

One step of a model as one JSON file. A model team writes it; a hardware or compiler team runs it on its own machine, with `pip install vlsr` and no model at hand. The study that uses it: [workload_file.md](experiments/workload_file.md).

```python
from vlsr import workload_file as wf
wf.write("qwen4_35b_a3b", "step.json", "nvidia_a100_sxm4_80gb", "decode", users=16, context=4096)
step = wf.read("step.json")
wf.Engine("nvidia_a100_sxm4_80gb").price(step)     # the engine: seconds and joules to the digit what the model itself gives there
wf.Estimate(chip_file).price(step)                 # the estimate, for a chip file as a mapping; milliseconds
print(wf.page(wf.compare(before, after, wf.Estimate(chip_file))))
```

**It is the operation table that VLSR already had** (`vlsr.run.workload_to_dict`, format `vlsr.workload/1`), with one section more, `about`. The table is what runs. `about` is worked out from it when the file is written and again when it is read; if the two differ, the file is refused.

| Section | Holds |
|---|---|
| `ops` | every operation as `vlsr.ir.Op`: shapes, format, FLOPs, element operations, bytes read and written of each tensor, order, launch group |
| `tensors` | every tensor as `vlsr.ir.Tensor`: class, format, bytes, shared by all requests or not |
| `meta` | formats, mesh, model, the builder's assumptions |
| `about.numbers` | the unit of every number and how it was got. All are counts, except how many experts a step touches: an expected value for even routing |
| `about.operations` | equal operations of several layers once, with an index expression, extents, bytes, and what is summed over |
| `about.synchronize` | under a split: each collective, its bytes, how many chips it spans, the operation that all of them must have finished, and what it holds up |
| `about.tensors` | first and last user, how long it is kept (`always`, `request`, `step`), and who may drop it |
| `about.launch_groups` | operations that start as one kernel |

## Change something

- **The machine:** another chip file or preset. Nothing in the file changes.
- **The schedule:** launch groups are `fusion_group` of each operation, and order is the order of `ops`. Change them on the object (`dataclasses.replace`) and `wf.dump` it.
- **The model:** write the file again from another config.

## Limits

- A file is one point: one phase, number of users and context, in the formats and with the sampler of the chip it was written for. Another point is another file.
- **The index expression of a recurrent update is not in the table.** `vlsr.ir` holds it as element operations over a shape, and `about` says `elementwise`. Matrix products have theirs in full.
- The names of tensors tell what they are. Which operand of a product is `A` and which `B` is not stated.
- A split file is one chip's share. `Estimate` prices the chip's part; `Engine` refuses it, and neither adds the network.
- Dynamic expert routing cannot be written.
- With `Engine(..., reuse=True)` each kind of layer is simulated once. It is quicker, and no longer exact to the digit (0.02% on the case we checked).
- A file is 0.5 to 4 MB.
