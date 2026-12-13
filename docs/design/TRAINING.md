# Dense training schedules

`noblewoods design` accepts a `train` workload in a single named stage with `schedule.policy: training`.
The stage uses the same hardware tiers, compute units, placement and physical ledger as other workloads.
The pool is one installed rank group. `parallelism.dp` specifies synchronized replicas in that group.
`parallelism.microbatches` splits each rank's portion of the system batch into equal sequential
forward/backward pairs. An optimizer update follows the last pair. The rank interconnect is declared
inside the hardware. Each gradient bucket is packed into equal chunks. One-way ring reduce-scatter rounds
produce partial sums before the next transfer. All-gather rounds return the reduced chunks before unpacking.
Two adjacent ranks use opposite directions of one duplex edge. Hierarchical rings reduce within packages,
reduce across corresponding rank stripes, then gather within packages. Stripes share the package link budget.
Staged tiers carry endpoint reads and writes along their declared paths. A group that cannot close on direct
edges requires an explicit routed schedule.

For a single workload declaration, `train_fwd`, `train_bwd` and `optimizer` evaluate isolated parts of
the step. An optimizer result reports time per update and rates normalized by the associated training
token count. Phase kernel service sums kernel durations per rank. The headline time is elapsed scheduled
device service and accounts for overlap. Host submission, fixed software kernel overhead and update
wall time are outside this timing boundary.

## Work and storage

For a dense projection with `M` token rows, `K` input features and `N` output features, the model
charges `2 M N K` operations for the forward product and for each of its two backward products.
The `6ND` estimate follows for projection matrices alone, with `N` their parameter count and `D`
the number of training tokens. Embedding row lookup and scatter, attention, normalization, residuals,
loss and optimizer operations have their own counts. The attention FLOPs follow the count of query/key
pairs and use the GQA head assignment. The causal mapper uses a rounded-up mean key extent where row
lengths vary. Useful FLOPs count visible pairs. The rounded rectangle describes the mapper's shape, and
the analytical mapper can scale its resource estimate by the useful-work fraction. Neither number
establishes actual kernel issue or peak live storage. Logical operand bytes represent each declared
read and write. Mappers can charge more physical traffic for tiling, repeated loads and access granularity.

`workload.build.attention_impl: dense_masked` materializes and saves attention probabilities.
`skip_masked` uses visible pairs and replays scores and probabilities in backward. It retains Q, K and V.
The replay is an operator-level policy. The model does not schedule checkpoint replay of entire blocks.
Loss uses a supplied target for each position, a saved row log-sum-exp and mean cross-entropy.
The log primitive uses the modeled exponential issue rate. Targets are already aligned with logits
when supplied to the step. Each token derivative is scaled by the reciprocal of the system loss-token
count before microbatch and rank gradients are summed. Padding, ignored positions and dropout are
outside this schedule's scope. A stored operand in a different format from its matrix consumer passes
through a materialized cast with its own read, write and conversion work.

`workload.optimizer` selects `adamw` or `muon`. `workload.precision.optimizer` selects the gradient,
master and moment formats and defaults to FP32. The compute copy has separate storage when its format
differs from the master. With FP32 gradients, master and moments, plus a BF16 compute copy, the AdamW
update reads 16 bytes and writes 14 bytes per parameter before mapping. It uses decoupled decay and
scales moments to account for their zero initialization. A parameter shares storage with its master
when their formats match. The weight precision selection applies to matrices. Biases and norm scales
use the model dtype, and the report lists their effective formats separately. AdamW steps are described in the [PyTorch AdamW algorithm](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html).

Muon applies momentum and the Newton–Schulz polynomial to hidden matrices and uses AdamW for embedding,
output and one-dimensional parameters. Set `workload.build.muon_ns_iterations` to a positive integer.
Gate and up matrices are independent. A normalized `a × b` matrix with `a ≤ b` requires two `2 a² b`
products and one `2 a³` product per iteration, plus polynomial and iterate vector operations. The
Gram, squared Gram and iterate product have separate storage. See the [PyTorch Muon algorithm](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Muon.html).

The schedule supports dense gated-SiLU decoders with full or sliding attention. Tensor, expert and pipeline
sharding require a corresponding training schedule. The data-parallel path charges logical bucket and endpoint
traffic along with physical collective service on the configured network. The allocator can conservatively
retain activation and temporary allocations across phase boundaries. Reported times describe modeled
service and depend on the available memory-path, mapping, dispatch and thermal evidence.


The [training example](../../examples/design/transformer_training.yaml) is a single-rank reference
with on-die OpenRAM state and workspace. Its 2,048-token vocabulary keeps the full AdamW state on
the 45 nm die. SRAM port rates, access energies and latency use characterized macros and derived
H-tree distribution. Matrix energy and clocks use the routed Nangate45 bank model. The physical
floor and console report the installed bandwidth and mapped operand intake.

The vector datapath uses an eight-slot range-reduction, polynomial and scaling sequence for exp.
The simple-op, rotate, divide and reciprocal-root issue reservations are design budgets. The
shared budget is 10 pJ per vector result, including special operations. Routed BF16 lane area and
leakage supply the vector lane planning estimate. The die's power-supply and power-density limits
are declared operating budgets. These assumptions bound a modeled schedule.

The reference uses materialized kernels, with operand and output transfers charged through their
actual SRAM homes. `hardware.fusion_patterns: [none]` selects this policy.
`schedule.require_memory_completion: true` refuses a result with missing or disabled memory timing,
including an unpriced HBM PHY endpoint or an analytical fusion that cannot establish operand
readiness and output release. The on-die reference needs no off-die PHY.

The modeled update takes 2.000083 ms and 15.875510 mJ. Each row varies one input class on
the same workload and installed design. The two values in each cell correspond to scaling
that class by 0.5 and 1.5. All cases retain complete memory paths.

| Input varied | Time per update (ms) | Energy per update (mJ) |
| --- | ---: | ---: |
| Polynomial exponential issue | 2.037504 / 1.987610 | 16.131495 / 15.790182 |
| Other vector issue reservations | 3.837426 / 1.387636 | 28.444331 / 11.685903 |
| Vector energy budget | 2.000083 / 2.000083 | 15.694717 / 16.056303 |
| Vector lane idle power budget | 2.000083 / 2.000083 | 15.861962 / 15.889059 |
| Matrix access, arithmetic and idle energy | 2.000083 / 2.000083 | 13.609623 / 18.141398 |
| SRAM access and idle energy | 2.000083 / 2.000083 | 10.397984 / 21.353037 |
| SRAM port bandwidth | 2.000615 / 1.999906 | 15.890635 / 15.874297 |
| On-die read and write interface latency | 1.999289 / 2.000878 | 15.870076 / 15.880945 |
| Power-supply budget | 2.000083 / 2.000083 | 15.875510 / 15.875510 |
| Power-density budget | 2.000083 / 2.000083 | 15.875510 / 15.875510 |

Selecting the existing buffered controller pipeline gives 2.001470 ms and 15.884999 mJ.
The supply and density limits are inactive across their tested ranges.
