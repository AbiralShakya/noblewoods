# Layer pipeline parallelism

A layer pipeline divides the ordered model applications among stages in one
hardware pool. Run the [decode example](../../examples/design/layer_pipeline_decode.yaml)
with `noblewoods design examples/design/layer_pipeline_decode.yaml --detail`.
Use `--json-out ledger.json` to save the event timeline, resident bytes, and
directed link charges. The example demonstrates scheduling on the hardware
reference's stated inputs. Its estimates inherit the reference's applicability
and source limits.

Set `workload.parallelism.pp` to the number of stages and `microbatches` to the
number of equal waves. `workload.batch` counts sequences across the whole
system. It must divide evenly over data replicas and microbatches. Each stage
uses `tp × dp` ranks. Expert parallelism partitions groups inside that grid,
including groups that span data replicas. The output token count includes each
sequence once.

Under `workload.pipeline.stages`, list one named stage per pipeline stage in
application order. `layers` gives the count of consecutive applications,
including loop passes. Counts must cover the model schedule exactly. Optional
`ranks` lists give the installed rank IDs in data replica order, with tensor
rank varying fastest. Give a complete rank mapping or leave every rank list
out. `relay_ranks` optionally lists forwarding-only installed ranks. If omitted,
the router tries stage ranks first, then powers relays on the selected route.
Forwarding reserves a buffer and charges idle power for the scheduled interval.
Embedding runs on the first stage and the token head on the final stage.
Without a stage declaration, the initial split minimizes the largest sum of
forward FLOPs among contiguous cuts, with smaller cut positions breaking ties.
The evaluator maps and checks that split. Supply stage counts and ranks to
check another cut when mapping or capacity makes the initial split unsuitable.

Inference uses `schedule: forward`. Training uses `workload.phase: train`, a
declared context, and `workload.optimizer: adamw` or `muon`. Training permits
`workload.precision.optimizer` and uses the model's normal activation saving
and attention recomputation policy. `schedule: gpipe` runs all forwards, then
backwards in reverse microbatch order. `schedule: 1f1b` warms up each stage,
alternates forward and backward visits, and drains the remaining backwards.
Dense and expert gradient synchronization and the optimizer update occur once
after the backward drain. The schedules follow GPipe Section 2 and Megatron-LM
Section 2.2.1. [GPipe](https://proceedings.neurips.cc/paper_files/paper/2019/file/093f65e080a295f8076b1c5722a46aa2-Paper.pdf),
[Megatron-LM](https://arxiv.org/pdf/2104.04473)

An activation or gradient handoff pairs matching tensor ranks for the same
sequences. It charges the source tier read, directed wire and port service,
intermediate buffering when the route needs it, and the destination tier
write. Per-hop rounds use store-and-forward scheduling. On a switch, declare
the physical switch forwarding rate, latency, incremental energy and buffer.
The schedule serializes fabric visits and holds the stages used by each
visit, allowing independent stages to compute. GPipe and 1F1B reserve saved
activations using their local forward/backward order. Training reserves
destination mailboxes for the step. Inference reuses its activation window and
reserves KV and recurrent state across all waves. Each stage's memory ledger
includes weights, staging, and scratch. Scratch includes forwarding space.
Directional wafer stitching retains its stage and rank owners. Step-average
board limits use the complete powered interval. Kernel-scoped limits also pace
individual transport visits.

The step time gives the finite batch makespan. The bubble factor divides it
by the maximum occupied time of the fabric or any stage. The stage idle fraction
uses all stage timelines over the step. Inference reports the first microbatch
completion alongside TTFT for the last microbatch. Decode starts with a cached
context and uses lockstep across successive decode steps. A serving graph can
use layer pipelines as complete prefill and decode calls. Distinct pools
exchange prefix KV through a typed serving link. Calls sharing a pool require
matching rank ownership and KV placement. Repeated decode uses final-context
service. Missing completion terms leave an otherwise passing SLO unverified.
Known service above a threshold establishes a miss. Pipeline throughput is in prompt, output, or
training tokens per second according to the phase.

The boundary supports residual streams and matching rank layouts. Models
requiring a residual-history or token-ID handoff, cross-stage tied training
weights, per-rank expert skew, and speculative or simulated layer pipelines
require additional placement and synchronization contracts. A
rank-local operation table cannot specify the work of the other stages. Use a
model configuration with the design command for a complete pipeline.
