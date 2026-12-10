# Physical service floors

`noblewoods design SYSTEM.yaml --detail --json-out result.json` reports a physical
time floor beside the estimate for each stage call and each named transfer. It
uses the program, placement and resource routes of that evaluation. The mapper
is selected by `options.mapper`, with `analytic` as the default.

The stage floor is the greatest time required by a modeled resource. A stage
can reuse inputs across operations, keep fused values in local scratch and
overlap service on different resources. Conditional operation terms are
available in the detailed report. Stage arithmetic uses the largest individual
operation on each unit and operation class. Speculative draft floors apply to an
entire branch and give its call count. A transfer floor is per call and uses
the stated endpoint capacities and the shared external channel. The schedule
estimate describes the interval between requests on a shared pool.
Wafer stitch and unrouted collective service appear in the schedule estimate.

## Arithmetic and format

The arithmetic obligation is the compiled MAC or element-operation count. It
uses the selected unit and all instances of that unit, at the declared
`rate_ceiling_ghz` and its operations per cycle. Fabric logic shares one
design clock with no higher clock mode. Silicon with only a nominal or boost
operating point can omit the ceiling. The detailed report records the
requested, execution and accumulator formats and the number of passes in the
chosen route. A declared emulation requires its compiled passes. Numerical
equivalence depends on the recipe. An explicit format substitution describes
work at the substituted precision. The arithmetic floor grants ideal packing.

## Movement and call boundaries

A read counts the distinct logical extent requested by the compiled access,
bounded by the tensor size. A gather with unknown indices can require as
little as one row. A workload with probabilistic expert routing reports a
floor for the compiled routing estimates. Data-dependent expert selections
with apportioned reads supply no compulsory bytes for an individual tier. Repeated extents in the
same stage may overlap completely. Writes declared at the assigned home
are materialization obligations under the cold boundary. A fused value
classified as internal has no such obligation.

An unstaged access crosses the actual home and named links. A mandatory
staging copy visits the staging port in both directions. The same link
described in several legs of one logical route can carry the same bytes.
Independent read and write ceilings constrain their respective directions.
A shared ceiling also constrains their sum on physical single ports, such
as single-ported SRAM, DRAM data pins and the shared controller bus. Rates are upper
service ceilings derived from installed ports, absent stream penalties.
A route with an unstated ceiling supplies no time term for that direction.
Weight delivery reports the installed tier supply, the matrix intake and
the lowest stated rate on that compiled weight path.

The default call boundary is cold on the compute side of each route and
requires the declared writes to reach their homes within the call. A warm
call may grant credits for already supplied inputs and deferred outputs.
A compute-side credit grants those bytes at the end of the entire path and
applies once per shared resource across its incoming routes.
For a value initially in a staging tier, specify credits only on resources
it no longer has to cross. For example, 4 KiB of a read already held in
`sram` can skip these visits if `hbm_attachment` and `logic_controller_to_bank`
both lie before the staging array on the declared path.

```yaml
options:
  floor_boundary:
    resources:
      memory:hbm: {read_credit_bytes: 4KiB}
      link:hbm_attachment: {read_credit_bytes: 4KiB}
      link:logic_controller_to_bank: {read_credit_bytes: 4KiB}
      memory:sram: {write_credit_bytes: 4KiB}
```

The local SRAM read remains in the floor. Credits may cover overlapping
regions when subranges are unspecified. Use physical resource names
(`memory:<tier>`, `link:<name>`, or `intake:<matrix unit>`) without the
direction suffix. Matrix intake accepts read credits. A serving graph applies
its resource credits in each pool that provides those resources. A compiled
call charges a credit only on matching boundary traffic. Credits relax the
floor and leave the evaluator's traffic and timing unchanged. In JSON, each
resource row shows its required work, effective credit, charged work and
ceiling. Detailed operation rows have their own conditional boundaries.

## Finite GEMM I/O

For one fully specified, native classical product (C=AB) with distinct
dense operands, Smith et al. give the following total I/O bound in words.

```text
max(0, 2 M N K / sqrt(S) − 3 S)
```

The cut must carry every access between fast state and all slow backing
or spill stores. Both inputs must come from that boundary, and the complete
output must be materialized across it. The floor allows the theorem's
warm values at either end. Its finite correction already covers that
allowance. The input, output and accumulator widths bound the word
size from below. The fast-state capacity counts every modeled nearer
tier at full capacity, plus the stated upper bound on all reachable
unlisted storage. Use `hardware.logic.unlisted_fast_state_bytes` to
declare this last quantity per rank. Include registers, accumulators,
latches, queues and buffers outside the modeled tiers. State zero only
when the tier list accounts for the complete reachable state.

The reported term divides the theorem bytes by the cut's aggregate
rate ceiling. The result competes with compulsory read, write and shared
service times using a maximum. Multiple ranks, alternative spill routes,
uncertain operand widths, internal producers and credits that defer output
along the product's write path can make this term unavailable.
[Smith et al., Corollary 3.9](https://arxiv.org/abs/1702.02017)
