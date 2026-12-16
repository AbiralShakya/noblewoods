# A100 PCIe matrix timing

The A100 PCIe profile uses an 8 × 4 × 8 per-core, per-clock rounding tile for the
FP16 and BF16 model. The precision and per-core normalization are part of that
profile’s modeling contract. H200 SXM models each of its 528 Tensor Cores the
same way, with the same 8 × 4 × 8 per-core tile and a per-core issue rate. NVIDIA
does not publish Hopper's per-clock tile, so the H200 tile is an assumption that
reuses the A100 convention, as the H100 SXM5 preset does. Both profiles group 4
units per SM in `work_group`. RTX 3070 uses the 16 × 8 × 16 warp-MMA tile shape
with its own issue normalization.

A tensor-core work-group tile wave pays one array edge of m + n + k − 2 cycles of
the unit shape, 18 cycles on the 8 × 4 × 8 tile. This is an assumed systolic
fill/drain of the unit shape (no published tensor-core pipeline depth). NVIDIA
does not document Tensor Cores as systolic arrays. The record and the console
label the edge with this basis. Set `pipeline_fill_drain_cycles` to replace it
with an asserted, sourced depth.

See [rate hardware](../RATE_HARDWARE.md) for the complete modeling contract.
