"""Derivations that replace single fitted or borrowed scalars ("dumb constants") with a mechanism.

One module per constant family. Each module computes the value from one of our layers (Ramulator,
OpenRAM, silicon.links, real checkpoint weights, a GEMM tiling model, ...), writes its result with
provenance to ``data/derivations/<name>.json``, and states the validation (derived vs measured or
reference) in that file. The table of every such constant, before and after, is docs/DERIVATIONS.md.
"""
