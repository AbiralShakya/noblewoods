"""Unit tests of the native weight unpack rewrite (vlsr.weight_unpack)."""
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple
import pytest
from vlsr.weight_unpack import apply, parse


@dataclass(frozen=True)
class Op:
    name: str
    kind: str
    deps: Tuple[str, ...] = ()
    projection_operand: Any = None
    vector_conversions: Tuple = ()
    vector_ops: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class WL:
    ops: list


def wl():
    return WL([Op("a", "vector"),
               Op("w.dequant", "vector", ("a",), "B", (("int4", "int8", 10, True),), {"convert": 10}),
               Op("mm", "matmul", ("w.dequant", "a")),
               Op("act.quant", "vector", ("mm",), "A", (("bf16", "int8", 4, False),), {"convert": 4}),
               Op("f.dequant", "vector", ("mm",), "B", (("int4", "bf16", 10, True),), {"convert": 10})])


def test_drops_only_declared_integer_widening_and_rewires_deps():
    out, removed = apply(wl(), [["int4", "int8"]])
    assert removed == ["w.dequant"]
    names = [o.name for o in out.ops]
    assert names == ["a", "mm", "act.quant", "f.dequant"]
    assert out.ops[1].deps == ("a",)                 # inherited, not duplicated


def test_off_by_default_and_rejects_float_targets():
    w = wl()
    assert apply(w, None)[0] is w and apply(w, [])[1] == []
    with pytest.raises(ValueError):
        parse([["int4", "bf16"]])


def test_the_product_says_it_widens_its_own_weights():
    out, _ = apply(wl(), [["int4", "int8"]])
    assert {o.name: o.projection_operand for o in out.ops} == {"a": None, "mm": "B", "act.quant": "A", "f.dequant": "B"}


def test_a_fused_product_keeps_its_tile_schedule():
    """INT4 weights widened by wiring bind to the same joined schedule as INT8 ones. Without the mark the mapper refuses the kernel, and the engine falls back to a bound that adds its phases."""
    from vlsr.mappers.projections import bind_projection
    from vlsr.run import ModelSource, make_scenario
    from vlsr.ui_engine import model_path

    def fused(weights, unpack):
        built = ModelSource(str(model_path("qwen3_8b"))).workload(make_scenario("decode", 16, 4096, {"weights": weights, "activations": "int8", "kv_cache": "bf16", "compute": "int8"}))
        ops = [o for o in apply(built, unpack)[0].ops if o.fusion_group == "L0.mlp.gate_up.gemm_epilogue"]
        return bind_projection(ops)
    int8, int4 = fused("int8", None), fused("int4", [["int4", "int8"]])
    assert int8 is not None and int4 is not None
    assert (int4.epilogue, int4.widths["B"], int8.widths["B"]) == (int8.epilogue, 4, 8)
