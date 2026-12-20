"""Unit tests of the native weight unpack rewrite (noblewoods.weight_unpack)."""
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple
import pytest
from noblewoods.weight_unpack import apply, parse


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
