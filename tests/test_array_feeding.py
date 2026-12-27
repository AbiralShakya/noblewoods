"""accuracy.array_feeding: the activation skew and sum registers of laid-out slices, off by default."""
import pytest

from vlsr import accuracy
from vlsr.array_feeding import activation_words, edge, period_ratio


def test_the_triangle():
    """The slice's own count: 64 rows hold 2,080 INT8 operands, 16,640 flip-flops in the routed netlist."""
    assert activation_words(64, 1) * 8 == 16640
    assert activation_words(64, 3) == sum(3 * r + 1 for r in range(64))
    small, tall = edge("int8", 64, 64, 1), edge("int8", 128, 64, 1)
    assert 3.9 < tall["bits"] / small["bits"] < 4.0
    assert small["area_mm2"] == pytest.approx((16640 * 4.852 + 32 * 1003.5) / 0.6 / 1e6)


def test_heights_that_were_laid_out():
    assert period_ratio(32) == period_ratio(64) == 1.0
    with pytest.raises(ValueError, match="none taller"):
        period_ratio(256)


def test_off_by_default():
    assert accuracy.choice("array_feeding") is None and "array_feeding" not in accuracy.corrected()
