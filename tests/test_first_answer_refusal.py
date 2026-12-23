"""When nothing runs, `vlsr run MODEL CHIP` gives the simulator's reason (vlsr/firstanswer.py)."""
import pytest

from vlsr.firstanswer import Retimer


def test_the_reason_of_the_first_point_that_failed_is_in_the_message():
    rows = [{"feasible": False, "batch": 1, "context": 1024, "error": "weights need 60 GB of 48"}, {"feasible": False, "batch": 16, "context": 4096, "error": "x"}]
    with pytest.raises(ValueError, match=r"0 of 2 trial points .* batch 1, context 1,024: weights need 60 GB of 48\. Try --exact"):
        Retimer(rows)
