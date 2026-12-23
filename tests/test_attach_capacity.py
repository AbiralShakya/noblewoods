"""Memory capacity from a pasted datasheet (vlsr.ui_extract)."""
import pytest

from vlsr.ui_extract import extract_hardware


@pytest.mark.parametrize("line, capacity", [
    ("144GB HBM3E, 4.8 TB/s", "144GB"),                 # size and speed on one line
    ("Memory: 144 GB HBM3E", "144GB"),
    ("Memory 1.5 TB/s and 96 GB HBM3", "96GB"),
    ("HBM bandwidth 4.8 TB/s", None),                    # a rate is not a size
    ("HBM 4.8 TB/s, L2 cache 96 GB", None),              # nor is a cache
])
def test_capacity(line, capacity):
    text = f"Acme X1\n{line}\nBF16 1200 TFLOPS"
    found = extract_hardware(text, [(1, part) for part in text.split("\n")], "x1.txt")
    assert next((row["value"] for row in found["extractions"] if row["field"] == "memory[0].capacity"), None) == capacity
