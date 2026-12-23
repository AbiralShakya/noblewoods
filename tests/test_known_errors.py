"""A preset that is known to be far off says so where its speed is shown (vlsr/known_errors.py)."""
from pathlib import Path

from vlsr.known_errors import KNOWN, known_error

ROOT = Path(__file__).resolve().parents[1]


def test_every_name_is_a_preset_and_says_why():
    for name, (label, text) in KNOWN.items():
        assert (ROOT / f"vlsr/presets/hw/real/{name}.yaml").is_file()
        assert len(label) < 30 and "docs/" in text
    assert known_error("nvidia_b200") is None and known_error(None) is None
