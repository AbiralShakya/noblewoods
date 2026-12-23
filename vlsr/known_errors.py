"""Presets whose speed is known to be wrong by more than anyone should have to find out, said where the number is shown."""
from typing import Optional, Tuple

# preset name -> (label for a table's row, the sentence behind it)
KNOWN = {
    "cerebras_wse3": ("known to be far too fast",
                      "Signals cross the wafer in no time in this preset. With a few users the speed is 20 to 200 times too high: Cerebras publishes 1,800 tokens/s "
                      "for one user of Llama 3.1 8B (docs/results/sanity_sweep.md)"),
}


def known_error(preset: Optional[str]) -> Optional[Tuple[str, str]]:
    return KNOWN.get(str(preset))
