"""Ramulator 2.1 runs of HBM4 settings the stored table does not hold: another pin rate, stack height or die.

The stored table (vlsr/backends/ramulator_data/hbm4.json) is one device: 8 Gb/s pins, twelve 32 Gibit dice. For any other, the same 17 request
patterns run once in the installed Ramulator, about ten seconds together, and are kept under ``~/.cache/vlsr/ramulator_hbm4``. Same script, same seeds
and same controller as the table (physical/ramulator/hbm4_sweep.py), so the table's own device comes back number for number. For other
devices a mix of reads and writes is the middle of five starting places: from one in eight the two streams share a bank.

Row timings at another rate are Ramulator's 8 Gb/s ones held in nanoseconds; its own 16 Gb/s preset is that too. They are its authors' guesses at
vendor values. Refresh follows the dice (JESD270-4A Table 108, as Ramulator transcribes it).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "physical/ramulator/hbm4_sweep.py"
RUNS = (32, 64, 128, 256, 512, 1024, 2048, 8192, 24576)
MIXES = (25, 50, 75, 90, 97, 99)
PATTERNS = ("read", "write", *(f"runs_{n}" for n in RUNS), *(f"mix_{m}" for m in MIXES))
STORED = (8000, 12, 32)                         # Mb/s a pin, dice a stack, Gibit a die
RATES = (4000, 16000)                           # Ramulator's two presets are 8 and 16 Gb/s; below 4 nothing is given
AT_ONCE, TIMEOUT_S = 4, 120
INSTALL = "sh physical/ramulator/install.sh, in a source checkout of VLSR"


class NotInstalled(ValueError):
    pass


def folder():
    from vlsr.user_state import cache_dir
    return cache_dir() / "ramulator_hbm4"


def installed():
    """(python, Ramulator's python folder) of a finished build, or None."""
    from vlsr.user_state import tools_dir
    home = Path(os.environ.get("VLSR_RAMULATOR_HOME") or tools_dir() / "ramulator2")
    marker = home / "vlsr_python"
    if not marker.is_file() or not SCRIPT.is_file():
        return None
    python = marker.read_text().strip()
    return (python, home / "python") if Path(python).is_file() else None


def _run(tools, stack, cases):
    python, library = tools
    done = subprocess.run([python, str(SCRIPT), "stack", *map(str, stack), *cases], capture_output=True, text=True, timeout=TIMEOUT_S,
                          env={**os.environ, "RAMULATOR_PYTHON": str(library)})
    rows = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    if done.returncode or len(rows) != len(cases):
        raise RuntimeError(f"Ramulator failed on HBM4 {stack}: {done.stderr[-1500:] or done.stdout[-1500:]}")
    return rows


@lru_cache(maxsize=None)
def rows(rate_mbps, dice, die_gibit, gap):
    """The table's rows for this device, from the cache or from Ramulator now."""
    stack = (rate_mbps, dice, die_gibit)
    if not RATES[0] <= rate_mbps <= RATES[1]:
        raise ValueError(f"memory.hbm.pin_rate_gbps: Ramulator's HBM4 timings are given between {RATES[0] / 1000:g} and {RATES[1] / 1000:g} Gb/s, not at {rate_mbps / 1000:g}")
    cases = [f"ramulator:{gap}:page:128:{p}" for p in PATTERNS]
    version = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()[:12] if SCRIPT.is_file() else "none"
    kept = folder() / f"{rate_mbps}_{dice}x{die_gibit}_gap{gap}_{version}.json"
    if kept.is_file():
        try:
            found = json.loads(kept.read_text())
            if len(found) == len(cases):
                return found
        except ValueError:
            pass                                # half a file: run it again
    tools = installed()
    if tools is None:
        raise NotInstalled(f"HBM4 at {rate_mbps / 1000:g} Gb/s with {dice} dice of {die_gibit} Gibit is not among the stored Ramulator runs, and Ramulator is not "
                           f"installed to run it. Install it once with: {INSTALL} (or set memory.hbm.timing: closed_form)")
    parts = [cases[i::AT_ONCE] for i in range(AT_ONCE)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        found = [row for part in pool.map(lambda part: _run(tools, stack, part), parts) for row in part]
    found.sort(key=lambda row: PATTERNS.index(row["pattern"]))
    kept.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=kept.parent, delete=False) as f:
        json.dump(found, f)
    os.replace(f.name, kept)                    # several workers may finish the same run
    return found
