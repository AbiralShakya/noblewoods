"""Fetch the device cards this repository may not redistribute.

The Predictive Technology Model cards (ptm.asu.edu) grant no redistribution right, so the PTM 45 nm HP and
22 nm HP cards used by the ``45nm_ptm`` and ``22nm_ptm`` presets are not in the repository. This script
downloads them from the VTR mirror (github.com/verilog-to-routing/vtr-verilog-to-routing, pinned commit,
vtr_flow/tech/PTM_*), checks each file's sha256 against the one its preset records, and only then writes it
to ``silicon/cards/`` (git-ignored), or with ``--cache`` to ``$NOBLEWOODS_CACHE_DIR/cards`` (default
``~/.cache/noblewoods/cards``), where the loader also looks::

    python -m silicon.fetch_cards            # both cards
    python -m silicon.fetch_cards ptm45hp.pm # one card
    python -m silicon.fetch_cards --cache    # into the user cache instead of the checkout

Without them the analytical model of those presets still works (it uses the stored calibration, which the
preset's ``card.sha256`` pins); SPICE paths raise with a pointer here, and their tests skip.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from silicon.tech import CARDS_DIR, fetched_cards_dir

VTR_COMMIT = "dc1f5d41838f48144a9e05f97349e4e86fe0a649"     # last commit touching both files (2012-10-09)
_VTR = f"https://raw.githubusercontent.com/verilog-to-routing/vtr-verilog-to-routing/{VTR_COMMIT}/vtr_flow/tech"

# name -> where it comes from, its sha256 (the same value as the preset's card.sha256) and the presets using it
CARDS: Dict[str, Dict[str, object]] = {
    "ptm45hp.pm": {"url": f"{_VTR}/PTM_45nm/45nm.pm",
                   "sha256": "9ab66a7bc4a547b2f869ceaec03f0a73d90db95cf0a9bb6c581b5a31b2edc2b9",
                   "presets": ("45nm_ptm",)},
    "ptm22hp.pm": {"url": f"{_VTR}/PTM_22nm/22nm.pm",
                   "sha256": "c67592fc5ffac38c4b41bf84ce87531578461e7f57633b640ba97a3e7fe2b2e0",
                   "presets": ("22nm_ptm",)},
}
TIMEOUT_S = 60


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r:      # noqa: S310 (fixed https URL)
        return r.read()


def fetch(names: Optional[Sequence[str]] = None, dest: Path = CARDS_DIR, force: bool = False,
          download: Callable[[str], bytes] = _download) -> List[Path]:
    """Download, verify and write the named cards (default: all). A file whose sha256 does not match is never
    written; an existing file with the right hash is kept (``force`` re-downloads)."""
    out = []
    for name in names or sorted(CARDS):
        if name not in CARDS:
            raise KeyError(f"unknown card {name!r}; fetchable: {sorted(CARDS)}")
        spec = CARDS[name]
        target = Path(dest) / name
        if target.is_file() and not force and hashlib.sha256(target.read_bytes()).hexdigest() == spec["sha256"]:
            out.append(target)
            continue
        data = download(str(spec["url"]))
        got = hashlib.sha256(data).hexdigest()
        if got != spec["sha256"]:
            raise ValueError(f"{name}: downloaded file has sha256 {got}, expected {spec['sha256']} "
                             f"({spec['url']}); not written")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            tmp.write(data)
        os.chmod(tmp.name, 0o644)                    # a plain readable data file, like the shipped cards
        Path(tmp.name).replace(target)
        out.append(target)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    force = "--force" in args
    dest = fetched_cards_dir() if "--cache" in args else CARDS_DIR
    names = [a for a in args if not a.startswith("--")]
    for p in fetch(names or None, dest=dest, force=force):
        print(f"ok {p} (sha256 verified)")


if __name__ == "__main__":
    main()
