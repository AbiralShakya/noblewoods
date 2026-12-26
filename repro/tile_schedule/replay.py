"""Schedules for one weight-stationary array as tables, and their replay in RTL against exact products.

A schedule is a list with one row a clock. ``run`` turns it into the table rtl/tile_replay.sv plays, plays it, and compares every sum that
leaves with the exact product. Needs Verilator 5 and g++; ``simulator="icarus"`` uses Icarus Verilog 12 instead.
"""
import hashlib
import json
import math
import os
import subprocess
import tempfile
from threading import Lock
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("VLSR_RTL_BUILD", Path(tempfile.gettempdir()) / "vlsr_tile_replay"))

ONE_BUILD = Lock()


def operands(blocks, folds, tokens, rows, columns, seed=7):
    """INT8 weights [block, fold, row, column] and activations [fold, token, row]."""
    rng = np.random.default_rng(seed)
    return rng.integers(-127, 128, (blocks, folds, rows, columns), dtype=np.int8), rng.integers(-127, 128, (folds, tokens, rows), dtype=np.int8)


def programme(blocks, folds, together, need=0):
    """Tiles in order: ``together`` blocks take turns, fold by fold. (block, fold, slot) or None for an idle tile. ``need``: tiles a turn takes at least."""
    rounds = max(1, blocks // together)
    tiles, at = [], 0
    for i in range(rounds):
        size = blocks // rounds + (i < blocks % rounds)
        for f in range(folds):
            tiles += [(at + j, f, j) for j in range(size)] + [None] * max(0, need - size)
        at += size
    return tiles


def _hex(rows, path):
    path.write_text("\n".join(rows) + "\n")


def build(simulator, params):
    with ONE_BUILD:                     # the C++ compiler takes a gigabyte or so for a 128-row array
        return _build(simulator, params)


def _build(simulator, params):
    name = simulator + "_" + "_".join(f"{k}{v}" for k, v in params.items())
    sources = [HERE / "rtl/tile_replay.sv", HERE / "rtl/tb.sv"]
    stamp = hashlib.sha256(b"".join(s.read_bytes() for s in sources)).hexdigest()[:12]
    out = CACHE / f"{name}_{stamp}"
    binary = out / "sim"
    if not binary.exists():
        out.mkdir(parents=True, exist_ok=True)
        if simulator == "verilator":
            command = ["verilator", "--binary", "--timing", "-j", "1", "-O3", "--unroll-count", "9", "--output-split", "3000", "--output-split-cfuncs", "300", "-MAKEFLAGS", "OPT_FAST=-O1 OPT_SLOW=-O0", "-Wno-fatal", "-Wno-lint", "-Wno-style", "-Wno-MULTIDRIVEN", "--top-module", "tb", 
                       *(f"-G{k}={v}" for k, v in params.items()), *map(str, sources), "--Mdir", str(out / "obj"), "-o", str(binary)]
        else:
            command = ["iverilog", "-g2012", "-o", str(binary), "-s", "tb", *(f"-Ptb.{k}={v}" for k, v in params.items()), *map(str, sources)]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stdout[-3000:] + done.stderr[-3000:])
    return binary


def run(rows, w, x, *, columns=64, load_rows=8, banks=2, org=1, extra=0, wait=False, simulator="verilator", drains=()):
    """Play ``rows``: dicts with weight (group, block, fold), vector (block, fold, token, opens), read (bank, address, first), write (bank, address), each or None.
    ``drains``: for each first read in order, the (block, token or tokens) it takes out, or None. Returns clocks, conflicts and wrong and checked sums."""
    blocks, folds, r, c = w.shape
    tokens = x.shape[1]
    groups = r // load_rows
    beat = lambda b, f, g: (b * folds + f) * groups + g
    table = []
    for row in rows:
        word = 0
        if row.get("weight"):
            g, b, f = row["weight"]
            word |= 1 | g << 1 | beat(b, f, g) << 9
        if row.get("vector"):
            b, f, m, opens = row["vector"]
            word |= (1 | opens << 1 | (f * tokens + m) << 2) << 32
        if row.get("read"):
            bank, address, first = row["read"]
            word |= (1 | first << 1 | bank << 2 | address << 6) << 64
        if row.get("write"):
            bank, address = row["write"]
            word |= (1 | bank << 1 | address << 5) << 96
        table.append(f"{word:032x}")
    # Powers of two from 1,024 on, so that few sizes are compiled.
    size = 1 << math.ceil(math.log2(max(len(table), 1024)))
    beats, vectors = blocks * folds * groups, folds * tokens
    params = dict(R=r, C=c, LR=load_rows, NB=banks, ORG=org, XW=extra, ARB=int(wait), T=size, NW=1 << math.ceil(math.log2(max(beats, 1024))), NA=1 << math.ceil(math.log2(max(vectors, 64))))
    binary = build(simulator, params)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        _hex(table + ["0" * 32] * (size - len(table)), folder / "table.hex")
        packed = w.reshape(beats, load_rows * c).astype(np.uint8)[:, ::-1]
        _hex([row.tobytes().hex() for row in packed], folder / "weights.hex")
        _hex([row.tobytes().hex() for row in x.reshape(vectors, r).astype(np.uint8)[:, ::-1]], folder / "vectors.hex")
        done = subprocess.run([str(binary), f"+dir={folder}"] if simulator == "verilator" else ["vvp", "-n", str(binary), f"+dir={folder}"], capture_output=True, text=True)
        line = next((l for l in done.stdout.splitlines() if l.startswith("{")), None)
        if line is None:
            raise RuntimeError(done.stdout[-2000:] + done.stderr[-2000:])
        found = json.loads(line)
        got = [[] for _ in range(c)]
        for text in (folder / "sums.txt").read_text().splitlines():
            column, value = text.split()
            got[int(column)].append(value)
    exact = np.einsum("bfrc,fmr->bmc", w.astype(np.int64), x.astype(np.int64))
    # Each first read gives one sum a column, or two where a word holds two vectors.
    out = [None if d is None else (d[0], m) for d in drains for m in ((None,) if d is None and org != 2 else (None, None) if d is None else d[1])]
    wrong = checked = 0
    first = None
    for column in range(c):
        for i, want in enumerate(out):
            if want is None:
                continue
            checked += 1
            text = got[column][i]
            value = None if "x" in text else int(text, 16)
            true = int(exact[want[0], want[1], column])
            if value is None or (value - true) % (1 << 32):
                wrong += 1
                if first is None:
                    first = {"block": want[0], "token": want[1], "column": column, "got": None if value is None else value - (1 << 32) * (value >> 31), "exact": true}
    return {"clocks": found["clocks"] - (size - len(rows)), "conflicts": found["conflicts"], "checked": checked, "wrong": wrong, **({"first_wrong": first} if first else {})}
