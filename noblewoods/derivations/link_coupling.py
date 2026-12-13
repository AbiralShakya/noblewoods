"""Miller factor of the data that actually crosses the tile links (replaces ``miller: 1.0``).

The constant
------------
``silicon/presets/*.yaml link_defaults.miller = 1.0`` ("quiet or uncorrelated neighbours") multiplies the
coupling capacitance of every derived link, for its energy and for the delay its drivers are sized to.
The derivation is docs/derivations/link_coupling.md; this module measures its inputs.

The mechanism
-------------
Lane ``i`` moves ``d_i = b_i(t+1) - b_i(t)`` in {-1, 0, +1} (units of Vdd) between beats. With ground
capacitance ``Cg`` and coupling ``C_ij`` between lanes, the energy dissipated per beat is
``V^2/2 [Cg sum_i d_i^2 + sum_{i<j} C_ij (d_i - d_j)^2]``. The link model charges
``V^2/2 (Cg + m C_c) `` per toggle, ``C_c = sum_j C_ij``; matching the two over a stream gives the energy
Miller factor of a lane pair

    m_E = E[(d_i - d_j)^2] / E[d_i^2 + d_j^2] = (P_one + 4 P_opp) / (P_one + 2 P_same + 2 P_opp),

with P_one / P_same / P_opp the probabilities that exactly one / both in the same direction / both in
opposite directions of the pair toggle. Independent random bits give P_one = 1/2, P_same = P_opp = 1/8:
m_E = 1, the default. For delay, the victim's coupling capacitance is charged by ``(1 - d_i d_j)`` per
neighbour (0 same, 1 quiet, 2 opposite), so a victim transition sees
``m_D = sum_j C_ij (1 - d_i d_j) / sum_j C_ij``; a synchronous link must close timing at the worst lane of
every beat, so its delay Miller factor is the worst m_D the data produces (reported with a stated
percentile of the per-beat worst lane and of single victim transitions).

Streams are the ones :mod:`noblewoods.derivations.link_activity` measures (weights in ``ws_tile`` order,
int8 / fp8_e4m3 / bf16; mxfp8 / nvfp4 row-major with in-band scales) on the same lane widths
(:data:`link_activity.LINK_LANES`), packed ``word_contiguous`` (bit b of word j on lane j*wb+b, the link
activity packing) or ``bit_plane_msb_grouped`` (all words' bit b side by side). Lanes sit on a line
(on-die wires, interposer traces, HBM DQ) or row-major on a grid of bonds ``GRID_COLS`` wide (4 axial +
4 diagonal neighbours, weights from the tech's bond model). Every stream is compared with a random-bit
control of the same size (i.i.d. uniform bits).

KV-cache reads and decode activations come from one prefill forward pass of the same model per link_activity
text (:func:`measure_runtime`), at the same formats, lanes and packings; only their toggle statistics are kept
(data/derivations/link_coupling_runtime.json), each class with its own random-bit control.

Run ``python -m noblewoods.derivations.link_coupling measure --checkpoint <Qwen3-0.6B model.safetensors>``
``capture --model-dir <that revision's directory> --arrays <dir>`` and ``runtime --arrays <dir>`` to measure, then ``publish`` to write
data/derivations/link_coupling.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from noblewoods._resources import resource_path
from noblewoods.derivations import link_activity as la

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = resource_path("data", "derivations", "link_coupling.json")
RAW_PATH = REPO / "data" / "derivations" / "link_coupling_raw.json"
SPICE_PATH = REPO / "data" / "derivations" / "link_coupling_spice.json"

PACKINGS = ("word_contiguous", "bit_plane_msb_grouped")
TOPOLOGIES = ("line", "grid")
# Which lane arrangement each link of link_activity.LINK_LANES has: on-die wires, interposer traces and the
# HBM DQ escape run side by side; the 3D bus is an array of hybrid bonds.
LINK_TOPOLOGY = {"hbm_phy": "line", "sram_bus_25d": "line", "sram_bus_2d": "line", "sram_bus_3d": "grid"}
# Bonds per grid row: one 64-bit bank word per row of the 3D bus (link_activity: 512 banks x 64 bit).
GRID_COLS = 64
# Delay percentile stated beside the worst case (of the per-beat worst lane and of single victim transitions).
DELAY_PERCENTILE = 99.9


# --------------------------------------------------------------------------------------
# Word stream -> lane bits
# --------------------------------------------------------------------------------------

def lane_bits(words: np.ndarray, word_bits: int, lanes: int, packing: str = "word_contiguous") -> np.ndarray:
    """``(beats, lanes)`` uint8 bits of a 1-D word stream on a ``lanes``-wide link (the beats of
    :func:`link_activity.toggle_stats`). ``word_contiguous``: bit b of word j on lane j*wb + b (LSB first);
    ``bit_plane_msb_grouped``: lane (wb-1-b)*K + j (every word's MSB side by side, then the next bit; the
    packing of ``workloads.weight_stats._pack_beats``)."""
    if packing not in PACKINGS:
        raise ValueError(f"packing must be one of {PACKINGS}, got {packing!r}")
    if lanes % word_bits:
        raise ValueError(f"lanes={lanes} is not a multiple of the {word_bits}-bit word")
    k = lanes // word_bits
    w = np.asarray(words).reshape(-1)
    n_beats = w.size // k
    if n_beats < 2:
        raise ValueError(f"need at least two beats: {w.size} words, {k} words per beat")
    w = w[: n_beats * k].reshape(n_beats, k)
    shifts = np.arange(word_bits, dtype=np.uint32)
    bits = ((w.astype(np.uint32)[..., None] >> shifts) & 1).astype(np.uint8)    # (beats, k, wb) LSB first
    if packing == "word_contiguous":
        return bits.reshape(n_beats, lanes)
    return np.ascontiguousarray(bits[:, :, ::-1].transpose(0, 2, 1)).reshape(n_beats, lanes)


def random_words(n: int, word_bits: int, seed: int = 0) -> np.ndarray:
    """The random-bit control: ``n`` words of i.i.d. uniform bits."""
    rng = np.random.default_rng(seed)
    dt = np.uint8 if word_bits <= 8 else (np.uint16 if word_bits <= 16 else np.uint32)
    return rng.integers(0, 1 << word_bits, size=n, dtype=np.uint64).astype(dt)


# --------------------------------------------------------------------------------------
# Neighbour sets
# --------------------------------------------------------------------------------------

def neighbour_pairs(lanes: int, topology: str, c_axial: float = 1.0, c_diag: float = 0.0,
                    cols: int = GRID_COLS) -> Tuple[Tuple[np.ndarray, np.ndarray, float], ...]:
    """``((i, j, C), ...)``: index arrays of coupled lane pairs (i < j) and their coupling capacitance.
    line: i, i+1 at ``c_axial``. grid: lane n at (n // cols, n % cols); axial pairs at ``c_axial``, diagonal at
    ``c_diag`` (omitted when 0)."""
    if topology == "line":
        i = np.arange(lanes - 1)
        return ((i, i + 1, float(c_axial)),)
    if topology != "grid":
        raise ValueError(f"topology must be one of {TOPOLOGIES}, got {topology!r}")
    if lanes % cols:
        raise ValueError(f"lanes={lanes} is not a multiple of the grid's {cols} columns")
    rows = lanes // cols
    idx = np.arange(lanes).reshape(rows, cols)
    out = [(idx[:, :-1].ravel(), idx[:, 1:].ravel(), float(c_axial)),      # horizontal
           (idx[:-1, :].ravel(), idx[1:, :].ravel(), float(c_axial))]      # vertical
    if c_diag:
        out += [(idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(), float(c_diag)),
                (idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), float(c_diag))]
    return tuple(out)


# --------------------------------------------------------------------------------------
# Joint switching distribution and Miller factors
# --------------------------------------------------------------------------------------

def _quantile_of_hist(values: np.ndarray, counts: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, c = values[order], counts[order]
    cum = np.cumsum(c)
    return float(v[np.searchsorted(cum, q / 100.0 * cum[-1], side="left")])


def coupling_stats(bits: np.ndarray, pairs: Sequence[Tuple[np.ndarray, np.ndarray, float]],
                   percentile: float = DELAY_PERCENTILE) -> Dict[str, Any]:
    """Joint switching distribution of coupled lane pairs and the Miller factors it gives.

    ``bits``: ``(beats, lanes)`` 0/1 (:func:`lane_bits`); ``pairs``: :func:`neighbour_pairs`. Returns
    ``joint`` (capacitance-weighted fractions of pair-transitions: quiet / one / same / opposite), the
    toggle probability ``activity``, the energy Miller factor ``miller_energy`` (module docstring), and the
    delay Miller factor of victim transitions (``m_D``): its mean, its ``percentile`` over single victim
    transitions, the same percentile of the per-beat worst lane, and the worst observed (``miller_delay_worst``).
    """
    b = np.asarray(bits, dtype=np.int8)
    d = b[1:] - b[:-1]                                    # (transitions, lanes) in {-1, 0, 1}
    n_tr, lanes = d.shape
    tog = d != 0
    joint = {"quiet": 0.0, "one": 0.0, "same": 0.0, "opposite": 0.0}
    num = den = w_tot = 0.0
    s_num = np.zeros((n_tr, lanes), dtype=np.float64)    # sum_j C_ij d_i d_j per victim
    c_sum = np.zeros(lanes, dtype=np.float64)             # sum_j C_ij per lane
    for i, j, c in pairs:
        di, dj = d[:, i], d[:, j]
        prod = di * dj
        one = np.count_nonzero(tog[:, i] ^ tog[:, j])
        same = np.count_nonzero(prod == 1)
        opp = np.count_nonzero(prod == -1)
        quiet = di.size - one - same - opp
        for key, v in (("quiet", quiet), ("one", one), ("same", same), ("opposite", opp)):
            joint[key] += c * v
        w_tot += c * di.size
        num += c * (one + 4.0 * opp)
        den += c * (one + 2.0 * same + 2.0 * opp)
        s_num[:, i] += c * prod                       # i (and j) are distinct within one pair set
        s_num[:, j] += c * prod
        c_sum[i] += c
        c_sum[j] += c
    joint = {k: v / w_tot for k, v in joint.items()}
    m_d = np.where(tog, 1.0 - s_num / np.maximum(c_sum, 1e-300)[None, :], np.nan)   # victim transitions only
    victims = m_d[tog]
    vals, counts = np.unique(np.round(victims, 9), return_counts=True)
    beat_worst = np.nanmax(np.where(tog, m_d, -np.inf), axis=1)
    beat_worst = beat_worst[np.isfinite(beat_worst)]
    bw_vals, bw_counts = np.unique(np.round(beat_worst, 9), return_counts=True)
    return {
        "activity": float(tog.mean()),
        "joint": {k: round(v, 6) for k, v in joint.items()},
        "miller_energy": float(num / den) if den else 1.0,
        "miller_delay_mean": float(victims.mean()) if victims.size else 1.0,
        f"miller_delay_victim_p{percentile:g}": _quantile_of_hist(vals, counts, percentile) if victims.size else 1.0,
        f"miller_delay_beat_p{percentile:g}": _quantile_of_hist(bw_vals, bw_counts, percentile) if beat_worst.size else 1.0,
        "miller_delay_worst": float(victims.max()) if victims.size else 1.0,
        "victim_hist": {f"{v:g}": int(c) for v, c in zip(vals, counts)},
        "transitions": int(n_tr), "lanes": int(lanes),
    }


def stream_coupling(words: np.ndarray, word_bits: int, lanes: int, topology: str, packing: str = "word_contiguous",
                    c_axial: float = 1.0, c_diag: float = 0.0, max_beats: Optional[int] = None) -> Dict[str, Any]:
    """:func:`coupling_stats` of a word stream on a link (``max_beats`` caps the beats used, from the start)."""
    bits = lane_bits(words, word_bits, lanes, packing)
    if max_beats:
        bits = bits[:max_beats]
    return coupling_stats(bits, neighbour_pairs(lanes, topology, c_axial, c_diag))


# --------------------------------------------------------------------------------------
# Bus-Invert on coupled lanes
# --------------------------------------------------------------------------------------

def bus_invert_bits(bits: np.ndarray, word_bits: int) -> np.ndarray:
    """Bus-Invert (Stan & Burleson 1995) per word of a ``word_contiguous`` beat stream: a word is sent inverted
    when more than half its lanes would toggle against what they last carried; its flag lane sits after its
    last bit (``word_bits + 1`` lanes per word). Returns the transmitted ``(beats, lanes * (wb+1)/wb)`` bits."""
    n, lanes = bits.shape
    k = lanes // word_bits
    w = bits.reshape(n, k, word_bits)
    out = np.empty((n, k, word_bits + 1), dtype=np.uint8)
    prev = w[0].copy()
    out[0, :, :word_bits], out[0, :, word_bits] = prev, 0
    for t in range(1, n):
        inv = np.count_nonzero(w[t] != prev, axis=1) > word_bits // 2
        tx = np.where(inv[:, None], 1 - w[t], w[t])
        out[t, :, :word_bits], out[t, :, word_bits] = tx, inv
        prev = tx
    return out.reshape(n, k * (word_bits + 1))


# --------------------------------------------------------------------------------------
# Measurement on real weights
# --------------------------------------------------------------------------------------

def bond_weights(tech: str = "45nm_freepdk45_vtl", pitch_um: float = 4.0) -> Tuple[float, float, str]:
    """(axial, diagonal) coupling capacitance (fF) of a hybrid bond at ``pitch_um`` from the tech's bond model."""
    from silicon.tech import load_tech

    b = load_tech(tech).bond_model("hybrid_bond_3d").parasitics(pitch_um)
    return float(b.c_coup_axial_ff), float(b.c_coup_diag_ff), f"{tech} hybrid_bond_3d at {pitch_um} um pitch"


def _cells(words: np.ndarray, wb: int, links: Iterable[str], grid_c: Tuple[float, float],
           max_beats: int, bus_invert: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ln in links:
        lanes, topo = la.LINK_LANES[ln], LINK_TOPOLOGY[ln]
        ca, cd = (grid_c if topo == "grid" else (1.0, 0.0))
        rec = {}
        for pk in PACKINGS:
            bits = lane_bits(words, wb, lanes, pk)[:max_beats]
            rec[pk] = _slim(coupling_stats(bits, neighbour_pairs(lanes, topo, ca, cd)))
            if bus_invert and pk == "word_contiguous":
                tx = bus_invert_bits(bits, wb)
                rec["bus_invert"] = _slim(coupling_stats(tx, neighbour_pairs(tx.shape[1], topo, ca, cd)
                                                         if topo == "line" else _bi_grid_pairs(tx.shape[1], ca, cd)))
        out[ln] = rec
    return out


def _bi_grid_pairs(lanes: int, ca: float, cd: float):
    cols = next(c for c in range(GRID_COLS + 8, 0, -1) if lanes % c == 0 and c <= 80)
    return neighbour_pairs(lanes, "grid", ca, cd, cols=cols)


def _slim(s: Mapping[str, Any]) -> Dict[str, Any]:
    keep = {k: v for k, v in s.items() if k != "victim_hist"}
    keep["victim_hist"] = s["victim_hist"] if len(s["victim_hist"]) <= 12 else None
    return keep


def measure_weights(path: str, fmts: Sequence[str] = ("int8", "fp8_e4m3", "bf16"), layer_every: int = 9,
                    block_every: int = 9, max_beats: int = 256, links: Sequence[str] = tuple(la.LINK_LANES),
                    log: Any = print) -> Dict[str, Any]:
    """Coupling statistics of real weights (the link_activity weight streams) and their random-bit controls:
    every projection of every ``layer_every``-th layer and the LM head, the first ``max_beats`` beats of each
    tensor's slab; mxfp8/nvfp4 (row-major, in-band scales) every ``block_every``-th layer."""
    from workloads.weight_stats import _safetensors_header

    ckpt = Path(path)
    header, base = _safetensors_header(ckpt)
    n_layers = 1 + max(int(k.split(".")[2]) for k in header if k.startswith("model.layers."))
    items = [(li, f"model.layers.{li}.{suf}.weight", role) for li in range(0, n_layers, layer_every)
             for suf, role in la.ROLES.items()]
    head = "lm_head.weight" if "lm_head.weight" in header else "model.embed_tokens.weight"
    items.append((-1, head, "lm_head"))
    grid_c = bond_weights()[:2]
    out = []
    for li, key, role in items:
        w = la._slab(ckpt, key, header, base)
        rec: Dict[str, Any] = {"layer": li, "key": key, "role": role, "fmt": {}}
        for fmt in fmts:
            wb = la.WORD_BITS[fmt]
            s = la.weight_stream(la.encode_words(w, fmt), "ws_tile")
            rec["fmt"][fmt] = _cells(s, wb, links, grid_c, max_beats, bus_invert=li == 0)
        if li >= 0 and li % block_every == 0:
            w32 = np.asarray(w, dtype=np.float32)
            for bf in ("mxfp8", "nvfp4"):
                rec["fmt"][bf] = _cells(la.block_format_words(w32, bf), la.WORD_BITS[bf], links, grid_c, max_beats,
                                        bus_invert=False)
        out.append(rec)
        log(f"  {key}: " + " ".join(f"{f}={rec['fmt'][f]['sram_bus_2d']['word_contiguous']['miller_energy']:.3f}"
                                    for f in rec["fmt"]))
    controls = {}
    for fmt in ("int8", "fp8_e4m3", "bf16", "mxfp8", "nvfp4"):
        wb = la.WORD_BITS[fmt]
        n = max(la.LINK_LANES.values()) // wb * (max_beats + 1)
        controls[fmt] = _cells(random_words(n, wb, seed=wb), wb, links, grid_c, max_beats, bus_invert=True)
    return {"tensors": out, "random_control": controls,
            "_setup": {"checkpoint": str(ckpt.name), "layer_every": layer_every, "block_every": block_every,
                       "max_beats": max_beats, "grid_cols": GRID_COLS, "grid_coupling_ff": list(grid_c),
                       "grid_source": bond_weights()[2], "percentile": DELAY_PERCENTILE}}


# --------------------------------------------------------------------------------------
# Summary and publication
# --------------------------------------------------------------------------------------

METRICS = ("activity", "miller_energy", "miller_delay_mean", f"miller_delay_beat_p{DELAY_PERCENTILE:g}",
           f"miller_delay_victim_p{DELAY_PERCENTILE:g}", "miller_delay_worst")


def _agg(cells: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for m in METRICS:
        vals = [c[m] for c in cells]
        out[m] = (round(float(np.mean(vals)), 4) if m in ("activity", "miller_energy", "miller_delay_mean")
                  else round(float(np.max(vals)), 4))
    out["miller_energy_range"] = [round(float(min(c["miller_energy"] for c in cells)), 4),
                                  round(float(max(c["miller_energy"] for c in cells)), 4)]
    out["joint"] = {k: round(float(np.mean([c["joint"][k] for c in cells])), 5) for k in cells[0]["joint"]}
    return out


# --------------------------------------------------------------------------------------
# KV-cache and activation streams of a real forward pass
# --------------------------------------------------------------------------------------

RUNTIME_PATH = REPO / "data" / "derivations" / "link_coupling_runtime.json"
RUNTIME_FMTS = ("int8", "fp8_e4m3", "bf16", "mxfp8", "nvfp4")
BLOCK_FMTS = ("mxfp8", "nvfp4")
CELL_KEYS = METRICS + ("joint", "transitions", "lanes")


def _compact(cells: Mapping[str, Any]) -> Dict[str, Any]:
    """Toggle statistics only (no victim histogram, rounded) of one ``_cells`` result."""
    def one(c):
        return {k: (round(c[k], 6) if isinstance(c[k], float) else c[k]) for k in CELL_KEYS}
    return {ln: {pk: one(c) for pk, c in rec.items()} for ln, rec in cells.items()}


def stream_words(rows: Sequence[np.ndarray], fmt: str) -> np.ndarray:
    """Words of arrays whose last axis is the scaling row (per token, per (head, token)), in the given order.
    Scalar formats scale per row; mxfp8 / nvfp4 put their block scales in band along that axis."""
    if fmt in BLOCK_FMTS:
        return np.concatenate([la.block_format_words(np.asarray(r, dtype=np.float32), fmt) for r in rows])
    return np.concatenate([la.encode_words(r, fmt).reshape(-1) for r in rows])


def runtime_records(A: Mapping[str, np.ndarray], kv: Sequence[Tuple[np.ndarray, np.ndarray]], n_layers: int,
                    fmts: Sequence[str] = RUNTIME_FMTS, layer_every: int = 9, n_tok: int = 4, max_beats: int = 256,
                    links: Sequence[str] = tuple(la.LINK_LANES), grid_c: Optional[Tuple[float, float]] = None,
                    log: Any = print) -> Dict[str, Any]:
    """Coupling statistics of one text's captured tensors: ``A["<layer>.<name>"]`` ``[tokens, d]`` for the
    link_activity names (:data:`link_activity.ACT_SEQ`) and per layer ``(K, V)`` ``[kv_heads, tokens, head_dim]``.
    KV: every ``layer_every``-th layer's cache read in a decode step (head-major, K then V). Activations:
    ``n_tok`` tokens after the first quarter (attention-sink rows), each token's tensors in execution order
    over all layers (:func:`link_activity.decode_activation_stream`)."""
    grid_c = grid_c or bond_weights()[:2]
    shown = "sram_bus_2d" if "sram_bus_2d" in links else links[0]
    T = A["0.attn_in"].shape[0]
    toks = list(range(T // 4, T, max(1, (T - T // 4) // n_tok)))[:n_tok]
    out: Dict[str, Any] = {"kv_cache": [], "activation": []}
    for li in range(0, n_layers, layer_every):
        k, v = kv[li]
        rec = {"layer": li, "fmt": {}}
        for fmt in fmts:
            rows = [k.reshape(-1, k.shape[-1]), v.reshape(-1, v.shape[-1])]
            rec["fmt"][fmt] = _compact(_cells(stream_words(rows, fmt), la.WORD_BITS[fmt], links, grid_c,
                                              max_beats, bus_invert=False))
        out["kv_cache"].append(rec)
        log(f"    kv layer {li}: " + " ".join(f"{f}={rec['fmt'][f][shown]['word_contiguous']['miller_energy']:.3f}"
                                            for f in fmts))
    for t in toks:
        rec = {"token": t, "fmt": {}}
        rows = [A[f"{li}.{n}"][t] for li in range(n_layers) for n in la.ACT_SEQ]
        for fmt in fmts:
            rec["fmt"][fmt] = _compact(_cells(stream_words(rows, fmt), la.WORD_BITS[fmt], links, grid_c,
                                              max_beats, bus_invert=False))
        out["activation"].append(rec)
        log(f"    activation token {t}: " + " ".join(
            f"{f}={rec['fmt'][f][shown]['word_contiguous']['miller_energy']:.3f}" for f in fmts))
    return out


def runtime_controls(fmts: Sequence[str] = RUNTIME_FMTS, max_beats: int = 256,
                     links: Sequence[str] = tuple(la.LINK_LANES), grid_c: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """Random-bit control (i.i.d. uniform bits) of the same lanes and beats, per format."""
    grid_c = grid_c or bond_weights()[:2]
    out = {}
    for fmt in fmts:
        wb = la.WORD_BITS[fmt]
        n = max(la.LINK_LANES[ln] for ln in links) // wb * (max_beats + 1)
        out[fmt] = _compact(_cells(random_words(n, wb, seed=100 + wb), wb, links, grid_c, max_beats, bus_invert=False))
    return out


def measure_runtime(arrays_dir: str, layer_every: int = 9, n_tok: int = 4, max_beats: int = 256,
                    log: Any = print) -> Dict[str, Any]:
    """KV-cache and activation coupling statistics of the link_activity texts (prose and code) through the
    pinned Qwen3-0.6B (arrays from :func:`link_coupling_capture.capture_texts`), with their random-bit controls and provenance."""
    ad = Path(arrays_dir)
    meta = json.loads((ad / "meta.json").read_text())
    texts = la.load_text(0)["passages"]
    n_layers = meta["n_layers"]
    recs: Dict[str, Any] = {"kv_cache": [], "activation": []}
    for name in ("prose", "code"):
        log(f"text {name}")
        with np.load(ad / f"{name}.npz") as z:
            A = {f"{li}.{n}": z[f"{li}.{n}"] for li in range(n_layers) for n in la.ACT_SEQ}
            kv = [(z[f"{li}.K"], z[f"{li}.V"]) for li in range(n_layers)]
        r = runtime_records(A, kv, n_layers, layer_every=layer_every, n_tok=n_tok, max_beats=max_beats, log=log)
        for cls in recs:
            recs[cls] += [{"text": name, **x} for x in r[cls]]
        del A, kv
    controls = runtime_controls(max_beats=max_beats)
    prov = json.loads(la.RAW_PATH.read_text())["_provenance"]["Qwen/Qwen3-0.6B"]
    return {
        "kind": "noblewoods.derivations.link_coupling/runtime-1",
        "what": "toggle and coupling statistics (no tensors) of KV-cache reads and decode activations of a "
                "prefill forward pass; formats, lane widths and word_contiguous / bit_plane packings as the weights",
        "kv_cache": {"streams": recs["kv_cache"], "random_control": controls},
        "activation": {"streams": recs["activation"], "random_control": controls},
        "_setup": {"formats": list(RUNTIME_FMTS), "layer_every": layer_every, "tokens_per_text": meta["tokens"],
                   "activation_tokens_per_text": n_tok, "max_beats": max_beats, "grid_cols": GRID_COLS,
                   "grid_coupling_ff": list(bond_weights()[:2]), "grid_source": bond_weights()[2],
                   "percentile": DELAY_PERCENTILE, "kv_order": "head_major (K then V, [kv_head, token, head_dim])",
                   "activation_order": "one token's " + ", ".join(la.ACT_SEQ) + " per layer, layer after layer",
                   "scaling": "int8 / fp8_e4m3 per row of the last axis (per token, per (head, token)); "
                              "mxfp8 / nvfp4 block scales in band along it"},
        "_provenance": {"model": "Qwen/Qwen3-0.6B", "checkpoint": prov["checkpoint"],
                        "checkpoint_sha256": prov["checkpoint_sha256"], "config_revision": prov["config_revision"],
                        "config_sha256": meta["config_sha256"], "tokenizer_sha256": meta["tokenizer_sha256"],
                        "texts": "data/derivations/link_activity_text.json (prose, code)",
                        "text_sha256": {k: texts[k]["text_sha256"] for k in ("prose", "code")},
                        "forward": "CPU, bf16 weights and activations, eager attention, one prefill pass per text",
                        **{k: meta[k] for k in meta if k not in ("tokens", "n_layers") and not k.endswith("_sha256")},
                        "code": "noblewoods/derivations/link_coupling_capture.py (capture_texts), "
                                "noblewoods/derivations/link_coupling.py (measure_runtime)",
                        "date": time.strftime("%Y-%m-%d")},
    }

def _classes(raw: Mapping[str, Any], runtime: Optional[Mapping[str, Any]]):
    yield "weight", raw["weights"]["tensors"], raw["weights"]["random_control"]
    for cls in ("kv_cache", "activation"):
        if runtime and cls in runtime:
            yield cls, runtime[cls]["streams"], runtime[cls]["random_control"]


def summarize(raw: Mapping[str, Any], runtime: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Per stream class (weight; kv_cache and activation from ``runtime``), format, topology and packing: mean
    energy Miller factor (the evaluator's value), the delay factors (worst over streams), the random-bit
    control and the difference."""
    by: Dict[str, Any] = {}
    for cls, recs, control in _classes(raw, runtime):
        fmts = sorted({f for r in recs for f in r["fmt"]})
        for fmt in fmts:
            per = {}
            for topo in TOPOLOGIES:
                links = [ln for ln in la.LINK_LANES if LINK_TOPOLOGY[ln] == topo]
                for pk in PACKINGS + ("bus_invert",):
                    cells = [r["fmt"][fmt][ln][pk] for r in recs if fmt in r["fmt"] for ln in links
                             if pk in r["fmt"][fmt].get(ln, ())]
                    ctrl = [control[fmt][ln][pk] for ln in links if pk in control[fmt].get(ln, ())]
                    if not cells:
                        continue
                    a, c = _agg(cells), _agg(ctrl)
                    per[f"{topo}/{pk}"] = {"real": a, "random_control": c,
                                           "miller_energy_real_minus_random": round(a["miller_energy"] - c["miller_energy"], 4)}
            by.setdefault(cls, {})[fmt] = per
    return by


def publish(raw: Mapping[str, Any], runtime: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    summ = summarize(raw, runtime)
    table = {cls: {fmt: {topo: per[f"{topo}/word_contiguous"]["real"]["miller_energy"]
                         for topo in TOPOLOGIES if f"{topo}/word_contiguous" in per}
                   for fmt, per in fmts.items()} for cls, fmts in summ.items()}
    return {
        "kind": "noblewoods.derivations.link_coupling/1",
        "constant": "silicon/presets/*.yaml link_defaults.miller = 1.0 (quiet or uncorrelated neighbours)",
        "derivation": "docs/derivations/link_coupling.md",
        "definition": {
            "miller_energy": "E[(d_i-d_j)^2] / E[d_i^2+d_j^2] over coupled lane pairs, capacitance-weighted "
                             "(= (P_one + 4 P_opp) / (P_one + 2 P_same + 2 P_opp)); 1 for independent random bits",
            "miller_delay": "per victim transition sum_j C_ij (1 - d_i d_j) / sum_j C_ij; worst = max over every "
                            f"victim transition measured; beat_p{DELAY_PERCENTILE:g} = that percentile of the "
                            "per-beat worst lane (what a synchronous link closes timing on)",
        },
        "links": {ln: {"lanes": la.LINK_LANES[ln], "topology": LINK_TOPOLOGY[ln]} for ln in la.LINK_LANES},
        "setup": raw["weights"]["_setup"],
        "runtime_setup": dict(runtime["_setup"], provenance=runtime["_provenance"]) if runtime else None,
        "delay": {cls: {fmt: {topo: {k: per[f"{topo}/word_contiguous"]["real"][k] for k in METRICS[2:]}
                               for topo in TOPOLOGIES if f"{topo}/word_contiguous" in per}
                         for fmt, per in fmts.items()} for cls, fmts in summ.items()},
        "evaluator": {"by_class_fmt_topology": table,
                      "packing": "word_contiguous (the link_activity packing, so the pair is consistent with "
                                 "the evaluator's measured activity)"},
        "detail": summ,
        "spice_check": json.loads(SPICE_PATH.read_text()) if SPICE_PATH.exists() else None,
        "provenance": {"code": "noblewoods/derivations/link_coupling.py", "streams": "noblewoods/derivations/link_activity.py",
                       "raw": str(RAW_PATH.relative_to(REPO)),
                       "runtime": str(RUNTIME_PATH.relative_to(REPO)) if runtime else None,
                       "date": time.strftime("%Y-%m-%d")},
    }


def table_from_json(path: Path = JSON_PATH) -> Dict[str, Dict[str, Dict[str, float]]]:
    """``{class: {fmt: {topology: miller_energy}}}`` from the published JSON."""
    d = json.loads(Path(path).read_text())
    return {cls: {fmt: {t: float(v) for t, v in per.items()} for fmt, per in fmts.items()}
            for cls, fmts in d["evaluator"]["by_class_fmt_topology"].items()}


def miller_map(wl: Any, table: Optional[Mapping[str, Mapping[str, Mapping[str, float]]]] = None) -> Dict[str, Dict[str, float]]:
    """The evaluator's ``link_miller`` for workload ``wl``: ``{tensor name: {topology: energy Miller factor}}``
    from the class of stream the tensor is (weight, kv_cache, activation) and its format, so each link is
    charged at the factor of the data it carries. Tensors whose class and format were not measured are left
    out (charged at the link's own Miller factor)."""
    table = table if table is not None else table_from_json()
    out: Dict[str, Dict[str, float]] = {}
    for op in wl.ops:
        for a in op.accesses:
            t = a.tensor
            v = table.get(t.cls, {}).get(t.fmt)
            if v:
                out[t.name] = dict(v)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("measure", "capture", "runtime", "spice", "publish"))
    ap.add_argument("--checkpoint", help="Qwen3-0.6B model.safetensors (link_activity's pinned revision)")
    ap.add_argument("--model-dir", help="capture: directory of that revision (config, tokenizer, safetensors)")
    ap.add_argument("--arrays", help="capture / runtime: working directory of the captured arrays")
    ap.add_argument("--max-beats", type=int, default=256)
    ap.add_argument("--layer-every", type=int, default=9)
    args = ap.parse_args(argv)
    if args.stage == "measure":
        raw = json.loads(RAW_PATH.read_text()) if RAW_PATH.exists() else {}
        raw["weights"] = measure_weights(args.checkpoint, max_beats=args.max_beats,
                                         layer_every=args.layer_every, block_every=args.layer_every)
        RAW_PATH.write_text(json.dumps(raw))
    if args.stage == "capture":
        from noblewoods.derivations.link_coupling_capture import capture_texts

        capture_texts(args.model_dir, args.arrays)
        return
    if args.stage == "runtime":
        RUNTIME_PATH.write_text(json.dumps(measure_runtime(args.arrays, max_beats=args.max_beats,
                                                           layer_every=args.layer_every), separators=(",", ":")))
    if args.stage == "spice":
        SPICE_PATH.write_text(json.dumps(run_spice_checks(args.checkpoint), indent=1))
        return
    raw = json.loads(RAW_PATH.read_text())
    pub = publish(raw, json.loads(RUNTIME_PATH.read_text()) if RUNTIME_PATH.exists() else None)
    JSON_PATH.write_text(json.dumps(pub, indent=1))
    print(json.dumps(pub["evaluator"], indent=1))


# --------------------------------------------------------------------------------------
# ngspice check: a coupled bus driven by recorded bit streams
# --------------------------------------------------------------------------------------

SPICE_SEGMENTS = 10            # pi sections per wire (numerical)


def _bus_netlist(tech: Any, bits: np.ndarray, mode: str, *, length_um: float, drive: float, t_bit_ps: float,
                 t_edge_ps: float, t_tail_ps: float, vdd: float, layer: str) -> str:
    """Netlist of ``bits.shape[1]`` parallel ``layer`` wires, each driven by an inverter of ``drive`` x the unit
    inverter from an ideal PWL gate signal (the inverted bit, so the wire carries the bit), loaded by a unit inverter
    on a separate supply. ``mode``: "coupled" (C_c between adjacent wires), "grounded" (each wire's C_c to its
    neighbours tied to ground instead: the quiet-neighbour model, Miller 1) or "none" (no C_c). The drivers' supply
    energy over the whole stream is measured."""
    lay = tech.layer(layer)
    card, u = tech.card, tech.unit_inv
    n_beats, n = bits.shape
    seg = SPICE_SEGMENTS
    r = lay.r_ohm_per_um * length_um / seg
    cg = lay.c_gnd_ff_per_um * length_um / seg
    cc = lay.c_coup_each_ff_per_um * length_um / seg
    lines = [f"* coupled bus check ({mode})", f".include {card.path}"] + [f".include {p}" for p in card.extra_paths]
    lines += [f"vdd vdd 0 {vdd}", f"vrx vrx 0 {vdd}"]
    t_end = n_beats * t_bit_ps + t_tail_ps
    for w in range(n):
        pts, prev = [f"0 {vdd * (1 - bits[0, w])}"], bits[0, w]
        for t in range(1, n_beats):
            if bits[t, w] != prev:
                t0 = t * t_bit_ps
                pts += [f"{t0}p {vdd * (1 - prev)}", f"{t0 + t_edge_ps}p {vdd * (1 - bits[t, w])}"]
                prev = bits[t, w]
        lines.append(f"vin{w} in{w} 0 pwl({' '.join(pts)})")
        lines.append(f"mp{w} w{w}_0 in{w} vdd vdd {card.pmos} w={u.wp_um * drive}u l={u.l_um}u")
        lines.append(f"mn{w} w{w}_0 in{w} 0 0 {card.nmos} w={u.wn_um * drive}u l={u.l_um}u")
        for s in range(seg):
            a, b = f"w{w}_{s}", f"w{w}_{s + 1}"
            lines.append(f"r{w}_{s} {a} {b} {r}")
            lines.append(f"cga{w}_{s} {a} 0 {cg / 2}f")
            lines.append(f"cgb{w}_{s} {b} 0 {cg / 2}f")
            for side, nb in (("l", w - 1), ("r", w + 1)):
                if 0 <= nb < n:
                    if mode == "grounded":
                        lines.append(f"cq{side}{w}_{s}a {a} 0 {cc / 2}f")
                        lines.append(f"cq{side}{w}_{s}b {b} 0 {cc / 2}f")
                    elif mode == "coupled" and nb > w:
                        lines.append(f"cc{w}_{s}a {a} w{nb}_{s} {cc / 2}f")
                        lines.append(f"cc{w}_{s}b {b} w{nb}_{s + 1} {cc / 2}f")
        lines.append(f"mpr{w} o{w} w{w}_{seg} vrx vrx {card.pmos} w={u.wp_um}u l={u.l_um}u")
        lines.append(f"mnr{w} o{w} w{w}_{seg} 0 0 {card.nmos} w={u.wn_um}u l={u.l_um}u")
    step = max(0.5, t_edge_ps / 10.0)
    lines += [f".tran {step}p {t_end}p", f".measure tran qdd integ i(vdd) from=0 to={t_end}p", ".end"]
    return "\n".join(lines) + "\n"


def _run_ngspice(netlist: str, workdir: Path) -> float:
    import re
    import subprocess

    f = workdir / "bus.cir"
    f.write_text(netlist)
    p = subprocess.run(["ngspice", "-b", str(f)], capture_output=True, text=True, cwd=workdir)
    m = re.search(r"^qdd\s*=\s*([-+0-9.eE]+)", p.stdout, re.M)
    if not m:
        raise RuntimeError(f"ngspice gave no measurement:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return -float(m.group(1))                 # charge drawn from vdd (C)


def ngspice_version() -> str:
    import subprocess

    out = subprocess.run(["ngspice", "-v"], capture_output=True, text=True).stdout
    return next((ln.strip("* ").strip() for ln in out.splitlines() if "ngspice" in ln.lower()), out.strip())


def spice_bus_check(bits: np.ndarray, *, tech: str = "45nm_freepdk45_vtl", layer: Optional[str] = None,
                    length_um: float = 1000.0, drive: float = 8.0, t_bit_ps: float = 1000.0, t_edge_ps: float = 30.0,
                    t_tail_ps: float = 1000.0, workdir: Optional[Path] = None) -> Dict[str, Any]:
    """SPICE coupling energy of a 3-to-5-wire bus driven by ``bits`` (``(beats, wires)``) against the derivation.

    Three simulations of the same stimulus: coupled, quiet-neighbour (C_c to ground) and no C_c. The coupling
    energy is V(Q_coupled - Q_none) and the quiet-neighbour model's V(Q_grounded - Q_none); their ratio is the energy
    Miller factor SPICE gives, compared with :func:`coupling_stats` on the same bits (nothing is fitted). The
    absolute coupling energy is compared with C_c V^2/2 sum_pairs (d_i - d_j)^2."""
    import tempfile

    from silicon.tech import load_tech

    t = load_tech(tech)
    layer = layer or t.roles["semi_global"]
    vdd = t.vdd_nom
    b = np.asarray(bits, dtype=np.uint8)
    kw = dict(length_um=length_um, drive=drive, t_bit_ps=t_bit_ps, t_edge_ps=t_edge_ps, t_tail_ps=t_tail_ps,
              vdd=vdd, layer=layer)
    with tempfile.TemporaryDirectory(dir=workdir) as td:
        q = {mode: _run_ngspice(_bus_netlist(t, b, mode, **kw), Path(td)) for mode in ("coupled", "grounded", "none")}
    e_coup = vdd * (q["coupled"] - q["none"])
    e_quiet = vdd * (q["grounded"] - q["none"])
    st = coupling_stats(b, neighbour_pairs(b.shape[1], "line"))
    d = np.diff(b.astype(np.int8), axis=0)
    cc_f = t.layer(layer).c_coup_each_ff_per_um * length_um * 1e-15
    e_pred = 0.5 * cc_f * vdd ** 2 * float(sum(np.sum((d[:, i] - d[:, i + 1]) ** 2) for i in range(b.shape[1] - 1)))
    return {"miller_energy_spice": e_coup / e_quiet if e_quiet else float("nan"),
            "miller_energy_derived": st["miller_energy"],
            "e_coupling_spice_pj": e_coup * 1e12, "e_coupling_derived_pj": e_pred * 1e12,
            "e_quiet_model_spice_pj": e_quiet * 1e12,
            "setup": {"tech": tech, "layer": layer, "length_um": length_um, "drive_x_unit": drive, "wires": int(b.shape[1]),
                      "beats": int(b.shape[0]), "t_bit_ps": t_bit_ps, "t_edge_ps": t_edge_ps, "t_tail_ps": t_tail_ps,
                      "vdd": vdd, "segments": SPICE_SEGMENTS,
                      "window": "supply charge integrated from t=0 to the end of the last bit + tail (no strobe)"}}


SPICE_KEY = "model.layers.0.self_attn.q_proj.weight"
SPICE_LANES = (5, 6, 7)          # bits 5-7 of the first int8 word on a word_contiguous hbm_phy beat
SPICE_BEATS = 200
SPICE_VARIANTS = {"base": {}, "t_bit_2000ps": {"t_bit_ps": 2000.0}, "t_edge_60ps": {"t_edge_ps": 60.0},
                  "tail_3000ps": {"t_tail_ps": 3000.0}}


def run_spice_checks(checkpoint: str) -> Dict[str, Any]:
    """The 3-wire check on recorded Qwen3-0.6B int8 weight bits and on a random-bit control, at the base stimulus
    and with the bit period, input edge and integration tail each varied."""
    from workloads.weight_stats import _safetensors_header

    ckpt = Path(checkpoint)
    header, base = _safetensors_header(ckpt)
    w = la._slab(ckpt, SPICE_KEY, header, base)
    s = la.weight_stream(la.encode_words(w, "int8"), "ws_tile")
    real = lane_bits(s, 8, la.LINK_LANES["hbm_phy"])[:SPICE_BEATS, list(SPICE_LANES)]
    ctrl = np.random.default_rng(3).integers(0, 2, size=real.shape).astype(np.uint8)
    out: Dict[str, Any] = {"simulator": ngspice_version(),
                           "stimulus": {"real": f"Qwen3-0.6B {SPICE_KEY} int8 ws_tile, hbm_phy (1024 lanes) "
                                                f"word_contiguous lanes {list(SPICE_LANES)}, first {SPICE_BEATS} beats",
                                        "random_control": "i.i.d. uniform bits, numpy default_rng(3)"},
                           "bits": {"real": ["".join(map(str, r)) for r in real.T.tolist()],
                                    "random_control": ["".join(map(str, r)) for r in ctrl.T.tolist()]}}
    for name, bits in (("real", real), ("random_control", ctrl)):
        out[name] = {v: spice_bus_check(bits, **kw) for v, kw in SPICE_VARIANTS.items()}
    return out


if __name__ == "__main__":
    main()
