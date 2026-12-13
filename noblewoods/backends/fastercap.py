"""FasterCap backend: field-solved capacitance of hybrid bonds, microbumps and RDL lines.

Noble Woods owns the interconnect/packaging physics; this module supplies the
*capacitance* half of it from a boundary-element field solver instead of fitted
constants. It does three things:

1. Builds solver geometries from explicit, required parameters (no defaults that
   hold literature values): 5x5 arrays of vertical links (Cu-Cu hybrid bonds,
   microbumps) with their landing vias/pads, optional ground planes and layered
   dielectrics, and 2D cross-sections of parallel RDL lines.
2. Runs FasterCap 6.0.7 (FastFieldSolvers, LGPL, built by
   the configured FasterCap installation) on them and parses the Maxwell
   capacitance matrix.  If the binary is missing it raises
   :class:`FasterCapNotInstalled`; it never substitutes a number.
3. Serves the pre-computed tables in ``data/fastercap/*.json`` (each carries its
   provenance) through :func:`bond_capacitance`, :func:`microbump_capacitance`
   and :func:`rdl_capacitance_per_mm`, interpolating only *inside* the swept grid
   and saying so (``interpolated: True``).  Outside the grid they raise; call
   :func:`run_vertical_array` / :func:`run_rdl` to solve the exact geometry.

Conventions
-----------
* Geometry coordinates are written in micrometres.  FasterCap treats coordinates
  as metres, and 3D capacitance scales linearly with size, so a 3D result is
  multiplied by ``1e-6`` (unit conversion).  2D results are per unit length and
  scale-free.
* Maxwell matrix sign convention: ``C[i][i] > 0`` is the total capacitance of
  conductor *i* with every other conductor grounded; ``-C[i][j]`` is the coupling
  (mutual) capacitance between *i* and *j*; ``sum_j C[i][j]`` is the capacitance
  from *i* to infinity (the far field the model did not terminate).
* "Ground" in a summary = explicit ground conductors (planes standing for the
  nearest solid metal) plus the far field.  Neighbouring links are reported
  separately, by ring, because whether they are quiet, switching or tied to a
  supply is a property of the signal assignment, not of the geometry.

Everything numeric in this file is a physical constant, a unit conversion, a
solver setting,
or comes from the caller.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import itertools
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from typing import Any, Dict, List, Optional, Sequence, Tuple

from noblewoods._resources import resource_path

# ----------------------------------------------------------------------------------
# Constants: physical constants and unit conversions only.
# ----------------------------------------------------------------------------------
EPS0_F_PER_M = 8.8541878128e-12   # vacuum permittivity, CODATA 2018 recommended value
UM = 1e-6                          # metres per micrometre (geometry is written in um)
F_TO_FF = 1e15                     # femtofarads per farad
F_PER_M_TO_FF_PER_MM = 1e12        # (1 F/m) = 1e15 fF / 1e3 mm

# Labels in the convention of noblewoods.backends (name / validation / model). This module is not
# one of the evaluator's cost slots: it supplies link parasitics to the silicon layer
# (silicon/links.py characterize_link for hybrid_bond_3d / microbump_3d / interposer_25d links).
NAME = "fastercap"
VALIDATION = "validated"   # analytic limits, FastCap2 cross-check, published values: check the characterized capacitance tables
MODEL = ("FasterCap 6.0.7 boundary-element capacitance of 5x5 vertical-link arrays (hybrid bonds, "
         "microbumps) and 2D RDL cross-sections, tabulated with provenance")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = resource_path("data", "fastercap")
DEFAULT_PREFIX = REPO_ROOT / "third_party" / "fastercap" / "_install"

Point3 = Tuple[float, float, float]
Point2 = Tuple[float, float]


class FasterCapNotInstalled(RuntimeError):
    """FasterCap (or FastCap2) is unavailable. Set the backend executable path."""


class FasterCapRunError(RuntimeError):
    """The solver ran but failed or produced output we could not parse."""


class OutsideTable(ValueError):
    """A table lookup was asked for a point outside the swept grid (no extrapolation)."""


# ----------------------------------------------------------------------------------
# Locating the solvers
# ----------------------------------------------------------------------------------

def _find_exe(env_var: str, name: str) -> str:
    cand = os.environ.get(env_var)
    if cand:
        if not (os.path.isfile(cand) and os.access(cand, os.X_OK)):
            raise FasterCapNotInstalled(f"${env_var}={cand!r} is not an executable file")
        return cand
    local = DEFAULT_PREFIX / "bin" / name
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    raise FasterCapNotInstalled(
        f"{name} not found (looked at ${env_var}, {local}, $PATH); "
        f"install the compatible solver and configure its executable path")


def find_fastercap() -> str:
    return _find_exe("NOBLEWOODS_FASTERCAP", "FasterCap")


def find_fastcap2() -> str:
    return _find_exe("NOBLEWOODS_FASTCAP2", "fastcap")


def is_installed() -> bool:
    try:
        find_fastercap()
        return True
    except FasterCapNotInstalled:
        return False


def solver_info(exe: Optional[str] = None) -> Dict[str, Any]:
    """Version string of the binary plus the pinned commits recorded at build time."""
    exe = exe or find_fastercap()
    out = subprocess.run([exe, "-bv"], capture_output=True, text=True, timeout=60)
    m = re.search(r"FasterCap version\s+(\S+)", out.stdout + out.stderr)
    info: Dict[str, Any] = {"tool": "FasterCap", "binary": exe,
                            "version": m.group(1) if m else "unknown"}
    build = Path(exe).resolve().parent.parent / "BUILD_INFO.json"
    if build.is_file():
        info["build"] = json.loads(build.read_text())
    return info


# ----------------------------------------------------------------------------------
# Geometry containers and FasterCap writers
# ----------------------------------------------------------------------------------

def _fmt(v: float) -> str:
    return f"{v:.9g}"


@dataclass
class Geometry3D:
    """Conductor panels grouped by the permittivity of the medium they face, plus
    dielectric-interface panels. Coordinates in micrometres."""
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    conductor_panels: Dict[float, List[Tuple[str, Tuple[Point3, ...]]]] = field(default_factory=dict)
    # (vertices, eps_out, eps_in, reference point lying on the eps_out side)
    dielectric_panels: List[Tuple[Tuple[Point3, ...], float, float, Point3]] = field(default_factory=list)
    unit_m: float = UM
    dim: int = 3

    def add(self, cond: str, verts: Sequence[Point3], eps: float) -> None:
        if len(verts) not in (3, 4):
            raise ValueError("panels are triangles or quadrilaterals")
        self.conductor_panels.setdefault(float(eps), []).append((cond, tuple(verts)))

    def add_dielectric(self, verts: Sequence[Point3], eps_out: float, eps_in: float, ref: Point3) -> None:
        self.dielectric_panels.append((tuple(verts), float(eps_out), float(eps_in), tuple(ref)))

    def conductors(self) -> List[str]:
        seen: Dict[str, None] = {}
        for plist in self.conductor_panels.values():
            for c, _ in plist:
                seen.setdefault(c, None)
        return list(seen)

    def n_panels(self) -> Tuple[int, int]:
        return (sum(len(v) for v in self.conductor_panels.values()), len(self.dielectric_panels))

    def to_fastercap(self) -> str:
        """Single-file FasterCap input ('File ... End' sections)."""
        lines = [f"* noblewoods.backends.fastercap geometry: {self.name} (coordinates in um)"]
        groups = sorted(self.conductor_panels)
        for k, eps in enumerate(groups):
            plus = " +" if k < len(groups) - 1 else ""
            lines.append(f"C cond_{k} {_fmt(eps)} 0 0 0{plus}")
        dgroups: Dict[Tuple[float, float], List[Tuple[Tuple[Point3, ...], Point3]]] = {}
        for verts, eo, ei, ref in self.dielectric_panels:
            dgroups.setdefault((eo, ei), []).append((verts, ref))
        dkeys = sorted(dgroups)
        for k, (eo, ei) in enumerate(dkeys):
            # per-panel reference points are given on each Q/T line; the D-line point is unused
            lines.append(f"D diel_{k} {_fmt(eo)} {_fmt(ei)} 0 0 0 0 0 0")
        lines.append("End")
        for k, eps in enumerate(groups):
            lines.append(f"File cond_{k}")
            for cond, verts in self.conductor_panels[eps]:
                tag = "Q" if len(verts) == 4 else "T"
                lines.append(f"{tag} {cond} " + "  ".join(" ".join(_fmt(c) for c in v) for v in verts))
            lines.append("End")
        for k, key in enumerate(dkeys):
            lines.append(f"File diel_{k}")
            for verts, ref in dgroups[key]:
                tag = "Q" if len(verts) == 4 else "T"
                lines.append(f"{tag} d " + "  ".join(" ".join(_fmt(c) for c in v) for v in verts)
                             + "  " + " ".join(_fmt(c) for c in ref))
            lines.append("End")
        return "\n".join(lines) + "\n"


@dataclass
class Geometry2D:
    """2D cross-section (per-unit-length extraction). Coordinates in micrometres."""
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    conductor_segments: Dict[float, List[Tuple[str, Tuple[Point2, Point2]]]] = field(default_factory=dict)
    dielectric_segments: List[Tuple[Tuple[Point2, Point2], float, float, Point2]] = field(default_factory=list)
    # In 2D the potential at infinity is not zero, so FasterCap references every potential to the
    # LAST conductor in the input ("ground conductor"), which is left out of the matrix. The writer
    # puts this conductor last.
    reference: Optional[str] = None
    unit_m: float = UM
    dim: int = 2

    def add(self, cond: str, a: Point2, b: Point2, eps: float) -> None:
        self.conductor_segments.setdefault(float(eps), []).append((cond, (tuple(a), tuple(b))))

    def add_rect(self, cond: str, x0: float, y0: float, x1: float, y1: float, eps_of_side) -> None:
        """Rectangle conductor; ``eps_of_side(midpoint, outward_normal)`` -> eps of the medium
        that side faces (so a line sitting on a dielectric interface gets each side right)."""
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        normals = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            self.add(cond, a, b, eps_of_side(mid, normals[k]))

    def add_dielectric(self, a: Point2, b: Point2, eps_out: float, eps_in: float, ref: Point2) -> None:
        self.dielectric_segments.append(((tuple(a), tuple(b)), float(eps_out), float(eps_in), tuple(ref)))

    def conductors(self) -> List[str]:
        seen: Dict[str, None] = {}
        for slist in self.conductor_segments.values():
            for c, _ in slist:
                seen.setdefault(c, None)
        return list(seen)

    def n_panels(self) -> Tuple[int, int]:
        return (sum(len(v) for v in self.conductor_segments.values()), len(self.dielectric_segments))

    def solved_conductors(self) -> List[str]:
        """Conductors in the solver's matrix: all but the reference."""
        ref = self._reference()
        return [c for c in self.conductors() if c != ref]

    def _reference(self) -> str:
        names = self.conductors()
        ref = self.reference if self.reference is not None else names[-1]
        if ref not in names:
            raise ValueError(f"reference conductor {ref!r} not in geometry")
        return ref

    def to_fastercap(self) -> str:
        lines = [f"* 2D noblewoods.backends.fastercap geometry: {self.name} (coordinates in um)"]
        ref = self._reference()
        # (file id, eps, [(cond, seg)]) with the reference conductor's segments in the last files
        files = []
        for want_ref in (False, True):
            for eps in sorted(self.conductor_segments):
                segs = [(c, sg) for c, sg in self.conductor_segments[eps] if (c == ref) == want_ref]
                if segs:
                    files.append((f"{'ref' if want_ref else 'cond'}_{len(files)}", eps, segs))
        for k, (fid, eps, segs) in enumerate(files):
            nxt = files[k + 1] if k + 1 < len(files) else None
            share = nxt is not None and ({c for c, _ in segs} & {c for c, _ in nxt[2]})
            lines.append(f"C {fid} {_fmt(eps)} 0 0{' +' if share else ''}")
        # one D statement per dielectric segment: 2D 'S' lines carry no per-segment reference point
        for k, (_, eo, ei, ref) in enumerate(self.dielectric_segments):
            lines.append(f"D diel_{k} {_fmt(eo)} {_fmt(ei)} 0 0 {_fmt(ref[0])} {_fmt(ref[1])}")
        lines.append("End")
        for fid, _, segs in files:
            lines.append(f"File {fid}")
            for cond, (a, b) in segs:
                lines.append(f"S {cond} {_fmt(a[0])} {_fmt(a[1])}  {_fmt(b[0])} {_fmt(b[1])}")
            lines.append("End")
        for k, ((a, b), _, _, _) in enumerate(self.dielectric_segments):
            lines.append(f"File diel_{k}")
            lines.append(f"S d {_fmt(a[0])} {_fmt(a[1])}  {_fmt(b[0])} {_fmt(b[1])}")
            lines.append("End")
        return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------
# Running FasterCap and parsing its output
# ----------------------------------------------------------------------------------

_MATRIX_RE = re.compile(r"Capacitance matrix is:\s*\nDimension\s+(\d+)\s*x\s*(\d+)\s*\n")
_NAME_RE = re.compile(r"^g\d+_(.*)$")


def parse_fastercap_output(text: str) -> Dict[str, Any]:
    """Last capacitance matrix in a FasterCap console log, plus solve statistics."""
    ms = list(_MATRIX_RE.finditer(text))
    if not ms:
        raise FasterCapRunError("no 'Capacitance matrix is:' block in FasterCap output:\n" + text[-3000:])
    m = ms[-1]
    n = int(m.group(1))
    rows = text[m.end():].splitlines()[:n]
    names, mat = [], []
    for r in rows:
        parts = r.split()
        if len(parts) != n + 1:
            raise FasterCapRunError(f"malformed matrix row {r!r}")
        nm = _NAME_RE.match(parts[0])
        names.append(nm.group(1) if nm else parts[0])
        mat.append([float(x) for x in parts[1:]])

    def _last(pattern: str, cast=float, src: str = text):
        found = re.findall(pattern, src)
        return cast(found[-1]) if found else None

    stats = {
        "iterations": len(re.findall(r"Iteration number #\d+", text)),
        "panels_after_refinement": _last(r"Number of panels after refinement:\s*(\d+)", int),
        "input_panels": _last(r"Number of input panels:\s*(\d+)", int),
        "final_weighted_frobenius_change": _last(
            r"Weighted Frobenius norm of the difference between capacitance \(auto option\):\s*([0-9.eE+-]+)"),
        "total_time_s": _last(r"Total time:\s*([0-9.eE+-]+)s"),
        "total_memory_kB": _last(r"Total allocated memory:\s*(\d+)\s*kilobytes", int),
        "mesh_refinement_m": _last(r"Mesh refinement \(-m\):\s*([0-9.eE+-]+)", float, text[:m.start()]),
    }
    return {"names": names, "matrix_raw": mat, "stats": stats}


def _symmetrize(mat: List[List[float]]) -> Tuple[List[List[float]], float]:
    n = len(mat)
    asym = 0.0
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            out[i][j] = 0.5 * (mat[i][j] + mat[j][i])
            if i != j:
                asym = max(asym, abs(mat[i][j] - mat[j][i]) / max(abs(mat[i][i]), abs(mat[j][j])))
    return out, asym


def _memory_limiter(max_memory_mb: Optional[int]):
    """preexec_fn that caps the child's data segment (RLIMIT_DATA), or None for no cap."""
    if not max_memory_mb:
        return None
    import resource
    b = int(max_memory_mb) * 1024 * 1024

    def _set():
        resource.setrlimit(resource.RLIMIT_DATA, (b, b))
    return _set


def run(geometry, *, accuracy: float = 0.001, galerkin: bool = False, timeout_s: float = 7200,
        extra_args: Sequence[str] = (), keep_dir: Optional[Path] = None,
        exe: Optional[str] = None, max_memory_mb: Optional[int] = None) -> Dict[str, Any]:
    """Solve ``geometry`` (Geometry3D or Geometry2D) with FasterCap in automatic mode.

    ``accuracy`` is FasterCap's ``-a`` stop criterion: the weighted Frobenius norm
    of the change of the capacitance matrix between successive refinements.
    Returns the symmetrised matrix in fF (3D) or fF/mm (2D) with full provenance.
    Raises FasterCapNotInstalled / FasterCapRunError; never returns a made-up value.
    ``max_memory_mb`` caps the solver's data segment (RLIMIT_DATA): a solve that needs more fails
    with FasterCapRunError instead of driving the machine into the kernel's out-of-memory killer.
    """
    exe = exe or find_fastercap()
    text = geometry.to_fastercap()
    sha = hashlib.sha256(text.encode()).hexdigest()
    # -f0: never go out-of-core. FasterCap's test compares the link memory with the OS's *free*
    # memory, which on Linux excludes the page cache, so it spills GBs to /tmp/frc*.tmp needlessly
    # (10x slower). Out-of-core storage changes speed only, never the numbers.
    args = [f"-a{accuracy}", "-ap", "-f0"] + (["-g"] if galerkin else []) + list(extra_args)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="nw_fastercap_") if keep_dir is None else None
    wdir = Path(tmp_ctx.name) if tmp_ctx else Path(keep_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    try:
        inp = wdir / f"{geometry.name}.lst"
        inp.write_text(text)
        cmd = [exe, "-b", inp.name] + args
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=wdir, capture_output=True, text=True, timeout=timeout_s,
                              preexec_fn=_memory_limiter(max_memory_mb))
        wall = time.time() - t0
        log = proc.stdout + proc.stderr
        (wdir / f"{geometry.name}.log").write_text(log)
        if proc.returncode != 0:
            cap = f" (memory cap {max_memory_mb} MB)" if max_memory_mb else ""
            raise FasterCapRunError(f"FasterCap exited {proc.returncode} on {geometry.name}{cap}:\n{log[-3000:]}")
        parsed = parse_fastercap_output(log)
    finally:
        if tmp_ctx:
            tmp_ctx.cleanup()
    names = parsed["names"]
    want = geometry.conductors() if geometry.dim == 3 else geometry.solved_conductors()
    if sorted(names) != sorted(want):
        raise FasterCapRunError(f"conductor names from solver {names} != geometry {want}")
    sym, asym = _symmetrize(parsed["matrix_raw"])
    if geometry.dim == 3:
        scale = geometry.unit_m * F_TO_FF            # raw value (F at metre coordinates) -> fF
        unit = "fF"
    else:
        scale = F_PER_M_TO_FF_PER_MM                 # 2D: F/m, scale-free -> fF/mm
        unit = "fF/mm"
    matrix = [[v * scale for v in row] for row in sym]
    ncond, ndiel = geometry.n_panels()
    return {
        "names": names,
        "matrix": matrix,
        "unit": unit,
        "max_rel_asymmetry": asym,
        "solver": {
            **solver_info(exe),
            "args": ["-b", "<input>"] + args,
            "accuracy": accuracy,
            "galerkin": galerkin,
            "wall_time_s": round(wall, 3),
            **parsed["stats"],
        },
        "input": {"sha256": sha, "conductor_panels": ncond, "dielectric_panels": ndiel,
                  "geometry": geometry.name, "params": geometry.params},
    }


def run_fastcap2_on_refined_mesh(geometry: Geometry3D, *, mesh: float, exe_fc: Optional[str] = None,
                                 exe_fc2: Optional[str] = None, order: int = 2,
                                 timeout_s: float = 7200) -> Dict[str, Any]:
    """Cross-check: refine ``geometry`` with FasterCap (manual mode, ``-m<mesh>``), export the
    refined mesh in FastCap2 format (``-o``), and solve that same mesh with MIT FastCap2
    (independent multipole-accelerated collocation code). Returns both matrices in fF."""
    exe_fc = exe_fc or find_fastercap()
    exe_fc2 = exe_fc2 or find_fastcap2()
    if geometry.dielectric_panels:
        raise ValueError("FastCap2 cross-check is implemented for homogeneous-dielectric geometries only")
    with tempfile.TemporaryDirectory(prefix="nw_fastcap2_") as d:
        wdir = Path(d)
        inp = wdir / "g.lst"
        inp.write_text(geometry.to_fastercap())
        p1 = subprocess.run([exe_fc, "-b", inp.name, f"-m{mesh}", "-t0.0001", "-f0", "-o"], cwd=wdir,
                            capture_output=True, text=True, timeout=timeout_s)
        if p1.returncode != 0:
            raise FasterCapRunError(p1.stdout[-2000:] + p1.stderr[-2000:])
        fc = parse_fastercap_output(p1.stdout + p1.stderr)
        ref = sorted(wdir.glob("*_ref.lst"))
        if not ref:
            raise FasterCapRunError("FasterCap -o produced no *_ref.lst")
        p2 = subprocess.run([exe_fc2, f"-l{ref[0].name}", f"-o{order}"], cwd=wdir,
                            capture_output=True, text=True, timeout=timeout_s)
        if p2.returncode != 0:
            raise FasterCapRunError("fastcap failed:\n" + p2.stdout[-2000:] + p2.stderr[-2000:])
        fc2 = parse_fastcap2_output(p2.stdout)
    s = geometry.unit_m * F_TO_FF
    return {
        "fastercap": {"names": fc["names"], "matrix": [[v * s for v in r] for r in _symmetrize(fc["matrix_raw"])[0]],
                      "stats": fc["stats"]},
        "fastcap2": {"names": fc2["names"], "matrix": [[v * s for v in r] for r in _symmetrize(fc2["matrix_raw"])[0]],
                     "panels": fc2["panels"], "expansion_order": order},
    }


def parse_fastcap2_output(text: str) -> Dict[str, Any]:
    """FastCap2 prints 'CAPACITANCE MATRIX, <unit>' and then the matrix in blocks of (up to 12)
    columns, each block headed by a line of column numbers and followed by one row per conductor."""
    m = re.search(r"CAPACITANCE MATRIX,\s*(\S+)", text)
    if not m:
        raise FasterCapRunError("no CAPACITANCE MATRIX in fastcap output:\n" + text[-2000:])
    unit = m.group(1)
    mult = {"farads": 1.0, "millifarads": 1e-3, "microfarads": 1e-6, "nanofarads": 1e-9,
            "picofarads": 1e-12, "femptofarads": 1e-15, "femtofarads": 1e-15, "attofarads": 1e-18}
    if unit not in mult:
        raise FasterCapRunError(f"unknown fastcap unit {unit!r}")
    rows: Dict[int, List[float]] = {}
    names: Dict[int, str] = {}
    for ln in text[m.end():].splitlines()[1:]:
        toks = ln.split()
        if not toks:
            continue
        if all(t.isdigit() for t in toks):          # column-number header of the next block
            continue
        mm = re.match(r"^\s*(\S+?)\s+(\d+)\s+(.+)$", ln)
        if not mm:
            break
        try:
            vals = [float(x) * mult[unit] for x in mm.group(3).split()]
        except ValueError:
            break
        idx = int(mm.group(2))
        nm = mm.group(1).split("%")[0]
        g = _NAME_RE.match(nm)
        names[idx] = g.group(1) if g else nm
        rows.setdefault(idx, []).extend(vals)
    order = sorted(rows)
    if not order or any(len(rows[i]) != len(order) for i in order):
        raise FasterCapRunError("could not assemble a square matrix from fastcap output")
    pan = re.search(r"Total number of panels:\s*(\d+)", text)
    return {"names": [names[i] for i in order], "matrix_raw": [rows[i] for i in order],
            "panels": int(pan.group(1)) if pan else None}


# ----------------------------------------------------------------------------------
# Footprints: regular-polygon (equal-area circle) or square cross-sections sampled on
# the same rays, so every face with a hole is a strip of planar quadrilaterals.
# ----------------------------------------------------------------------------------

def _angles(nsides: int) -> List[float]:
    if nsides % 8:
        raise ValueError("nsides must be a multiple of 8 (square corners must fall on a ray)")
    return [2.0 * math.pi * k / nsides for k in range(nsides)]


def footprint_radii(shape: str, size: float, nsides: int) -> List[float]:
    """Radius of the footprint boundary on each sampling ray.

    circle: regular ``nsides``-gon with the same area as the circle of diameter ``size``
            (vertices on the rays); square: axis-aligned square of side ``size``.
    """
    if size <= 0:
        raise ValueError(f"footprint size must be > 0, got {size}")
    if shape == "circle":
        rc = 0.5 * size * math.sqrt(2.0 * math.pi / (nsides * math.sin(2.0 * math.pi / nsides)))
        return [rc] * nsides
    if shape == "square":
        return [0.5 * size / max(abs(math.cos(t)), abs(math.sin(t))) for t in _angles(nsides)]
    raise ValueError(f"unknown footprint shape {shape!r} (circle|square)")


def _ring(radii: Sequence[float], cx: float, cy: float, z: float, nsides: int) -> List[Point3]:
    return [(cx + r * math.cos(t), cy + r * math.sin(t), z) for r, t in zip(radii, _angles(nsides))]


def _strip(inner: Sequence[Point3], outer: Sequence[Point3]) -> List[Tuple[Point3, ...]]:
    """Quads between two closed rings sampled on the same rays (inner strictly inside outer)."""
    n = len(inner)
    return [(inner[k], outer[k], outer[(k + 1) % n], inner[(k + 1) % n]) for k in range(n)]


def _fan(ring: Sequence[Point3], centre: Point3) -> List[Tuple[Point3, ...]]:
    n = len(ring)
    return [(centre, ring[k], ring[(k + 1) % n]) for k in range(n)]


def _cmp_footprints(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> int:
    """+1 if a strictly contains b, -1 if b strictly contains a, 0 if equal; error if they cross."""
    if all(abs(x - y) <= tol * max(x, y) for x, y in zip(a, b)):
        return 0
    if all(x > y * (1 + tol) for x, y in zip(a, b)):
        return 1
    if all(y > x * (1 + tol) for x, y in zip(a, b)):
        return -1
    raise ValueError("footprints of adjacent segments must be nested (one strictly inside the other) or equal")


# ----------------------------------------------------------------------------------
# Vertical-link arrays (hybrid bonds, microbumps, TSV-like columns)
# ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Segment:
    """One coaxial piece of a vertical link, from z0 to z1 (um)."""
    z0: float
    z1: float
    shape: str          # "circle" | "square"
    size_um: float      # diameter (circle) or side (square)
    role: str = ""      # e.g. "pad", "via", "landing_metal" (for provenance only)


@dataclass(frozen=True)
class Layers:
    """Planar dielectric stack: ``interfaces_um`` ascending, ``eps_r`` has one more entry
    (eps_r[0] below the first interface, eps_r[-1] above the last)."""
    interfaces_um: Tuple[float, ...]
    eps_r: Tuple[float, ...]

    def __post_init__(self):
        if len(self.eps_r) != len(self.interfaces_um) + 1:
            raise ValueError("Layers: need len(eps_r) == len(interfaces_um) + 1")
        if list(self.interfaces_um) != sorted(self.interfaces_um):
            raise ValueError("Layers: interfaces must ascend")
        if any(e <= 0 for e in self.eps_r):
            raise ValueError("Layers: eps_r must be > 0")

    def eps_at(self, z: float) -> float:
        for zi, e in zip(self.interfaces_um, self.eps_r):
            if abs(z - zi) < 1e-12:
                raise ValueError(f"eps_at({z}) is on an interface")
            if z < zi:
                return e
        return self.eps_r[-1]

    @property
    def homogeneous(self) -> bool:
        return len(set(self.eps_r)) == 1


def build_vertical_array(name: str, *, segments: Sequence[Segment], pitch_um: float, n: int,
                         layers: Layers, ground_planes_z_um: Sequence[float],
                         plane_halfwidth_um: Optional[float], nsides: int,
                         plane_tile_um: Optional[float] = None,
                         params: Optional[Dict[str, Any]] = None) -> Geometry3D:
    """``n`` x ``n`` square array (pitch ``pitch_um``) of identical vertical links.

    Each link is the stack ``segments`` (contiguous in z, nested footprints at each
    joint); conductors are named ``b<ix>_<iy>``. ``ground_planes_z_um`` adds one
    zero-thickness square conductor ``gnd<k>`` per entry, of half-width
    ``plane_halfwidth_um``; dielectric interfaces get the same lateral extent, with
    holes where the links cross them.
    """
    if n < 1 or pitch_um <= 0:
        raise ValueError("need n >= 1 and pitch > 0")
    segs = sorted(segments, key=lambda s: s.z0)
    for s in segs:
        if not s.z1 > s.z0:
            raise ValueError(f"segment {s} has z1 <= z0")
    for a, b in zip(segs, segs[1:]):
        if abs(a.z1 - b.z0) > 1e-12:
            raise ValueError(f"segments must be contiguous: {a} then {b}")
    radii = [footprint_radii(s.shape, s.size_um, nsides) for s in segs]
    cell = footprint_radii("square", pitch_um, nsides)
    for s, r in zip(segs, radii):
        if not all(x < y for x, y in zip(r, cell)):
            raise ValueError(f"segment {s.role or s} does not fit in a {pitch_um} um cell (links would touch)")
    half_array = 0.5 * n * pitch_um
    need_planes = bool(ground_planes_z_um) or not layers.homogeneous
    if need_planes and (plane_halfwidth_um is None or plane_halfwidth_um <= half_array):
        raise ValueError("plane_halfwidth_um must exceed the array half-width when planes/interfaces exist")
    for zi in layers.interfaces_um:
        for zg in ground_planes_z_um:
            if abs(zi - zg) < 1e-9:
                raise ValueError("a ground plane may not coincide with a dielectric interface")

    g = Geometry3D(name=name, params=dict(params or {}))
    # split lateral faces at dielectric interfaces
    zcuts = sorted(set(layers.interfaces_um))
    joints = [segs[0].z0] + [s.z1 for s in segs]
    for ix in range(n):
        for iy in range(n):
            cx = (ix - 0.5 * (n - 1)) * pitch_um
            cy = (iy - 0.5 * (n - 1)) * pitch_um
            cond = f"b{ix}_{iy}"
            for s, r in zip(segs, radii):
                zs = [s.z0] + [z for z in zcuts if s.z0 < z < s.z1] + [s.z1]
                for za, zb in zip(zs, zs[1:]):
                    eps = layers.eps_at(0.5 * (za + zb))
                    lo, hi = _ring(r, cx, cy, za, nsides), _ring(r, cx, cy, zb, nsides)
                    for k in range(nsides):
                        g.add(cond, (lo[k], lo[(k + 1) % nsides], hi[(k + 1) % nsides], hi[k]), eps)
            # horizontal faces at every joint
            for j, zj in enumerate(joints):
                below = radii[j - 1] if j > 0 else None
                above = radii[j] if j < len(segs) else None
                centre = (cx, cy, zj)
                if below is None or above is None:
                    r = above if below is None else below
                    facing_up = below is not None
                    eps = layers.eps_at(zj + (1e-6 if facing_up else -1e-6) * pitch_um)
                    for p in _fan(_ring(r, cx, cy, zj, nsides), centre):
                        g.add(cond, p, eps)
                    continue
                c = _cmp_footprints(below, above)
                if c == 0:
                    continue
                inner, outer = (above, below) if c > 0 else (below, above)
                eps = layers.eps_at(zj + (1e-6 if c > 0 else -1e-6) * pitch_um)
                for p in _strip(_ring(inner, cx, cy, zj, nsides), _ring(outer, cx, cy, zj, nsides)):
                    g.add(cond, p, eps)

    # dielectric interfaces: cell square minus the link footprint at that height, plus outer frame
    for zi, e_lo, e_hi in zip(layers.interfaces_um, layers.eps_r[:-1], layers.eps_r[1:]):
        if e_lo == e_hi:
            continue
        hole = _footprint_at(segs, radii, zi)
        for ix in range(n):
            for iy in range(n):
                cx = (ix - 0.5 * (n - 1)) * pitch_um
                cy = (iy - 0.5 * (n - 1)) * pitch_um
                outer = _ring(cell, cx, cy, zi, nsides)
                if hole is None:
                    tiles = _fan(outer, (cx, cy, zi))
                else:
                    tiles = _strip(_ring(hole, cx, cy, zi, nsides), outer)
                for t in tiles:
                    g.add_dielectric(t, e_hi, e_lo, (t[0][0], t[0][1], zi + 1.0))
        for t in _frame(half_array, plane_halfwidth_um, zi):
            g.add_dielectric(t, e_hi, e_lo, (0.0, 0.0, zi + 1.0))
    for k, zg in enumerate(ground_planes_z_um):
        for t in _plane_tiles(pitch_um, n, plane_halfwidth_um, zg, plane_tile_um):
            g.add(f"gnd{k}", t, layers.eps_at(zg))
    return g


def _plane_tiles(pitch: float, n: int, L: float, z: float, tile: Optional[float]) -> List[Tuple[Point3, ...]]:
    """Square plane of half-width L pre-meshed into tiles: under the array, a grid of
    ``tile``-sized squares aligned with the link cells (the solver refines from there; a
    single huge panel next to small features converges badly); outside, a coarse frame."""
    a = 0.5 * n * pitch
    if tile is None:
        return [((-L, -L, z), (L, -L, z), (L, L, z), (-L, L, z))]
    m = max(1, int(math.ceil(pitch / tile)))
    h = pitch / m
    xs = [-a + h * i for i in range(n * m + 1)]
    out = [((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))
           for x0, x1 in zip(xs, xs[1:]) for y0, y1 in zip(xs, xs[1:])]
    return out + _frame(a, L, z)


def _footprint_at(segs: Sequence[Segment], radii: Sequence[Sequence[float]], z: float):
    """Footprint radii of the link at height z (the larger one at a joint), or None."""
    hit = None
    for s, r in zip(segs, radii):
        if s.z0 - 1e-12 <= z <= s.z1 + 1e-12:
            if hit is None or _cmp_footprints(r, hit) > 0:
                hit = r
    return hit


def _frame(a: float, L: float, z: float) -> List[Tuple[Point3, ...]]:
    """Square frame between half-widths a (inner) and L (outer) at height z: 4 trapezoids."""
    c_in = [(-a, -a), (a, -a), (a, a), (-a, a)]
    c_out = [(-L, -L), (L, -L), (L, L), (-L, L)]
    out = []
    for k in range(4):
        i0, i1 = c_in[k], c_in[(k + 1) % 4]
        o0, o1 = c_out[k], c_out[(k + 1) % 4]
        out.append(((i0[0], i0[1], z), (o0[0], o0[1], z), (o1[0], o1[1], z), (i1[0], i1[1], z)))
    return out


# ----------------------------------------------------------------------------------
# Named structures. Every argument is required: the caller (a sweep file, a preset
# YAML, a test) states the geometry, and the result records it.
# ----------------------------------------------------------------------------------

def hybrid_bond_geometry(*, pitch_um: float, pad_diameter_um: float, pad_thickness_um: float,
                         eps_r: float, pad_shape: str = "circle", via_width_um: Optional[float] = None,
                         via_height_um: Optional[float] = None,
                         landing_width_um: Optional[float] = None,
                         landing_thickness_um: Optional[float] = None,
                         ground_gap_um: Optional[float] = None, n: int = 5, nsides: int = 8,
                         plane_margin_um: Optional[float] = None, plane_tile_um: Optional[float] = None,
                         name: Optional[str] = None) -> Geometry3D:
    """Face-to-face Cu-Cu hybrid-bond array in a homogeneous dielectric ``eps_r``,
    mirror-symmetric about the bond interface z = 0.

    Per link, from the bond interface outward on each die:
      bond pads  ``pad_shape`` ("circle": diameter ``pad_diameter_um``; "square": side
                 ``pad_diameter_um``), thickness ``pad_thickness_um`` per die;
                 the two bonded pads form one column of height 2*pad_thickness (perfect alignment);
      bond via   (optional) square ``via_width_um`` x ``via_height_um`` on each die;
      landing    (optional) top-metal square ``landing_width_um`` x ``landing_thickness_um``.
    Optional parts are given together or not at all; None means "not in the model", never a
    default value. ``ground_gap_um`` adds a solid plane on each die that far beyond the last
    metal of the link (an upper bound for the next metal level); None = no planes (the
    reference is then the neighbouring links plus the far field).
    In a homogeneous dielectric every capacitance is exactly proportional to ``eps_r``.
    """
    tp = pad_thickness_um
    if tp <= 0:
        raise ValueError("pad_thickness_um must be > 0")
    via = (via_width_um, via_height_um)
    land = (landing_width_um, landing_thickness_um)
    if (via[0] is None) != (via[1] is None) or (land[0] is None) != (land[1] is None):
        raise ValueError("give via width+height together, and landing width+thickness together")
    segs: List[Segment] = [Segment(-tp, tp, pad_shape, pad_diameter_um, "pad")]
    z = tp
    if via[0] is not None:
        if via[1] <= 0:
            raise ValueError("via_height_um must be > 0")
        segs += [Segment(z, z + via[1], "square", via[0], "via_top"),
                 Segment(-z - via[1], -z, "square", via[0], "via_bottom")]
        z += via[1]
    if land[0] is not None:
        if land[1] <= 0:
            raise ValueError("landing_thickness_um must be > 0")
        segs += [Segment(z, z + land[1], "square", land[0], "landing_top"),
                 Segment(-z - land[1], -z, "square", land[0], "landing_bottom")]
        z += land[1]
    if ground_gap_um is not None and ground_gap_um <= 0:
        raise ValueError("ground_gap_um must be > 0 or None")
    planes = [] if ground_gap_um is None else [-(z + ground_gap_um), z + ground_gap_um]
    params = dict(kind="hybrid_bond", pitch_um=pitch_um, pad_shape=pad_shape,
                  pad_diameter_um=pad_diameter_um, pad_thickness_um=tp, via_width_um=via[0], via_height_um=via[1],
                  landing_width_um=land[0], landing_thickness_um=land[1], ground_gap_um=ground_gap_um,
                  eps_r=eps_r, n=n, nsides=nsides, plane_margin_um=plane_margin_um,
                  plane_tile_um=plane_tile_um)
    L = None if plane_margin_um is None else 0.5 * n * pitch_um + plane_margin_um
    return build_vertical_array(name or f"hb_p{pitch_um:g}_d{pad_diameter_um:g}", segments=segs,
                                pitch_um=pitch_um, n=n, layers=Layers((), (eps_r,)),
                                ground_planes_z_um=planes, plane_halfwidth_um=L, nsides=nsides,
                                plane_tile_um=plane_tile_um, params=params)


def microbump_geometry(*, pitch_um: float, bump_diameter_um: float, bump_height_um: float,
                       eps_underfill: float, pad_diameter_um: Optional[float] = None,
                       pad_thickness_um: Optional[float] = None, eps_die: Optional[float] = None,
                       ground_gap_um: Optional[float] = None, n: int = 5, nsides: int = 8,
                       plane_margin_um: Optional[float] = None, plane_tile_um: Optional[float] = None,
                       name: Optional[str] = None) -> Geometry3D:
    """Die-to-die microbump array. z = 0 is the lower die's surface.

    bump column (Cu pillar + solder cap modelled as one cylinder) of diameter
    ``bump_diameter_um`` spanning the stand-off ``bump_height_um``, in ``eps_underfill``
    (1.0 = no underfill). Optional: a pad (circle ``pad_diameter_um`` x ``pad_thickness_um``)
    inside each die (``eps_die``) under the bump, and ground planes ``ground_gap_um`` beyond
    the pads. Without pads/planes the medium is homogeneous and C is proportional to
    ``eps_underfill``.
    """
    h = bump_height_um
    if h <= 0:
        raise ValueError("bump_height_um must be > 0")
    segs = [Segment(0.0, h, "circle", bump_diameter_um, "bump")]
    top, bot = h, 0.0
    pads = (pad_diameter_um, pad_thickness_um, eps_die)
    if any(v is not None for v in pads):
        if any(v is None for v in pads):
            raise ValueError("give pad_diameter_um, pad_thickness_um and eps_die together")
        segs += [Segment(-pad_thickness_um, 0.0, "circle", pad_diameter_um, "pad_bottom"),
                 Segment(h, h + pad_thickness_um, "circle", pad_diameter_um, "pad_top")]
        top, bot = h + pad_thickness_um, -pad_thickness_um
        layers = Layers((0.0, h), (eps_die, eps_underfill, eps_die))
    else:
        layers = Layers((), (eps_underfill,))
    if ground_gap_um is not None and ground_gap_um <= 0:
        raise ValueError("ground_gap_um must be > 0 or None")
    planes = [] if ground_gap_um is None else [bot - ground_gap_um, top + ground_gap_um]
    params = dict(kind="microbump", pitch_um=pitch_um, bump_diameter_um=bump_diameter_um,
                  bump_height_um=h, eps_underfill=eps_underfill, pad_diameter_um=pad_diameter_um,
                  pad_thickness_um=pad_thickness_um, eps_die=eps_die, ground_gap_um=ground_gap_um,
                  n=n, nsides=nsides, plane_margin_um=plane_margin_um, plane_tile_um=plane_tile_um)
    L = None if plane_margin_um is None else 0.5 * n * pitch_um + plane_margin_um
    return build_vertical_array(name or f"ub_p{pitch_um:g}_d{bump_diameter_um:g}", segments=segs,
                                pitch_um=pitch_um, n=n, layers=layers, ground_planes_z_um=planes,
                                plane_halfwidth_um=L, nsides=nsides, plane_tile_um=plane_tile_um,
                                params=params)


def rdl_geometry_2d(*, n_lines: int, width_um: float, space_um: float, thickness_um: float,
                    height_um: float, eps_r: float, top_ground_gap_um: Optional[float],
                    plane_halfwidth_um: float, plane_thickness_um: float,
                    name: Optional[str] = None) -> Geometry2D:
    """Cross-section of ``n_lines`` parallel RDL lines (``width_um`` / ``space_um`` /
    ``thickness_um``) whose bottom is ``height_um`` above a ground plane (the lower RDL or
    interposer reference layer), in a homogeneous dielectric ``eps_r``; optional second
    ground plane ``top_ground_gap_um`` above the line tops (stripline). Ground planes are
    ``plane_thickness_um`` thick and extend +-``plane_halfwidth_um`` (numerical truncation
    settings, checked for convergence). Lines are ``l0..l{n-1}``; the plane(s) form one
    conductor ``gnd``, the 2D potential reference (not in the solver's matrix)."""
    if n_lines < 1 or min(width_um, space_um, thickness_um, height_um) <= 0:
        raise ValueError("bad RDL geometry")
    g = Geometry2D(name=name or f"rdl_w{width_um:g}_s{space_um:g}", params=dict(
        kind="rdl_2d", n_lines=n_lines, width_um=width_um, space_um=space_um, thickness_um=thickness_um,
        height_um=height_um, eps_r=eps_r, top_ground_gap_um=top_ground_gap_um,
        plane_halfwidth_um=plane_halfwidth_um, plane_thickness_um=plane_thickness_um))
    pitch = width_um + space_um
    span = n_lines * pitch
    if plane_halfwidth_um <= 0.5 * span:
        raise ValueError("ground plane must extend beyond the line array")
    homog = lambda _mid, _nrm: eps_r  # noqa: E731
    for k in range(n_lines):
        x0 = (k - 0.5 * (n_lines - 1)) * pitch - 0.5 * width_um
        g.add_rect(f"l{k}", x0, height_um, x0 + width_um, height_um + thickness_um, homog)
    L, tg = plane_halfwidth_um, plane_thickness_um
    # The plane face toward the lines is pre-meshed: uniform under the lines, then geometrically
    # coarser out to +-L (a numerical starting mesh; FasterCap refines from it).
    step = 0.5 * min(width_um, space_um, height_um, thickness_um)
    xs = _graded_axis(0.5 * span + 2.0 * height_um, L, step)
    _plane_2d(g, "gnd", xs, -tg, 0.0, face_up=True, eps=eps_r)
    if top_ground_gap_um is not None:
        ytop = height_um + thickness_um + top_ground_gap_um
        _plane_2d(g, "gnd", xs, ytop, ytop + tg, face_up=False, eps=eps_r)
    g.reference = "gnd"           # FasterCap 2D: potentials are referenced to this conductor
    return g


def _graded_axis(fine_half: float, L: float, step: float, growth: float = 1.25) -> List[float]:
    """Symmetric breakpoints on [-L, L]: spacing ``step`` for |x| <= fine_half, then growing by
    ``growth`` per segment (mesh grading only; the solver refines further)."""
    pos = [0.0]
    x = 0.0
    while x + step < min(fine_half, L):
        x += step
        pos.append(x)
    h = step
    while x < L:
        h *= growth
        x = min(L, x + h)
        pos.append(x)
    if pos[-1] < L:
        pos.append(L)
    return [-v for v in reversed(pos[1:])] + pos


def _plane_2d(g: Geometry2D, cond: str, xs: Sequence[float], y0: float, y1: float, face_up: bool,
              eps: float) -> None:
    """Rectangle conductor [xs[0], xs[-1]] x [y0, y1]; the face toward the lines follows ``xs``."""
    yf = y1 if face_up else y0
    yb = y0 if face_up else y1
    for a, b in zip(xs, xs[1:]):
        g.add(cond, (a, yf), (b, yf), eps)
    g.add(cond, (xs[-1], y0), (xs[-1], y1), eps)
    g.add(cond, (xs[0], y0), (xs[0], y1), eps)
    g.add(cond, (xs[0], yb), (xs[-1], yb), eps)


# ----------------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------------

_RINGS = {1: "edge", 2: "diagonal", 4: "ring2_axial", 5: "ring2_knight", 8: "ring2_diagonal"}


def summarize_array(result: Dict[str, Any], n: int) -> Dict[str, Any]:
    """Centre-link capacitances of an n x n array result (fF)."""
    names = result["names"]
    C = result["matrix"]
    c = n // 2
    centre = f"b{c}_{c}"
    i = names.index(centre)
    groups: Dict[str, List[float]] = {}
    gnd_planes = 0.0
    for j, nm in enumerate(names):
        if j == i:
            continue
        if nm.startswith("gnd"):
            gnd_planes += -C[i][j]
            continue
        m = re.fullmatch(r"b(\d+)_(\d+)", nm)
        if not m:
            raise ValueError(f"unexpected conductor {nm}")
        d2 = (int(m.group(1)) - c) ** 2 + (int(m.group(2)) - c) ** 2
        groups.setdefault(_RINGS.get(d2, f"r2_{d2}"), []).append(-C[i][j])
    far = sum(C[i])
    per = {k: sum(v) / len(v) for k, v in groups.items()}
    tot = {k: sum(v) for k, v in groups.items()}
    spread = {k: (max(v) - min(v)) / max(abs(sum(v) / len(v)), 1e-30) for k, v in groups.items()}
    return {
        "centre": centre,
        "c_total_fF": C[i][i],
        "c_ground_fF": gnd_planes + far,
        "c_ground_planes_fF": gnd_planes,
        "c_far_field_fF": far,
        "c_neighbors_fF": per,
        "c_neighbors_sum_fF": tot,
        "neighbor_counts": {k: len(v) for k, v in groups.items()},
        "neighbor_symmetry_spread": spread,
    }


def summarize_lines(result: Dict[str, Any], n_lines: int) -> Dict[str, Any]:
    """Centre-line capacitances of a 2D RDL result (fF/mm)."""
    names = result["names"]
    C = result["matrix"]
    c = n_lines // 2
    i = names.index(f"l{c}")
    neigh: Dict[str, float] = {}
    gnd = 0.0
    for j, nm in enumerate(names):
        if j == i:
            continue
        if nm.startswith("gnd"):
            gnd += -C[i][j]
        else:
            k = abs(int(nm[1:]) - c)
            key = {1: "adjacent", 2: "second"}.get(k, f"n{k}")
            neigh.setdefault(key, 0.0)
            neigh[key] += -C[i][j]
    counts: Dict[str, int] = {}
    for nm in names:
        if nm.startswith("l") and nm != f"l{c}":
            k = abs(int(nm[1:]) - c)
            key = {1: "adjacent", 2: "second"}.get(k, f"n{k}")
            counts[key] = counts.get(key, 0) + 1
    far = sum(C[i])
    return {
        "centre": f"l{c}",
        "c_total_fF_per_mm": C[i][i],
        "c_ground_fF_per_mm": gnd + far,
        "c_ground_planes_fF_per_mm": gnd,
        "c_far_field_fF_per_mm": far,
        "c_neighbors_fF_per_mm": {k: v / counts[k] for k, v in neigh.items()},
        "c_neighbors_sum_fF_per_mm": neigh,
    }


# ----------------------------------------------------------------------------------
# Provenance for generated tables
# ----------------------------------------------------------------------------------

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except subprocess.TimeoutExpired as err:  # host hang guard: a stalled git would publish no commit
        raise TimeoutError("git did not answer within the 30 s host hang guard; no table is written") from err
    except (OSError, subprocess.SubprocessError):
        return ""


def provenance(argv: Sequence[str], settings: Dict[str, Any]) -> Dict[str, Any]:
    """Tool, version, pinned commits, platform, date, repo state and the command line."""
    return {
        "tool": solver_info(),
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join(str(a) for a in argv),
        "settings": settings,
        "noblewoods_git_sha": _git("rev-parse", "HEAD"),
        "noblewoods_git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "platform": {"system": platform.platform(), "machine": platform.machine(),
                     "python": platform.python_version(), "cpus": os.cpu_count()},
    }


# ----------------------------------------------------------------------------------
# Table lookups (the functions the evaluator calls)
# ----------------------------------------------------------------------------------

_TABLE_CACHE: Dict[str, Dict[str, Any]] = {}


def load_table(structure: str, path: Optional[Path] = None) -> Dict[str, Any]:
    """Load data/fastercap/<structure>.json (cached)."""
    p = Path(path) if path else DATA_DIR / f"{structure}.json"
    key = str(p.resolve())
    if key not in _TABLE_CACHE:
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing; generate it with "
                                    f"python physical/fastercap/geom/sweep.py --structure {structure}")
        _TABLE_CACHE[key] = json.loads(p.read_text())
    return _TABLE_CACHE[key]


def dielectric_eps_r(dielectric, materials: Dict[str, Any]) -> Tuple[float, str]:
    """``dielectric`` is a material name from the table's ``materials`` (each with a source) or
    an explicit relative permittivity supplied by the caller."""
    if isinstance(dielectric, (int, float)) and not isinstance(dielectric, bool):
        if dielectric <= 0:
            raise ValueError("eps_r must be > 0")
        return float(dielectric), "eps_r supplied by the caller"
    if dielectric not in materials:
        raise KeyError(f"unknown dielectric {dielectric!r}; known: {sorted(materials)} or pass eps_r as a number")
    m = materials[dielectric]
    return float(m["eps_r"]), " ".join(str(m["source"]).split())


def _bracket(grid: Sequence[float], x: float, axis: str, tol: float = 1e-6) -> List[Tuple[int, float]]:
    """[(index, weight)] for linear interpolation of x on a sorted grid; exact hit -> one entry."""
    for i, g in enumerate(grid):
        if abs(g - x) <= tol * max(1.0, abs(g)):
            return [(i, 1.0)]
    if x < grid[0] or x > grid[-1]:
        raise OutsideTable(f"{axis}={x:g} outside the tabulated range [{grid[0]:g}, {grid[-1]:g}] "
                           f"(no extrapolation; solve it with run_* instead)")
    j = next(i for i, g in enumerate(grid) if g > x)
    w = (x - grid[j - 1]) / (grid[j] - grid[j - 1])
    return [(j - 1, 1.0 - w), (j, w)]


def _combine(ws: Sequence[float], vs: Sequence[float]) -> float:
    """Weighted geometric interpolation (linear in log|v|) when all corner values share a sign,
    which follows power-law / exponential trends of capacitance; plain linear otherwise."""
    if all(v > 0 for v in vs):
        return math.exp(sum(w * math.log(v) for w, v in zip(ws, vs)))
    if all(v < 0 for v in vs):
        return -math.exp(sum(w * math.log(-v) for w, v in zip(ws, vs)))
    return sum(w * v for w, v in zip(ws, vs))


def _interp(points: List[Dict[str, Any]], axes: List[Tuple[str, Any]], query: Dict[str, float]
            ) -> Tuple[Dict[str, Any], bool, List[Dict[str, Any]]]:
    """Multilinear interpolation over a regular grid of the *logarithm* of every capacitance.

    ``axes``: [(param name, transform)], the transform applied to the axis before interpolating
    (math.log for pitch/width/height: capacitance between grid points then follows a power law).
    Leave-one-out checks of this rule are in validation/fastercap/report.py.
    Returns (values, interpolated?, corner points used).
    """
    grids = {}
    for name, tf in axes:
        grids[name] = sorted({round(pt["params"][name], 9) for pt in points})
    brackets = []
    for name, tf in axes:
        g = [tf(v) for v in grids[name]]
        brackets.append([(grids[name][i], w) for i, w in _bracket(g, tf(query[name]), name)])
    index = {tuple(round(pt["params"][n], 9) for n, _ in axes): pt for pt in points}
    used, ws = [], []
    for combo in itertools.product(*brackets):
        key = tuple(v for v, _ in combo)
        w = 1.0
        for _, wi in combo:
            w *= wi
        if key not in index:
            raise OutsideTable(f"grid point {dict(zip([n for n, _ in axes], key))} missing from the table "
                               f"(not solved; see the family's failed_points)")
        used.append(index[key])
        ws.append(w)
    out: Dict[str, Any] = {}
    first = used[0]["summary"]
    for k, v in first.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = _combine(ws, [u["summary"][k] for u in used])
        elif isinstance(v, dict) and k.startswith("c_neighbors"):
            out[k] = {kk: _combine(ws, [u["summary"][k][kk] for u in used]) for kk in v}
    n = len(used[0]["matrix"])
    out["matrix"] = [[_combine(ws, [u["matrix"][i][j] for u in used]) for j in range(n)] for i in range(n)]
    out["names"] = used[0]["names"]
    return out, len(used) > 1, used


def _scaled(vals: Dict[str, Any], eps: float) -> Dict[str, Any]:
    out = {}
    for k, v in vals.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and ("_fF" in k):
            out[k] = v * eps
        elif isinstance(v, dict) and k.startswith("c_neighbors"):
            out[k] = {kk: vv * eps for kk, vv in v.items()}
        elif k == "matrix":
            out[k] = [[x * eps for x in row] for row in v]
        else:
            out[k] = v
    return out


def _lookup(structure: str, family: str, axes, query, dielectric, table) -> Dict[str, Any]:
    tab = table or load_table(structure)
    if family not in tab["families"]:
        raise KeyError(f"{structure} table has no family {family!r}; have {sorted(tab['families'])}")
    fam = tab["families"][family]
    eps_fixed = fam["fixed"].get("eps_r", fam["fixed"].get("eps_underfill"))
    if eps_fixed != 1.0:
        raise ValueError(f"family {family} was not solved in vacuum; eps_r scaling does not apply")
    eps, eps_src = dielectric_eps_r(dielectric, tab["materials"])
    # points must match every non-interpolated parameter of the query exactly
    pts = fam["points"]
    vals, interpolated, used = _interp(pts, axes, query)
    vals = _scaled(vals, eps)
    prov = fam["provenance"]
    tool = prov["tool"]
    vals.update({
        "interpolated": interpolated,
        "eps_r": eps,
        "structure": structure,
        "family": family,
        "query": dict(query),
        "grid_points_used": [u["params"] for u in used],
        "source": (f"FasterCap {tool.get('version')} (commit {tool.get('build', {}).get('fastercap_commit', '?')}) "
                   f"field solution, data/fastercap/{structure}.json family '{family}' generated "
                   f"{prov['generated_utc']}; "
                   f"solved in vacuum and scaled by eps_r = {eps:g} ({eps_src}); "
                   + ("interpolated between grid points (log C multilinear in the grid axes)"
                      if interpolated else "exact grid point")),
        "geometry_sources": fam.get("source", {}),
        "assumptions": fam.get("assumptions", {}),
    })
    return vals


def bond_capacitance(pitch_um: float, pad_diameter_um: Optional[float] = None, *, dielectric,
                     pad_thickness_um: float, family: str = "pads_only",
                     table: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Capacitance of the centre hybrid bond of a 5x5 array, from the FasterCap table.

    ``pad_diameter_um`` None -> the family's nominal pad/pitch ratio (recorded with its source in
    the table). ``dielectric``: a material name in the table (e.g. "SiO2", "SiCN") or an eps_r.
    ``pad_thickness_um`` (per die) must be one of the tabulated values.
    Returns c_total_fF (all neighbours grounded), c_ground_fF (to everything that is not a
    tabulated neighbour), c_neighbors_fF (per neighbour, by ring: edge, diagonal, ring2_*),
    matrix (fF, conductor order in ``names``), source, interpolated, and the geometry sources.
    Between grid points every quantity is interpolated in log space (power law in pitch); the
    leave-one-out error of that rule is in validation/fastercap/report.py.
    Raises OutsideTable outside the grid (use :func:`run_hybrid_bond` for exact geometries).
    """
    tab = table or load_table("hybrid_bond")
    fam = tab["families"][family]
    if pad_diameter_um is None:
        ratio = fam.get("nominal", {}).get("pad_ratio")
        if ratio is None:
            raise ValueError(f"family {family} has no nominal pad ratio; give pad_diameter_um")
        pad_diameter_um = ratio * pitch_um
    pts = [p for p in fam["points"] if abs(p["params"]["pad_thickness_um"] - pad_thickness_um) < 1e-9]
    if not pts:
        have = sorted({p["params"]["pad_thickness_um"] for p in fam["points"]})
        raise OutsideTable(f"pad_thickness_um={pad_thickness_um} not tabulated (have {have}); use run_hybrid_bond")
    sub = dict(tab, families={family: dict(fam, points=[
        dict(p, params=dict(p["params"], pad_ratio=p["params"]["pad_diameter_um"] / p["params"]["pitch_um"]))
        for p in pts])})
    q = {"pitch_um": pitch_um, "pad_ratio": pad_diameter_um / pitch_um}
    out = _lookup("hybrid_bond", family, [("pitch_um", math.log), ("pad_ratio", lambda x: x)], q,
                  dielectric, sub)
    out["query"].update(pad_diameter_um=pad_diameter_um, pad_thickness_um=pad_thickness_um)
    return out


def microbump_capacitance(pitch_um: float, bump_diameter_um: Optional[float] = None, *, dielectric,
                          bump_height_um: float, family: str = "bump_only",
                          table: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Centre microbump of a 5x5 array (same return format as :func:`bond_capacitance`).
    ``dielectric`` is the medium filling the stand-off (an underfill name, "vacuum", or eps_r).
    ``bump_diameter_um`` None -> half the pitch only if the table's family declares that nominal."""
    tab = table or load_table("microbump")
    fam = tab["families"][family]
    if bump_diameter_um is None:
        ratio = fam.get("nominal", {}).get("bump_ratio")
        if ratio is None:
            raise ValueError(f"family {family} has no nominal bump ratio; give bump_diameter_um")
        bump_diameter_um = ratio * pitch_um
    pts = [p for p in fam["points"] if abs(p["params"]["bump_height_um"] - bump_height_um) < 1e-9]
    if not pts:
        have = sorted({p["params"]["bump_height_um"] for p in fam["points"]})
        raise OutsideTable(f"bump_height_um={bump_height_um} not tabulated (have {have}); use run_microbump")
    sub = dict(tab, families={family: dict(fam, points=[
        dict(p, params=dict(p["params"], bump_ratio=p["params"]["bump_diameter_um"] / p["params"]["pitch_um"]))
        for p in pts])})
    q = {"pitch_um": pitch_um, "bump_ratio": bump_diameter_um / pitch_um}
    out = _lookup("microbump", family, [("pitch_um", math.log), ("bump_ratio", lambda x: x)], q,
                  dielectric, sub)
    out["query"].update(bump_diameter_um=bump_diameter_um, bump_height_um=bump_height_um)
    return out


def rdl_capacitance_per_mm(width_um: float, *, thickness_um: float, height_um: float, dielectric,
                           space_um: Optional[float] = None, family: str = "microstrip",
                           table: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Per-mm capacitance of the centre of 5 parallel RDL lines (fF/mm): total, to ground, and
    to each neighbour. The table has space = width; other spacings need :func:`run_rdl`.
    Interpolates in log(width), thickness and log(height) inside the grid."""
    if space_um is not None and abs(space_um - width_um) > 1e-9:
        raise OutsideTable("tables are for space == width; use run_rdl for other spacings")
    q = {"width_um": width_um, "thickness_um": thickness_um, "height_um": height_um}
    out = _lookup("interposer_rdl", family,
                  [("width_um", math.log), ("thickness_um", lambda x: x), ("height_um", math.log)],
                  q, dielectric, table)
    return out


# ----------------------------------------------------------------------------------
# Exact solves of a given geometry (when FasterCap is installed)
# ----------------------------------------------------------------------------------

def _exact(g, result, summary, eps_note: str) -> Dict[str, Any]:
    out = dict(summary)
    out.update({
        "matrix": result["matrix"], "names": result["names"], "interpolated": False,
        "source": (f"FasterCap {result['solver']['version']} run on {g.name} "
                   f"(input sha256 {result['input']['sha256'][:12]}, -a{result['solver']['accuracy']}); {eps_note}"),
        "solver": result["solver"], "params": g.params,
    })
    return out


def run_hybrid_bond(*, accuracy: float = 0.001, **geometry) -> Dict[str, Any]:
    """Build :func:`hybrid_bond_geometry` (all its arguments required as there) and solve it."""
    g = hybrid_bond_geometry(**geometry)
    r = run(g, accuracy=accuracy)
    return _exact(g, r, summarize_array(r, geometry.get("n", 5)), f"eps_r = {geometry['eps_r']}")


def run_microbump(*, accuracy: float = 0.001, **geometry) -> Dict[str, Any]:
    g = microbump_geometry(**geometry)
    r = run(g, accuracy=accuracy)
    return _exact(g, r, summarize_array(r, geometry.get("n", 5)), f"eps_underfill = {geometry['eps_underfill']}")


def run_rdl(*, accuracy: float = 0.001, **geometry) -> Dict[str, Any]:
    g = rdl_geometry_2d(**geometry)
    r = run(g, accuracy=accuracy)
    return _exact(g, r, summarize_lines(r, geometry["n_lines"]), f"eps_r = {geometry['eps_r']}")


# ----------------------------------------------------------------------------------
# On-chip routing wires (NanGate45 / FreePDK45 BEOL), data/fastercap/beol_nangate45.json
# ----------------------------------------------------------------------------------

def wire_capacitance_per_mm(layer: str, width_um: float, spacing_um: float, *, environment: str,
                            eps_r: Optional[float] = None, table: Optional[Dict[str, Any]] = None
                            ) -> Dict[str, Any]:
    """Per-mm capacitance of the centre of three parallel wires on ``layer`` ("metal4".."metal8").

    ``environment``: "below" (the layer under it filled, nothing above), "between" (the layers
    under and over it filled; the Cadence capTbl BASIC configuration) or "substrate" (nothing but
    the substrate below). ``eps_r`` None = the stack's sourced permittivity recorded in the table
    (FreePDK45: 2.5). Width and spacing are interpolated (log C, log width, log spacing) inside the
    tabulated grid (1-2x minimum width, 1-5x minimum spacing); outside it raises OutsideTable.
    Returns c_total_fF_per_mm (all other conductors grounded), c_coupling_each_fF_per_mm (to one
    adjacent wire), c_ground_fF_per_mm, the same in fF/um, the 3x3 matrix, source, interpolated.
    """
    tab = table or load_table("beol_nangate45")
    if environment not in tab["environments"]:
        raise KeyError(f"environment {environment!r} not in {sorted(tab['environments'])}")
    pts = [p for p in tab["points"] if p["layer"] == layer and p["environment"] == environment]
    if not pts:
        raise OutsideTable(f"layer {layer!r} not tabulated (have {sorted({p['layer'] for p in tab['points']})})")
    if eps_r is None:
        eps, eps_src = float(tab["eps_r"]["value"]), " ".join(str(tab["eps_r"]["source"]).split())
    else:
        eps, eps_src = float(eps_r), "eps_r supplied by the caller"
    grid = [{"params": {"width_um": p["width_um"], "spacing_um": p["spacing_um"]},
             "summary": p["summary"], "matrix": p["matrix"], "names": p["names"]} for p in pts]
    vals, interpolated, used = _interp(grid, [("width_um", math.log), ("spacing_um", math.log)],
                                       {"width_um": width_um, "spacing_um": spacing_um})
    tot = eps * vals["c_total_fF_per_mm"]
    cc = eps * vals["c_neighbors_fF_per_mm"]["adjacent"]
    gnd = eps * vals["c_ground_fF_per_mm"]
    prov = tab["provenance"]
    return {
        "layer": layer, "environment": environment, "width_um": width_um, "spacing_um": spacing_um,
        "eps_r": eps,
        "c_total_fF_per_mm": tot, "c_coupling_each_fF_per_mm": cc, "c_ground_fF_per_mm": gnd,
        "c_total_fF_per_um": tot / 1000.0, "c_coupling_each_fF_per_um": cc / 1000.0,
        "c_ground_fF_per_um": gnd / 1000.0,
        "matrix": [[eps * x for x in row] for row in vals["matrix"]], "names": vals["names"],
        "interpolated": interpolated,
        "grid_points_used": [u["params"] for u in used],
        "source": (f"FasterCap {prov['tool'].get('version')} 2D field solution of three parallel {layer} lines "
                   f"({environment}), data/fastercap/beol_nangate45.json generated {prov['generated_utc']}; "
                   "stack from the pinned NanGate45 LEF and the "
                   f"FreePDK45 Metal Layers table; solved in vacuum and scaled by eps_r = {eps:g} ({eps_src}); "
                   + ("interpolated between grid points" if interpolated else "exact grid point")),
    }
