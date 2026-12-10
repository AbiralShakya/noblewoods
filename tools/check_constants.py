#!/usr/bin/env python
"""Inventory every numeric constant in the Noble Woods code and presets.

    python tools/check_constants.py --summary
    python tools/check_constants.py --units
    python tools/check_constants.py --guard
    python tools/check_constants.py --format json --paths noblewoods/evaluate.py silicon/tech.py
    python tools/check_constants.py --classify FILE

What is scanned
---------------
* Python (AST): every int/float literal (a leading unary minus is folded in), with
  file:line, the enclosing ``Class.function`` scope, the *role* of the literal
  (``default`` of a function argument, dataclass/class ``field``, ``kwarg`` of a call,
  ``assign`` to a name, ``dictval`` under a key, ``expr`` otherwise), the name it binds
  to, and the trailing / preceding comment.
  Numbers embedded in SPICE / netlist text inside string literals are listed too
  (role ``embedded``).
* YAML (``*/presets/**/*.yaml``): every numeric leaf, including unit-suffixed strings
  such as ``16MiB`` or ``4.096TB/s``, with its dotted path, line, and the ``source:``
  of its *record* (the nearest enclosing mapping that has a ``source`` key; the
  document root's ``source`` only covers scalars directly under the root), and its own
  ``# Q[S<n> <where>]: "<quote>"`` annotations (the real-chip preset convention; the verifier can attribute fields outside a record when its quote report is present).
  Sources may cite ``bib:<key>`` (an optional bibliography) or, in a preset with ``meta.sources``,
  ``S<n>``; both must resolve.

What is skipped (not listed)
----------------------------
* 0, 1, -1, 2 (and 0.0, 1.0, 2.0, 0.5) used as operands of arithmetic / comparisons,
  as subscripts / slices, or as arguments of ``range``/``len``-style builtins.
  The same values *are* listed when they are a default, field, kwarg, assignment
  or dict value, because ``efficiency: float = 1.0`` is how a 100%-busy array hides.
* Literals in docstrings.

Unit conversions (1e-12, 1e9, 8 bits/byte, 1024, ...) in arithmetic are classified
``P`` automatically and are printed once per distinct value by ``--units`` so a wrong
one stands out.

Classes
-------
P physical constant / unit conversion / definition   S sourced (citation checked against its source)
D derived (computed, derivation visible; numerical method; structure)
I declared design input (YAML, ``design:``)          A declared assumption (field in the record's
T test / fixture only                                  ``assumptions:`` with a justification that passes)
F non-model (formatting, plotting, I/O, timeouts, CLI plumbing, accumulators)
M magic: anything else                               ? not yet classified / reviewed

Auto-classification assigns P, T, F or ?. Use ``--classify`` to supply additional
rules. The guard checks Python against the numeric allowlist and verifies YAML
sources and stated assumptions.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import math
import re
import sys
import tokenize
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]

PY_DIRS = ("silicon", "arch", "workloads", "noblewoods", "scripts")
YAML_GLOBS = ("noblewoods/presets/**/*.yaml", "noblewoods/presets/**/*.yml",
              "silicon/presets/**/*.yaml", "silicon/presets/**/*.yml",
              "workloads/presets/**/*.yaml", "workloads/presets/**/*.yml")

# Values that are skipped when they are plain arithmetic operands / indices.
TRIVIAL = {0, 1, -1, 2, 0.5}

# Unit-conversion constants. In arithmetic they are class P; --units lists each once.
UNIT_VALUES: Dict[float, str] = {
    1e-15: "femto", 1e-12: "pico", 1e-9: "nano", 1e-6: "micro", 1e-3: "milli",
    1e3: "kilo", 1e6: "mega", 1e9: "giga", 1e12: "tera", 1e15: "peta", 1e18: "exa",
    1e-18: "atto", 1e-24: "yocto (unit^2 e.g. fF*V)", 1e-21: "zepto",
    1e-30: "1e-30", 1e30: "1e30", 1e21: "zetta", 1e24: "yotta",
    # 100 / 0.01 (percent), 60 / 3600 (time) are NOT auto-classified: as multipliers they are as often model
    # constants (e.g. a 60 ps fit constant) as unit conversions, and an auto-P label would hide them.
    8: "bits per byte", 1024: "binary kilo", 1024 ** 2: "MiB", 1024 ** 3: "GiB",
    1024 ** 4: "TiB", 2 ** 20: "MiB", 2 ** 30: "GiB",
    1000: "kilo", 1e-4: "1e-4 (cm2/um2 ...)", 1e4: "1e4",
    1e-8: "1e-8", 1e8: "1e8", 1e-5: "1e-5", 1e5: "1e5", 1e-7: "1e-7", 1e7: "1e7",
    0.001: "milli", 1e-10: "1e-10", 1e10: "1e10", 1e-11: "1e-11", 1e11: "1e11",
    1e-13: "1e-13", 1e13: "1e13", 1e-14: "1e-14", 1e14: "1e14", 1e-16: "1e-16",
    1e16: "1e16", 1e-17: "1e-17", 1e17: "1e17",
}
# Powers of ten that are *standard* SI steps; others are listed as units but flagged.
SI_STEPS = {1e-24, 1e-21, 1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9, 1e12, 1e15,
            1e18, 1e21, 1e24, 0.001, 1000}

PHYSICAL: Dict[float, str] = {
    1.380649e-23: "Boltzmann constant J/K", 1.38e-23: "Boltzmann constant J/K (rounded)",
    1.602176634e-19: "elementary charge C", 1.602e-19: "elementary charge C (rounded)",
    1.6e-19: "elementary charge C (rounded)", 8.854187817e-12: "vacuum permittivity F/m",
    8.854e-12: "vacuum permittivity F/m (rounded)", 8.85e-12: "vacuum permittivity (rounded)",
    8.854e-18: "vacuum permittivity F/um", 273.15: "0 C in K", 299792458: "speed of light",
    3e8: "speed of light (rounded)", math.pi: "pi", 3.141592653589793: "pi",
    0.025852: "kT/q at 300 K", 0.0259: "kT/q at 300 K (rounded)", 0.02585: "kT/q at 300K",
    1.72e-8: "Cu bulk resistivity ohm*m", 1.68e-8: "Cu bulk resistivity ohm*m",
    0.0172: "Cu bulk resistivity ohm*um", 3.9: "SiO2 relative permittivity",
    11.7: "Si relative permittivity",
}

SIZE_BUILTINS = {"range", "len", "enumerate", "zip", "round", "isinstance", "getattr",
                 "hasattr", "insert", "split", "rsplit",
                 "splitlines", "zfill", "ljust", "rjust", "center", "islice", "reshape",
                 "view", "permute", "transpose", "squeeze", "unsqueeze", "flatten",
                 "argmax", "argmin", "sum", "mean", "std", "cumsum", "sort", "topk",
                 "dim", "size", "shape", "nonzero", "take", "chunk", "repeat"}

FORMAT_KWARGS = {"figsize", "dpi", "fontsize", "linewidth", "lw", "alpha", "s", "ms",
                 "markersize", "pad", "labelpad", "ncol", "zorder", "bbox_to_anchor",
                 "width", "height", "rotation", "indent", "frameon", "framealpha",
                 "markeredgewidth", "mew", "capsize", "elinewidth", "hspace", "wspace",
                 "fontweight", "xytext", "loc", "ha", "va", "timeout", "maxsplit",
                 "stacklevel", "ndigits", "precision", "max_workers", "verbosity",
                 "columnspacing", "handlelength", "borderpad", "bins", "headwidth",
                 "headlength", "shrink", "aspect", "vmin", "vmax", "top", "bottom",
                 "left", "right", "nrows", "ncols", "length", "x", "y", "exist_ok",
                 "pad_inches", "markevery", "levels", "fraction"}
PLOT_FUNC_HINTS = {"subplots", "figure", "plot", "scatter", "bar", "barh", "text",
                   "annotate", "legend", "set_xlim", "set_ylim", "xlim", "ylim",
                   "axhline", "axvline", "fill_between", "savefig", "tight_layout",
                   "subplots_adjust", "set_size_inches", "grid", "set_xticks",
                   "set_yticks", "tick_params", "colorbar", "imshow", "contour",
                   "contourf", "errorbar", "semilogy", "semilogx", "loglog", "hist",
                   "add_subplot", "suptitle", "set_title", "axhspan", "axvspan",
                   "step", "arrow", "set_aspect", "add_patch", "Rectangle",
                   "FancyArrowPatch", "linspace", "logspace", "get_cmap", "cm",
                   "set_position", "twinx", "secondary_yaxis", "set_box_aspect",
                   "pcolormesh", "set_ticks", "set_label_coords", "margins",
                   "label_outer", "set_major_locator", "MaxNLocator", "dump",
                   "dumps", "exit", "sleep", "wait", "run", "check_output", "Popen"}

SPICE_HINT = re.compile(r"\.(tran|meas|param|model|subckt|ends|option|dc|ac|print|control)\b|"
                        r"\bpulse\s*\(|\bpwl\s*\(|\bsin\s*\(|\bvdd\b|\bnmos\b|\bpmos\b|\bbsim",
                        re.I)
SPICE_NUM = re.compile(r"(?<![\w.{])(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
                       r"(meg|[fpnumkg](?![a-z]))?(?=[\s,)=/]|[a-zA-Z]*\b|$)", re.I)
UNIT_STR = re.compile(r"^\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(B|[KMGTP]i?B|[KMGTP]B/s|[GT]bps|Gb/s|[kMGT]?Hz|"
                      r"[munpf]s|[munpf]J|[munpf]F|[mk]?W|mm2|um2|um|nm|mV|V|ohm|C)\s*$")
# numeric with unit suffix in a YAML string value: "16MiB", "4.096TB/s", "1.0 GHz"
YAML_UNIT_NUM = re.compile(r"^\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([A-Za-z%/][A-Za-z0-9/%^*.]*)\s*$")


@dataclass
class Literal:
    file: str
    line: int
    col: int
    value: float
    text: str
    role: str                 # default | field | kwarg | assign | dictval | expr | embedded | yaml
    scope: str                # Class.func or <module>
    name: Optional[str]       # bound name / kwarg / field / dict key / yaml path
    comment: str = ""
    auto: str = "?"           # auto class: P | T | F | ?
    reason: str = ""          # why the auto class / skip was chosen
    source: Optional[str] = None   # YAML record source
    record: Optional[str] = None   # YAML record path
    field: Optional[str] = None    # YAML: path of the leaf relative to its record (e.g. energy_pj_per_mac.int8)
    assumption: Optional[str] = None   # YAML: justification if the field is listed in the record's `assumptions`
    quote: Optional[str] = None        # YAML: the field's own Q[S<n> ...] annotations
    quote_problem: Optional[str] = None   # YAML: why those annotations do not source the field (None = verified)
    cls: str = "?"            # final class after manual classification
    note: str = ""
    fix: str = ""
    severity: int = 0         # 0 (none) .. 5 (moves a headline result)
    legacy: str = ""          # "replaced by <module>" for legacy code

    def key(self) -> str:
        return f"{self.file}:{self.line}"


# ----------------------------------------------------------------------------- helpers

def _num(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _num(node.operand)
        if v is not None:
            return -v if isinstance(node.op, ast.USub) else v
    return None


def _close(a: float, b: float) -> bool:
    if a == b:
        return True
    if a == 0 or b == 0:
        return False
    return math.isclose(a, b, rel_tol=1e-9)


def _lookup(table: Dict[float, str], v: float) -> Optional[str]:
    for k, name in table.items():
        if _close(float(v), float(k)):
            return name
    return None


def _call_name(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def _comments(src: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                out[tok.start[0]] = tok.string.lstrip("#").strip()
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def _comment_for(comments: Dict[int, str], lines: List[str], line: int, end_line: int) -> str:
    parts = []
    # preceding contiguous full-line comments (up to 3)
    pre = []
    ln = line - 1
    while ln >= 1 and len(pre) < 3:
        s = lines[ln - 1].strip()
        if s.startswith("#"):
            pre.append(s.lstrip("#").strip())
            ln -= 1
        else:
            break
    parts.extend(reversed(pre))
    for ln in range(line, end_line + 1):
        c = comments.get(ln)
        if c and not lines[ln - 1].strip().startswith("#"):
            parts.append(c)
    return " | ".join(p for p in parts if p)


class _Scanner(ast.NodeVisitor):
    def __init__(self, relpath: str, src: str):
        self.rel = relpath
        self.src = src
        self.lines = src.splitlines()
        self.comments = _comments(src)
        self.out: List[Literal] = []
        self.scope: List[str] = []
        self.kinds: List[str] = []
        self.parents: Dict[int, ast.AST] = {}
        self.docstrings: set = set()
        self.main_guard_lines: List[Tuple[int, int]] = []
        self.test_scope = relpath.startswith("tests/") or "/tests/" in relpath

    # --- bookkeeping
    def run(self, tree: ast.AST) -> List[Literal]:
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[id(child)] = node
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = getattr(node, "body", [])
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                        and isinstance(body[0].value.value, str):
                    self.docstrings.add(id(body[0].value))
            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and \
                    isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__":
                self.main_guard_lines.append((node.lineno, node.end_lineno or node.lineno))
        self.visit(tree)
        return self.out

    def _scope(self) -> str:
        return ".".join(self.scope) if self.scope else "<module>"

    def visit_ClassDef(self, node):
        for d in node.decorator_list:
            self.visit(d)
        for b in node.bases:
            self.visit(b)
        self.scope.append(node.name)
        self.kinds.append("class")
        for stmt in node.body:
            self.visit(stmt)
        self.kinds.pop()
        self.scope.pop()

    def _visit_func(self, node):
        for d in node.decorator_list:
            self.visit(d)
        # defaults: map to argument names
        args = node.args
        pos = args.posonlyargs + args.args
        for a, d in zip(pos[len(pos) - len(args.defaults):], args.defaults):
            self._defaults(d, f"{node.name}({a.arg}=)", a.arg)
        for a, d in zip(args.kwonlyargs, args.kw_defaults):
            if d is not None:
                self._defaults(d, f"{node.name}({a.arg}=)", a.arg)
        self.scope.append(node.name)
        self.kinds.append("func")
        for stmt in node.body:
            self.visit(stmt)
        self.kinds.pop()
        self.scope.pop()

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def _defaults(self, d: ast.AST, label: str, argname: str):
        fname = label.split("(", 1)[0]
        self.scope.append(fname)
        try:
            for sub in ast.walk(d):
                v = _num(sub)
                if v is not None and not self._is_folded_child(sub):
                    self._emit(sub, v, "default", argname)
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and UNIT_STR.match(sub.value):
                    self._emit(sub, float(UNIT_STR.match(sub.value).group(1)), "default", argname)
        finally:
            self.scope.pop()

    def _is_folded_child(self, node) -> bool:
        p = self.parents.get(id(node))
        return isinstance(p, ast.UnaryOp) and isinstance(p.op, (ast.USub, ast.UAdd)) and \
            isinstance(node, ast.Constant)

    def visit_Lambda(self, node):
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            if id(node) not in self.docstrings:
                self._embedded(node)
            return
        v = _num(node)
        if v is None or self._is_folded_child(node):
            return
        if self._in_default(node):
            return
        self._classify_and_emit(node, v)

    def visit_UnaryOp(self, node):
        v = _num(node)
        if v is not None and isinstance(node.operand, ast.Constant):
            if not self._in_default(node):
                self._classify_and_emit(node, v)
            return
        self.generic_visit(node)

    def visit_JoinedStr(self, node):
        # f-strings: format specs hold ints like :.3f -- not numbers in the AST as Constants,
        # but text parts can hold SPICE numbers.
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                self._embedded(v, fstring_parent=node)
            elif isinstance(v, ast.FormattedValue):
                self.visit(v.value)

    def _in_default(self, node) -> bool:
        # defaults are emitted by _visit_func; avoid double counting
        n = node
        while True:
            p = self.parents.get(id(n))
            if p is None:
                return False
            if isinstance(p, ast.arguments):
                return True
            if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module, ast.ClassDef)):
                return False
            n = p

    # --- context
    def _context(self, node) -> Tuple[str, Optional[str], Optional[ast.AST], List[ast.AST]]:
        """role, bound name, immediate parent, ancestor chain up to the statement."""
        chain: List[ast.AST] = []
        n = node
        while True:
            p = self.parents.get(id(n))
            if p is None:
                break
            chain.append(p)
            if isinstance(p, ast.stmt):
                break
            n = p
        parent = chain[0] if chain else None
        role, name = "expr", None
        # The literal binds to a name only if it is the *direct* value (possibly inside a
        # tuple/list or under a unary minus): `x: float = 1.0`, `f(k=3)`, `{"a": 2}`.
        # Nested in an expression (`a = 2 * b`, `k = 2 if g else 1`) it is role "expr",
        # with the enclosing binding name kept for context.
        direct = True
        child = node
        # d.get(key, 3) / d.setdefault(key, 0.5) / getattr(o, "x", 1.0) / os.environ.get: a default
        if isinstance(parent, ast.Call) and node in parent.args[1:]:
            fn = _call_name(parent)
            if fn in ("get", "setdefault", "pop", "getattr", "req", "opt"):
                key = parent.args[0] if fn != "getattr" else (parent.args[1] if len(parent.args) > 1 else None)
                kname = key.value if isinstance(key, ast.Constant) else None
                return "default", f"{fn}({kname!r})" if kname else fn, parent, chain
        for p in chain:
            if isinstance(p, ast.keyword):
                role, name = ("kwarg" if direct else "expr"), p.arg
                break
            if isinstance(p, ast.Dict):
                hit = False
                for k, v in zip(p.keys, p.values):
                    if v is child:
                        hit = True
                        if direct:
                            role = "dictval"
                        if isinstance(k, ast.Constant):
                            name = str(k.value)
                        break
                if hit:
                    break
                direct = False
                child = p
                continue
            if isinstance(p, (ast.AnnAssign, ast.Assign)):
                in_class = self._scope_is_class()
                if direct:
                    role = "field" if in_class else "assign"
                tgt = p.target if isinstance(p, ast.AnnAssign) else p.targets[0]
                name = _target_name(tgt)
                break
            if isinstance(p, ast.AugAssign):
                role, name = "expr", _target_name(p.target)
                break
            if isinstance(p, ast.Return):
                role = "return" if direct else "expr"
                break
            if not isinstance(p, (ast.Tuple, ast.List, ast.UnaryOp)):
                direct = False
            child = p
        return role, name, parent, chain

    def _scope_is_class(self) -> bool:
        return bool(self.kinds) and self.kinds[-1] == "class"

    def _classify_and_emit(self, node, v):
        role, name, parent, chain = self._context(node)
        auto, reason, skip = self._auto(node, v, role, name, parent, chain)
        if skip:
            return
        self._emit(node, v, role, name, auto, reason)

    def _auto(self, node, v, role, name, parent, chain):
        line = node.lineno
        # test / main-guard code
        if self.test_scope or any(a <= line <= b for a, b in self.main_guard_lines):
            return "T", "test or __main__ code", False
        # array index / slice
        if isinstance(parent, ast.Subscript) and parent.slice is node:
            return "F", "subscript index", True
        if isinstance(parent, ast.Slice):
            return "F", "slice bound", True
        if isinstance(parent, ast.Tuple):
            gp = self.parents.get(id(parent))
            if isinstance(gp, ast.Subscript) and gp.slice is parent:
                return "F", "subscript index", True
        call = next((p for p in chain if isinstance(p, ast.Call)), None)
        cname = _call_name(call) if call is not None else ""
        arithmetic = isinstance(parent, (ast.BinOp, ast.Compare, ast.AugAssign, ast.BoolOp)) or \
            (isinstance(parent, ast.UnaryOp) and not isinstance(node, ast.UnaryOp))
        # trivial values in arithmetic / index / size-builtins
        if any(_close(float(v), t) for t in TRIVIAL):
            if arithmetic or role == "expr" and not isinstance(parent, (ast.Dict, ast.keyword)):
                if role == "expr" or arithmetic:
                    return "F", "trivial 0/1/-1/2 in arithmetic", True
            if cname in SIZE_BUILTINS and isinstance(parent, ast.Call):
                return "F", f"trivial arg of {cname}()", True
        if cname in SIZE_BUILTINS and isinstance(parent, ast.Call) and cname in ("range", "round", "enumerate", "zfill", "split", "rsplit", "islice"):
            return "F", f"argument of {cname}()", False
        if role == "kwarg" and (name in FORMAT_KWARGS) and (cname in PLOT_FUNC_HINTS or
                                                          name in ("timeout", "indent", "stacklevel", "maxsplit", "exist_ok")):
            return "F", f"formatting/I-O kwarg {name}= of {cname}()", False
        if cname in PLOT_FUNC_HINTS and cname not in ("linspace", "logspace", "run"):
            return "F", f"argument of plotting/I-O call {cname}()", False
        if cname in ("exit",):
            return "F", "exit code", False
        scope_parts = self._scope().split(".")
        if any(x.startswith(("format", "_format", "__str__", "__repr__", "_si", "_fmt", "print")) or x == "format"
               for x in scope_parts):
            return "F", "text formatting / printing", False
        if role == "return" and _close(float(v), 0):
            return "F", "returns zero (sentinel / exit code)", False
        if role == "return" and isinstance(v, int) and any(x == "main" or x.startswith("_cmd") for x in scope_parts):
            return "F", "CLI exit code", False
        if role == "default" and name in ("get", "setdefault", "pop") and _close(float(v), 0):
            return "F", "accumulator default dict.get(k, 0)", False
        # 2**k binary prefixes
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Pow) and \
                _num(parent.left) == 2 and parent.right is node and float(v).is_integer() and v > 0 and v % 10 == 0:
            return "P", "binary prefix exponent (2**k)", False
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Pow) and parent.left is node and \
                v == 2 and _num(parent.right) is not None:
            return "P", "binary prefix base (2**k)", False
        # accumulator / counter initialisation inside a function
        if role in ("assign", "kwarg", "dictval") and any(_close(float(v), t) for t in (0,)) and \
                self.kinds and self.kinds[-1] == "func" and role == "assign":
            return "F", "accumulator / counter initialised to 0", False
        phys = _lookup(PHYSICAL, v)
        if phys is not None and abs(v) not in (100, 8):
            return "P", f"physical constant: {phys}", False
        if cname in ("max", "min", "clip", "clamp") and isinstance(parent, ast.Call) and 0 < abs(v) <= 1e-6:
            return "F", f"numerical floor/guard in {cname}()", False
        if isinstance(parent, ast.Compare) and 0 < abs(v) <= 1e-6:
            return "F", "numerical tolerance in comparison", False
        unit = _lookup(UNIT_VALUES, v)
        if unit is not None and role in ("assign", "dictval", "field") and name and \
                (name.isupper() or name.upper() in ("B", "KB", "MB", "GB", "TB", "PB")) and not any(x in name.upper() for x in ("TOL", "EPS")) and \
                abs(v) not in (100,) and any(_close(v, s_) for s_ in SI_STEPS | {8, 1024}):
            return "P", f"named unit constant {name} = {unit}", False
        muldiv = (isinstance(parent, ast.BinOp) and isinstance(parent.op, (ast.Mult, ast.Div, ast.FloorDiv))) or \
            (isinstance(parent, ast.AugAssign) and isinstance(parent.op, (ast.Mult, ast.Div)))
        if unit is not None and muldiv:
            tag = "" if any(_close(v, s) for s in SI_STEPS) else " (non-SI step: check)"
            return "P", f"unit conversion: {unit}{tag}", False
        return "?", "", False

    def _emit(self, node, v, role, name, auto="?", reason=""):
        if role == "default" and auto == "?":
            line = node.lineno
            if self.test_scope or any(a <= line <= b for a, b in self.main_guard_lines):
                auto, reason = "T", "test or __main__ code"
        text = ast.get_source_segment(self.src, node) or repr(v)
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        stmt_line = node.lineno
        self.out.append(Literal(
            file=self.rel, line=node.lineno, col=node.col_offset, value=v, text=text,
            role=role, scope=self._scope(), name=name,
            comment=_comment_for(self.comments, self.lines, stmt_line, end)[:300],
            auto=auto, reason=reason))

    def _embedded(self, node, fstring_parent=None):
        s = node.value
        if s and fstring_parent is None:
            m = UNIT_STR.match(s)
            if m:   # a number hidden in a unit string, e.g. capacity="16MiB", bandwidth="3.35TB/s"
                self.out.append(Literal(
                    file=self.rel, line=node.lineno, col=node.col_offset, value=float(m.group(1)), text=s,
                    role="unitstr", scope=self._scope(), name=None,
                    comment=_comment_for(self.comments, self.lines, node.lineno, node.lineno)[:300],
                    auto="T" if self.test_scope else "?", reason="number inside a unit string"))
                return
        if not s or not SPICE_HINT.search(s):
            return
        base_line = (fstring_parent or node).lineno
        for m in SPICE_NUM.finditer(s):
            txt = m.group(0)
            try:
                v = float(m.group(1))
            except ValueError:
                continue
            if any(_close(v, t) for t in (0, 1, 2)) and not m.group(2):
                continue
            line = base_line + s.count("\n", 0, m.start())
            self.out.append(Literal(
                file=self.rel, line=line, col=0, value=v, text=txt.strip(), role="embedded",
                scope=self._scope(), name=_spice_param(s, m.start()),
                comment=s[max(0, m.start() - 40): m.end() + 20].replace("\n", " ")[:120],
                auto="T" if self.test_scope else "?", reason="number inside SPICE/netlist text"))


def _spice_param(s: str, pos: int) -> Optional[str]:
    m = re.search(r"(\w+)\s*=\s*$", s[max(0, pos - 30):pos])
    return m.group(1) if m else None


def _target_name(t: ast.AST) -> Optional[str]:
    if isinstance(t, ast.Name):
        return t.id
    if isinstance(t, ast.Attribute):
        return t.attr
    if isinstance(t, ast.Subscript):
        sl = t.slice
        if isinstance(sl, ast.Constant):
            return f"[{sl.value!r}]"
        return _target_name(t.value)
    if isinstance(t, (ast.Tuple, ast.List)) and t.elts:
        return ",".join(filter(None, (_target_name(e) for e in t.elts)))
    return None


def scan_python(path: Path, repo: Path = REPO) -> List[Literal]:
    try:
        rel = path.resolve().relative_to(repo).as_posix()
    except ValueError:           # outside the repo (tests, scratch files)
        rel = path.name
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as e:  # an engineer mid-edit: report, don't crash
        return [Literal(file=rel, line=e.lineno or 0, col=0, value=float("nan"), text="<syntax error>",
                        role="error", scope="<module>", name=None, comment=str(e), auto="?",
                        reason="file does not parse")]
    return _Scanner(rel, src).run(tree)


# ----------------------------------------------------------------------------- YAML

def _yaml_num(v: Any) -> Optional[Tuple[float, str]]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v), ""
    if isinstance(v, str):
        m = YAML_UNIT_NUM.match(v)
        if m:
            return float(m.group(1)), m.group(2)
    return None


def scan_yaml(path: Path, repo: Path = REPO) -> List[Literal]:
    import yaml

    rel = _rel_path(path, repo)
    text = path.read_text(encoding="utf-8")
    try:
        root = yaml.compose(text)
    except yaml.YAMLError as e:
        return [Literal(file=rel, line=0, col=0, value=float("nan"), text="<yaml error>", role="error",
                        scope="<yaml>", name=None, comment=str(e)[:200], reason="file does not parse")]
    lines = text.splitlines()
    out: List[Literal] = []
    loader = yaml.SafeLoader("")
    # Quote annotation format: `# Q[S<n> <where>]: "<quote>"` above a value,
    # S<n> declared in meta.sources with the sha256 of the document the quote was checked against.
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        data = None
    declared = declared_sources(data)
    chip = data.get("name") if isinstance(data, dict) else None
    verified = verified_quotes() if declared else set()

    def scalar_value(node):
        try:
            return loader.construct_object(node, deep=True)
        except Exception:
            return node.value

    def mapping_key(node, name: str):
        for k, v in node.value:
            if isinstance(k, yaml.ScalarNode) and k.value == name:
                return v
        return None

    def mapping_source(node) -> Optional[str]:
        v = mapping_key(node, "source")
        return None if v is None else str(scalar_value(v) or "").strip()

    def mapping_assumptions(node) -> Optional[Dict[str, str]]:
        v = mapping_key(node, "assumptions")
        if v is None:
            return None
        d = scalar_value(v)
        if not isinstance(d, dict):
            return {"<malformed>": str(d)}
        return {str(k): ("" if x is None else str(x)).strip() for k, x in d.items()}

    # records: (path, source, assumptions, is_root) for every mapping on the way down
    def walk(node, path: str, records: List[Tuple[str, Optional[str], Optional[Dict[str, str]], bool]]):
        if isinstance(node, yaml.MappingNode):
            src = mapping_source(node)
            asm = mapping_assumptions(node)
            is_root = not records
            recs = records + [(path or "<root>", src, asm, is_root)]
            for k, v in node.value:
                key = k.value if isinstance(k, yaml.ScalarNode) else "?"
                if key in ("source", "assumptions"):
                    continue
                walk(v, f"{path}.{key}" if path else key, recs)
        elif isinstance(node, yaml.SequenceNode):
            for i, v in enumerate(node.value):
                walk(v, f"{path}[{i}]", records)
        elif isinstance(node, yaml.ScalarNode):
            val = scalar_value(node)
            if path.rsplit(".", 1)[-1] in ("name", "tech", "kind", "label", "spectre_section", "path", "sha256",
                                           "nmos", "pmos", "landing_layer", "policy", "topology", "dataflow",
                                           "card_sha256", "card", "simulator"):
                return
            nv = _yaml_num(val)
            if nv is None:
                return
            v, unit = nv
            # record = nearest enclosing mapping with a `source` or `assumptions` key; the document
            # root only covers scalars directly under it
            parent_path = records[-1][0] if records else "<root>"
            rec_path, rec_src, rec_asm = None, None, None
            for rp, rs, ra, is_root in reversed(records):
                if rs is not None or ra is not None:
                    if is_root and rp != parent_path:
                        break
                    rec_path, rec_src, rec_asm = rp, rs, ra
                    break
            rel_field = None
            if rec_path is not None:
                rel_field = path if rec_path == "<root>" else path[len(rec_path):].lstrip(".")
            just = _assumption_for(rel_field, rec_asm) if rec_asm else None
            ln = node.start_mark.line + 1
            raw = lines[ln - 1] if 0 < ln <= len(lines) else ""
            cm = ""
            if "#" in raw:
                cm = raw.split("#", 1)[1].strip()
            quote, quote_pb = _field_quote(lines, ln, declared, chip, verified)
            out.append(Literal(
                file=rel, line=ln, col=node.start_mark.column, value=v,
                text=str(val), role="yaml", scope="<yaml>", name=path, comment=cm,
                auto="?", source=rec_src or None, record=rec_path, field=rel_field, assumption=just,
                quote=quote, quote_problem=quote_pb))

    walk(root, "", [])
    return out


def _assumption_for(rel_field: Optional[str], asm: Optional[Dict[str, str]]) -> Optional[str]:
    """Justification for a leaf if its record lists it in `assumptions`: by exact relative path
    (``energy_pj_per_mac.fp8_e4m3``, ``derive.activity``), by any parent path (``energy_pj_per_mac``
    covers all its keys), by last component, or by an fnmatch glob."""
    from fnmatch import fnmatchcase

    if not rel_field or not asm:
        return None
    parts = rel_field.replace("[", ".[").split(".")
    cands = [".".join(parts[:i]) for i in range(len(parts), 0, -1)] + [parts[-1]]
    for c in cands:
        if c in asm:
            return asm[c]
    for k, v in asm.items():
        if any(ch in k for ch in "*?[") and fnmatchcase(rel_field, k):
            return v
    return None


# ----------------------------------------------------------------------------- source / assumption policy
# Source and assumption policy:
#  (a) a preset numeric field is accepted if its record has a non-empty `source` and the field is not in
#      the record's `assumptions`, or the field is listed in `assumptions` with a justification of substance;
#  (b) a record-level `source` must not be vague and must name a document (title / standard / URL / DOI),
#      a measurement by a named in-repo procedure, a declared design input, or a derivation;
#  (c) Python literals in the new core must be P/T/F or allowlisted (P/D with a justification).

VAGUE_ALWAYS = re.compile(
    r"\b(typical(ly)?|from (the )?literature|literature value|tbd|to be determined|approx\.?|approximate(ly)?|"
    r"ballpark|reasonable|rule of thumb|commonly used|standard value|good enough|should be fine|"
    r"order of magnitude|educated guess|placeholder)\b", re.I)
ADMISSION = re.compile(
    r"\b(assum(e|ed|es|ing|ption|ptions)|unsourced|no source|no citation|estimate[sd]?|uncalibrated|"
    r"guess(ed)?|hand[- ]?(set|typed|picked|estimated?)|legacy|invented|made up|arbitrary)\b", re.I)
PLAN_OR_REASON = re.compile(
    r"\b(replac\w*|measur\w*|calibrat\w*|sweep\w*|swept|cite|citation|derive\w*|fit\w*|re-?fit\w*|"
    r"benchmark\w*|profil\w*|until|plan\w*|will|instead|nsight|dcgm|ncu|spice|ngspice|simulat\w*|"
    r"not published|no published|unpublished|does not publish|do not publish|not disclosed|undisclosed|"
    r"proprietary|no public\w*|no vendor|nobody publishes|not available)\b", re.I)
DOCUMENT = re.compile(
    r"(https?://|www\.|\b[\w.-]+\.(com|org|io|net|edu|dev|biz|gov)\b|\bdoi\b|\b10\.\d{4,}/|arxiv|"
    r"\b(JESD|JEP)\d+|\bJEDEC\b|\bIEEE\b|\bISO\b|\bUCIe\b|\bITRS\b|\bIRDS\b|"
    r"\b(ISSCC|IEDM|ISCA|MICRO|HPCA|ASPLOS|NeurIPS|ICLR|ICML|VLSI|JSSC|TCPMT|TCAD|DAC|ICCAD|ISPASS|IPDPS|"
    r"SC|MLSys|OSDI|SOSP|Hot ?Chips)\b\W{0,3}(19|20)?\d{2}|et al\.|datasheet|whitepaper|white paper|"
    r"programming guide|best practices guide|\bguide\b|\bdocs?\b|documentation|handbook|manual|"
    r"\bTable \d|\bFig(ure)?\.? ?\d|github|\b(NanGate\d*|FreePDK\d*|PTM|ASAP7|SKY130|OpenROAD|COFFE|CACTI|McPAT|"
    r"Accelergy|Timeloop|Ramulator\w*|DRAMSim\w*|SCALE-Sim|ASTRA-sim|nccl-tests)\b|\b[\w-]+/[\w./-]+\.(lef|lib|txt|py|pm|yaml|tcl|json|cfg|sp|scs)\b)",
    re.I)
PROCEDURE = re.compile(r"\b(spice:|measured|silicon\.calibrate|noblewoods calibrate|calibrate_\w+|ngspice|"
                       r"nvbandwidth|babelstream|nsight|dcgm)\b", re.I)
DESIGN = re.compile(r"^\s*design\b|\bdesign( input| choice)?:", re.I)
DERIVED = re.compile(r"\bderived\b|\bderive[sd]? from\b|\bcomputed\b|"
                     r"[\d)]\s*[x*/+-]\s*[\d(].*=|=\s*[\d(][^=]*[x*/+-]\s*[\d(]", re.I)


def justification_problem(text: Optional[str]) -> Optional[str]:
    """Why an `assumptions` justification is not one (None = acceptable)."""
    t = (text or "").strip()
    words = re.findall(r"[A-Za-z0-9][\w.+/%-]*", t)
    if not t:
        return "empty justification"
    if VAGUE_ALWAYS.search(t):
        return f"vague ('{VAGUE_ALWAYS.search(t).group(0)}')"
    if len(words) < 8:
        return f"too short ({len(words)} words; need >= 8 with a replacement plan or a reason no source exists)"
    if not PLAN_OR_REASON.search(t):
        return "no replacement plan and no reason why no source exists"
    if ADMISSION.search(t) and len(words) < 12:
        return f"bare admission ('{ADMISSION.search(t).group(0)}') without enough substance"
    return None


def source_problem(text: Optional[str], declared: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Optional[str]:
    """Why a record-level `source` does not qualify (None = acceptable). ``declared`` is the preset's
    ``meta.sources`` (``declared_sources``): with it, ``S<n>`` in the text are references to it."""
    t = (text or "").strip()
    if not t:
        return "empty source"
    m = VAGUE_ALWAYS.search(t) or ADMISSION.search(t)
    if m:
        return (f"vague or admits it is not a source ('{m.group(0)}'): move the field(s) concerned to the "
                f"record's `assumptions:` with a justification")
    ref_pbs, resolved = source_references(t, declared or {})
    if ref_pbs:
        return "; ".join(ref_pbs)
    if resolved:
        return None
    if DOCUMENT.search(t) or PROCEDURE.search(t):
        return None
    if DESIGN.search(t) and len(t.split()) >= 3:
        return None
    if DERIVED.search(t) and len(t.split()) >= 4:
        return None
    return "names no document (title / standard / URL / DOI), measurement procedure, design input or derivation"


def yaml_field_problem(l: "Literal") -> Optional[str]:
    """Policy (a) for one YAML numeric field: covered by its record's source, sourced by its own
    verified quote annotation (``_field_quote``), or declared in its record's `assumptions`."""
    if l.assumption is not None:
        pb = justification_problem(l.assumption)
        return None if pb is None else f"listed in assumptions but the justification fails: {pb}"
    if l.source:
        return None
    if l.quote and not l.quote_problem:
        return None
    msg = ("no `source:` on its record and not listed in the record's `assumptions:`"
           + (f" (nearest record: {l.record})" if l.record else " (no enclosing record)"))
    return msg + (f"; its quote annotation does not source it: {l.quote_problem}" if l.quote_problem else "")


# ----------------------------------------------------------------------------- source references
# When a source catalog is available, a preset may cite it by reference:
#  * `bib:<key>`: the key must resolve in docs/references.bib (parsed by
#    tools/check_bib.py), with a doi or url, and not be marked `verified = {NO; ...}` (check_bib's rule);
#  * `S<n>` in a preset that declares `meta.sources` :
#    every id must be declared there with a title and a url or doi.
# A dangling or unverifiable reference fails policy (b) even when the rest of the text names a document.
# A numeric field outside every record is sourced by its own quote annotation, `# Q[S<n> <where>]: "<quote>"`
# directly above it , when the verifier's report
# (data/presets_real/quote_check.json) records that quote as found in the document whose sha256 the preset
# declares for S<n>. Nothing else in a comment counts: a DERIVED note alone needs a record source.

BIB_PATH = REPO / "docs" / "references.bib"
CHECK_BIB_PATH = REPO / "tools" / "check_bib.py"
VERIFY_QUOTES_PATH = REPO / "validation" / "presets_real" / "verify_quotes.py"
QUOTE_REPORT_PATH = REPO / "data" / "presets_real" / "quote_check.json"
SOURCE_ID = re.compile(r"\bS\d+\b")
_SIBLINGS: Dict[str, Any] = {}
_BIB_CACHE: Dict[Tuple[str, int], Dict[str, Dict[str, str]]] = {}
_QUOTE_CACHE: Dict[Tuple[str, int], set] = {}


def _sibling(path: Path) -> Optional[Any]:
    """A repository script loaded by path (tools/check_bib.py, validation/presets_real/verify_quotes.py),
    so the guard uses their parsers rather than copies; None if the file is missing."""
    import importlib.util

    key = str(path)
    if key not in _SIBLINGS:
        if not path.exists():
            return None
        name = "nw_check_" + path.stem
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod          # dataclasses in the module need it registered
        spec.loader.exec_module(mod)     # type: ignore[union-attr]
        _SIBLINGS[key] = mod
    return _SIBLINGS[key]


def bib_entries(path: Optional[Path] = None) -> Optional[Dict[str, Dict[str, str]]]:
    """docs/references.bib: key (lower case, as BibTeX compares keys) -> fields; None if unreadable."""
    path = Path(path or BIB_PATH)
    cb = _sibling(CHECK_BIB_PATH)
    if cb is None or not path.exists():
        return None
    k = (str(path), path.stat().st_mtime_ns)
    if k not in _BIB_CACHE:
        _BIB_CACHE[k] = {e.key.lower(): e.fields for e in cb.parse_bib(path.read_text(encoding="utf-8"))}
    return _BIB_CACHE[k]


def bib_problem(key: str) -> Optional[str]:
    """Why ``bib:<key>`` does not name a checked document (None = it does)."""
    ents = bib_entries()
    where = _rel_path(BIB_PATH)
    if ents is None:
        return f"cannot resolve bib:{key} ({where} or {_rel_path(CHECK_BIB_PATH)} is missing)"
    e = ents.get(key.lower())
    if e is None:
        return f"cites bib:{key}, which is not in {where}"
    if not (e.get("doi") or e.get("url")):
        return f"bib:{key} has neither a doi nor a url in {where}"
    ver = e.get("verified", "")
    if not ver or ver.upper().startswith("NO"):
        return f"bib:{key} is not verified in {where} (verified = {{{ver[:60]}}}): the reference itself is unchecked"
    return None


def declared_sources(data: Any) -> Dict[str, Dict[str, Any]]:
    """``meta.sources`` of a preset using named sources (``S<n>: {title, url, retrieved,
    sha256, kind}``); empty for presets that do not."""
    meta = data.get("meta") if isinstance(data, dict) else None
    srcs = meta.get("sources") if isinstance(meta, dict) else None
    if not isinstance(srcs, dict):
        return {}
    return {str(k): (v if isinstance(v, dict) else {}) for k, v in srcs.items() if re.fullmatch(r"S\d+", str(k))}


def _names_document(d: Mapping[str, Any]) -> bool:
    return bool(str(d.get("title") or "").strip()) and bool(
        re.match(r"https?://\S", str(d.get("url") or "")) or re.match(r"(doi:\s*)?10\.\d{4,}/\S", str(d.get("doi") or "")))


def source_references(text: str, declared: Mapping[str, Mapping[str, Any]]) -> Tuple[List[str], int]:
    """(problems, number of resolved references) for the ``bib:`` and ``S<n>`` references in a source."""
    cb = _sibling(CHECK_BIB_PATH)
    bib_re = cb.BIBREF_RE if cb is not None else re.compile(r"\bbib:([A-Za-z0-9_][\w:.\-]*\w)")
    pbs: List[str] = []
    ok = 0
    for key in dict.fromkeys(m.group(1) for m in bib_re.finditer(text)):
        pb = bib_problem(key)
        if pb:
            pbs.append(pb)
        else:
            ok += 1
    if declared:
        for sid in dict.fromkeys(m.group(0) for m in SOURCE_ID.finditer(text)):
            d = declared.get(sid)
            if d is None:
                pbs.append(f"references {sid}, which meta.sources does not declare")
            elif not _names_document(d):
                pbs.append(f"meta.sources.{sid} names no document (it needs a title and a url or doi)")
            else:
                ok += 1
    return pbs, ok


def verified_quotes(path: Optional[Path] = None) -> set:
    """(chip, source id, quote, document sha256) of each quote the verifier
    recorded as found in a cached document whose sha256 matched the one the preset declared then."""
    path = Path(path or QUOTE_REPORT_PATH)
    if not path.exists():
        return set()
    k = (str(path), path.stat().st_mtime_ns)
    if k not in _QUOTE_CACHE:
        found = set()
        for r in (json.loads(path.read_text(encoding="utf-8")).get("reports") or []):
            srcs = r.get("sources") or {}
            for q in r.get("quotes") or []:
                s = srcs.get(q.get("sid")) or {}
                if q.get("status") == "found" and s.get("sha256_match") and s.get("declared_sha256"):
                    found.add((r.get("chip"), q["sid"], q["quote"], s["declared_sha256"]))
        _QUOTE_CACHE[k] = found
    return _QUOTE_CACHE[k]


def _attached_comments(lines: Sequence[str], ln: int) -> List[str]:
    """The notes of the key on line ``ln`` (1-based): the comment block directly above it (blank lines
    skipped) and the line itself (trailing comment)."""
    out: List[str] = []
    i = ln - 2
    while i >= 0:
        s = lines[i].strip()
        if s.startswith("#"):
            out.append(s)
        elif s:
            break
        i -= 1
    out.reverse()
    if 0 < ln <= len(lines):
        out.append(lines[ln - 1])
    return out


def _field_quote(lines: Sequence[str], ln: int, declared: Mapping[str, Mapping[str, Any]], chip: Optional[str],
                 verified: set) -> Tuple[Optional[str], Optional[str]]:
    """(the field's Q[...] annotations, why they do not source it or None) for the value on line ``ln``.
    Every attached annotation must parse in the verifier's form, cite a declared source, and be recorded as
    found for that source's declared sha256."""
    vq = _sibling(VERIFY_QUOTES_PATH)
    qre = getattr(vq, "QUOTE_RE", None)
    quotes: List[str] = []
    pbs: List[str] = []
    for c in _attached_comments(lines, ln):
        m = qre.search(c) if qre is not None else None
        if m is None:
            if re.search(r"#\s*Q\[", c):
                pbs.append(f"annotation {c.strip()[:50]!r} is not in the form "
                           f"{_rel_path(VERIFY_QUOTES_PATH)} checks (# Q[S<n> <where>]: \"<quote>\")")
            continue
        sid, tag = m["sid"], f"Q[{m['sid']}{m['loc']}]"
        quotes.append(tag)
        d = declared.get(sid)
        if d is None:
            pbs.append(f"{tag} cites a source meta.sources does not declare")
        elif (chip, sid, m["q"], str(d.get("sha256") or "")) not in verified:
            pbs.append(f"{tag} is not recorded as found in the document with the declared sha256 "
                       f"({_rel_path(QUOTE_REPORT_PATH)}; run {_rel_path(VERIFY_QUOTES_PATH)} --json "
                       f"{_rel_path(QUOTE_REPORT_PATH)})")
    return (", ".join(quotes) or None), ("; ".join(pbs) or None)


# ----------------------------------------------------------------------------- (d) derivable fields
# A derivable field requires a derivation (a `derive:` block or a source citing the
# layer) or its justification names the layer and says why the derivation does not apply, in one sentence.
# Each rule is narrow: a record kind, the fields that layer produces for it, and the condition under which the
# layer can run (a silicon tech card for the process-bound layers; a simulated DRAM standard for Ramulator).

DERIVE_YAML_GLOBS = ("experiments/*.yaml", "experiments/systems/*.yaml")   # besides every preset YAML

# Ramulator's MemoryLevel.technology values (noblewoods.backends.ramulator.TECHNOLOGIES) plus sedram_level();
# tests/test_assumptions_guard.py checks this list against the module.
RAMULATOR_TECHNOLOGIES = ("hbm2", "hbm2e", "hbm3", "hbm3e", "ddr5", "lpddr5", "lpddr5x", "sedram")

# layer -> (module that must exist, alias regex used in sources/justifications, needs a tech card, how to derive)
DERIVING_LAYERS: Dict[str, Tuple[str, str, bool, str]] = {
    "silicon.links": ("silicon/links.py", r"silicon[./ ]links|characteri[sz]e_link", True,
                      "a `derive:` block on the link (silicon.links.characterize_link); an Interconnect names the "
                      "derived link with `link:`"),
    "fastercap": ("noblewoods/backends/fastercap.py", r"fastercap", False,
                  "noblewoods.backends.fastercap (bond / microbump / RDL tables or run_*)"),
    "openram": ("noblewoods/backends/openram.py", r"openram", True, "noblewoods.backends.openram.sram_level"),
    "ramulator": ("noblewoods/backends/ramulator.py", r"ramulator", False,
                  "noblewoods.backends.ramulator.emit_memory_level / sedram_level"),
    "openroad": ("noblewoods/backends/openroad.py", r"openroad", True,
                 "noblewoods.backends.openroad.array_estimate / emit_yaml"),
    "hotspot": ("noblewoods/backends/hotspot.py", r"hotspot", True,
                "thermal.model hotspot with package.thermal_stack (noblewoods.backends.hotspot)"),
}
_CAP_FIELD = re.compile(r"(^|_)c(_|$)|^coupling_fraction$")
# record kind -> [(field test, layer)]; a key's first dotted part is the field (energy_pj_per_mac.int8 -> energy_pj_per_mac)
DERIVABLE_FIELDS: Dict[str, List[Tuple[Any, str]]] = {
    "link": [({"energy_pj_per_bit", "fixed_pj_per_bit", "switching_pj_per_toggle", "leakage_w_per_lane",
               "lane_rate_gbps", "latency_ns", "bandwidth"}, "silicon.links")],
    "interconnect": [({"link_bandwidth", "link_bandwidth_bytes_per_s", "energy_pj_per_bit", "latency_us"},
                      "silicon.links")],
    "bond": [(_CAP_FIELD, "fastercap")],
    "sram": [({"energy_pj_per_bit", "area_mm2", "leakage_w"}, "openram")],
    "dram": [({"stream_efficiency", "random_access_efficiency", "energy_pj_per_bit"}, "ramulator")],
    "systolic": [({"energy_pj_per_mac", "area_mm2", "leakage_w", "freq_ghz", "weight_load_pj_per_pe"}, "openroad")],
    "thermal": [({"max_w_per_mm2"}, "hotspot")],
}
NOT_APPLICABLE = re.compile(
    r"\b(cannot|can ?not|can't|does not|doesn't|do not|don't|is not|isn't|are not|not (applicable|modell?ed|"
    r"supported|covered|characteri[sz]ed)|no (model|standard|table|card|platform|geometry|stack|"
    r"characteri[sz]ation)|has no|have no|outside|unsupported|beyond)\b", re.I)


def _record_kind(parts: Sequence[str], node: Mapping[str, Any]) -> Optional[str]:
    """Kind of the record at ``parts`` (path keys, list items as 'memory[0]') for DERIVABLE_FIELDS."""
    last = parts[-1] if parts else ""
    base = last.split("[", 1)[0]
    parent = parts[-2].split("[", 1)[0] if len(parts) > 1 else ""
    if parent == "links":
        return "link"
    if base == "interconnect":
        return "interconnect"
    if (parent == "vertical" and base in ("hybrid_bond", "microbump")) or base == "interposer":
        return "bond"
    if base == "memory" and last != base or parent == "memory":
        tech = str(node.get("technology") or "").lower()
        return "sram" if tech == "sram" else "dram" if tech in RAMULATOR_TECHNOLOGIES else None
    if base == "compute" and last != base or parent == "compute":
        return "systolic" if node.get("kind") == "systolic" else None
    if base == "thermal":
        return "thermal"
    return None


def _has_tech_card(rel: str, data: Mapping[str, Any], repo: Path, path: Optional[Path] = None) -> bool:
    """Process-bound layers run on a silicon tech card: silicon/presets themselves, presets whose `tech` names a
    card in silicon/presets, and experiment patches (applied to the tile presets, which name one)."""
    if rel.startswith("silicon/presets/"):
        return True
    if "tech" not in data:
        return rel.startswith("experiments/") or (path is not None and "experiments" in path.parts)
    t = str(data.get("tech") or "").strip()
    return bool(t) and (repo / "silicon" / "presets" / f"{t}.yaml").exists()


def derivable_assumption_messages(p: Path, repo: Path = REPO) -> List[str]:
    """Policy (d) for one YAML file: `assumptions` entries on fields a Noble Woods layer derives."""
    import yaml
    from fnmatch import fnmatchcase

    rel = _rel_path(p, repo)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return []
    if not isinstance(data, dict):
        return []
    card = _has_tech_card(rel, data, repo, Path(p).resolve())
    out: List[str] = []

    def walk(node: Any, parts: List[str]) -> None:
        if isinstance(node, dict):
            asm = node.get("assumptions")
            kind = _record_kind(parts, node) if isinstance(asm, dict) else None
            for key, why in (asm.items() if kind else ()):
                key = str(key)
                # a glob key ('*', 'c_*') declares every field of the record it matches
                fields = ([f for f in map(str, node) if f not in ("source", "assumptions", "name")
                           and fnmatchcase(f, key)] if any(ch in key for ch in "*?[") else [key.split(".", 1)[0]])
                for test, layer in DERIVABLE_FIELDS[kind]:
                    hit = [f for f in fields if (test.search(f) if hasattr(test, "search") else f in test)]
                    if not hit:
                        continue
                    module, alias, needs_card, how = DERIVING_LAYERS[layer]
                    if not (repo / module).exists() or (needs_card and not card):
                        continue
                    names = re.compile(alias, re.I)
                    if "derive" in node or names.search(str(node.get("source") or "")):
                        continue      # the record was derived by that layer: its assumptions describe the derivation
                    if any(names.search(s) and NOT_APPLICABLE.search(s)
                           for s in re.split(r"[.;]\s+|\n", str(why or ""))):
                        continue      # the justification says why the derivation does not apply
                    what = "" if hit == [key.split(".", 1)[0]] else f" (covers {', '.join(hit)})"
                    out.append(f"{rel} (d) record `{'.'.join(parts) or '<root>'}`: assumptions[{key!r}]{what} declares "
                               f"a value {layer} derives ({how}); derive it, or say in the justification why {layer} "
                               f"does not apply")
            for k, v in node.items():
                if k != "assumptions":
                    walk(v, parts + [str(k)])
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, (parts[:-1] + [f"{parts[-1]}[{i}]"]) if parts else [f"[{i}]"])

    walk(data, [])
    return out


def derive_check_files(repo: Path = REPO) -> List[Path]:
    """Files policy (d) covers: every preset YAML plus experiment YAMLs and their system patches."""
    _, ym = guard_files(repo)
    extra: List[Path] = []
    for g in DERIVE_YAML_GLOBS:
        extra += sorted(repo.glob(g))
    return sorted(set(ym) | set(extra))


# ----------------------------------------------------------------------------- discovery

def discover(paths: Optional[Sequence[str]] = None, repo: Path = REPO) -> Tuple[List[Path], List[Path]]:
    if paths:
        py, ym = [], []
        for p in paths:
            pp = (repo / p) if not Path(p).is_absolute() else Path(p)
            if pp.is_dir():
                py += sorted(pp.rglob("*.py"))
                ym += sorted(pp.rglob("*.yaml")) + sorted(pp.rglob("*.yml"))
            elif pp.suffix == ".py" and pp.exists():
                py.append(pp)
            elif pp.suffix in (".yaml", ".yml") and pp.exists():
                ym.append(pp)
        return py, ym
    py: List[Path] = []
    for d in PY_DIRS:
        py += sorted((repo / d).rglob("*.py"))
    ym: List[Path] = []
    for g in YAML_GLOBS:
        ym += sorted(repo.glob(g))
    py = [p for p in py if "__pycache__" not in p.parts]
    return py, sorted(set(ym))


def scan(paths: Optional[Sequence[str]] = None, repo: Path = REPO) -> List[Literal]:
    py, ym = discover(paths, repo)
    out: List[Literal] = []
    for p in py:
        out += scan_python(p, repo)
    for p in ym:
        out += scan_yaml(p, repo)
    return out


# ----------------------------------------------------------------------------- classification

def _match(entry: Dict[str, Any], lit: Literal) -> bool:
    """Entries match by file / scope / name globs (fnmatch), optional value(s), role, line."""
    from fnmatch import fnmatchcase

    f = entry.get("file")
    if f and not fnmatchcase(lit.file, f):
        return False
    if "line" in entry and int(entry["line"]) != lit.line:
        return False
    sc = entry.get("scope")
    if sc and not fnmatchcase(lit.scope, sc):
        return False
    nm = entry.get("name")
    # YAML list indices are written compute(0) in rules ("[" is an fnmatch class)
    if nm and not fnmatchcase(str(lit.name).replace("[", "(").replace("]", ")"), nm):
        return False
    if "role" in entry:
        roles = entry["role"] if isinstance(entry["role"], list) else [entry["role"]]
        if lit.role not in roles:
            return False
    if "value" in entry:
        vals = entry["value"] if isinstance(entry["value"], list) else [entry["value"]]
        if not any(_close(float(v), float(lit.value)) for v in vals):
            return False
    if "value_lt" in entry and not float(lit.value) < float(entry["value_lt"]):
        return False
    if "source_has" in entry and entry["source_has"].lower() not in (lit.source or "").lower():
        return False
    return True


def load_entries(path: Path) -> List[Dict[str, Any]]:
    import yaml

    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text()) or {}
    return list(data.get("entries", data if isinstance(data, list) else []))


def apply_classification(lits: List[Literal], entries: List[Dict[str, Any]]) -> None:
    for lit in lits:
        lit.cls = lit.auto
        for e in entries:
            if _match(e, lit):
                lit.cls = e.get("class", lit.cls)
                lit.note = e.get("note", e.get("justification", ""))
                lit.fix = e.get("fix", "")
                lit.severity = int(e.get("severity", 0))
                lit.legacy = e.get("legacy", "")
                break


# ----------------------------------------------------------------------------- reports

def _dir(f: str) -> str:
    parts = f.split("/")
    if parts[0] in ("noblewoods",) and len(parts) > 2:
        return "/".join(parts[:2]) + "/"
    return parts[0] + "/"


def summary(lits: List[Literal]) -> str:
    by_dir: Dict[str, Counter] = defaultdict(Counter)
    tot = Counter()
    for l in lits:
        by_dir[_dir(l.file)][l.cls] += 1
        tot[l.cls] += 1
    classes = ["P", "S", "D", "I", "A", "T", "F", "M", "?"]
    rows = ["| directory | " + " | ".join(classes) + " | total |",
            "|---|" + "---|" * (len(classes) + 1)]
    for d in sorted(by_dir):
        c = by_dir[d]
        rows.append(f"| {d} | " + " | ".join(str(c[k]) for k in classes) + f" | {sum(c.values())} |")
    rows.append("| **all** | " + " | ".join(f"**{tot[k]}**" for k in classes) + f" | **{sum(tot.values())}** |")
    return "\n".join(rows)


def units_table(lits: List[Literal]) -> str:
    groups: Dict[str, List[Literal]] = defaultdict(list)
    for l in lits:
        if l.auto == "P":
            groups[f"{l.value:g} ({l.reason.split(': ', 1)[-1]})"].append(l)
    rows = ["| constant | uses | first use |", "|---|---|---|"]
    for k in sorted(groups, key=lambda s: float(s.split()[0])):
        g = groups[k]
        rows.append(f"| {k} | {len(g)} | {g[0].file}:{g[0].line} `{g[0].scope}` |")
    return "\n".join(rows)


def table(lits: List[Literal]) -> str:
    out = []
    for l in lits:
        extra = f" src={'Y' if l.source else 'N'} rec={l.record}" if l.role == "yaml" else ""
        out.append(f"{l.file}:{l.line}\t{l.cls}{l.severity or ''}\t{l.role}\t{l.scope}\t{l.name}\t{l.text}\t"
                   f"{l.reason}{extra}\t# {l.comment}\t{l.note}\t{l.legacy}")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", nargs="*", help="files/dirs relative to the repo (default: repository source and presets)")
    ap.add_argument("--format", choices=["tsv", "json"], default="tsv")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--units", action="store_true")
    ap.add_argument("--classify", action="append", default=[],
                    help="YAML with `entries:` (file/scope/name/value -> class, note, fix); repeatable")
    ap.add_argument("--only", help="only print these classes, e.g. M? ")
    ap.add_argument("--min-sev", type=int, default=0)
    ap.add_argument("--all", action="store_true",
                    help="also list unit conversions in the main table (by default they appear once each in --units)")
    a = ap.parse_args(argv)
    lits = scan(a.paths)
    entries = [entry for path in a.classify for entry in load_entries(Path(path))]
    apply_classification(lits, entries)
    lits = [l for l in lits if l.severity >= a.min_sev]
    if not (a.all or a.units or a.summary):
        lits = [l for l in lits if not (l.auto == "P" and l.reason.startswith(
            ("unit conversion", "named unit constant", "binary prefix")))]
    if a.only:
        lits = [l for l in lits if l.cls in a.only]
    if a.summary:
        print(summary(lits))
    elif a.units:
        print(units_table(lits))
    elif a.format == "json":
        print(json.dumps([asdict(l) for l in lits], indent=1, default=str))
    else:
        print(table(lits))
    return 0



# =============================================================================
# Python files the guard (tests/test_assumptions_guard.py) checks; YAML: every preset.
GUARD_PY = ("noblewoods/*.py", "noblewoods/mappers/*.py", "noblewoods/backends/*.py", "silicon/links.py", "silicon/tech.py",
            "workloads/hf.py", "workloads/builders.py", "workloads/adapters.py")
GUARD_YAML = YAML_GLOBS
ALLOWLIST_PATH = REPO / "tools" / "constants_allowlist.yaml"


def guard_files(repo: Path = REPO) -> Tuple[List[Path], List[Path]]:
    """Guard scope that exists right now (files not written yet are skipped)."""
    py: List[Path] = []
    for g in GUARD_PY:
        py += sorted(p for p in repo.glob(g) if p.is_file() and "__pycache__" not in p.parts)
    ym: List[Path] = []
    for g in GUARD_YAML:
        ym += sorted(repo.glob(g))
    return sorted(set(py)), sorted(set(ym))


def guard_violations(repo: Path = REPO, allow_path: Path = ALLOWLIST_PATH) -> Dict[str, List[str]]:
    """file -> messages, per the guard policy: (a) YAML field neither covered by its record's source nor
    declared in `assumptions` with a justification of substance; (b) record-level source vague or naming no
    document; (c) new-core Python literal not P/T/F and not allowlisted; (d) an `assumptions` entry on a field a
    Noble Woods layer derives (presets, experiments/*.yaml, experiments/systems/*.yaml)."""
    py, ym = guard_files(repo)
    allow = [e for e in load_entries(allow_path) if e.get("class") in ("P", "D")]
    out: Dict[str, List[str]] = defaultdict(list)
    for p in ym:
        for m in yaml_policy_messages(p, repo):
            out[_rel_path(p, repo)].append(m)
    for p in derive_check_files(repo):
        for m in derivable_assumption_messages(p, repo):
            out[_rel_path(p, repo)].append(m)
    for p in py:
        for l in scan_python(p, repo):
            if l.role == "error":
                out[l.file].append(f"{l.file}:{l.line} does not parse: {l.comment}")
                continue
            if l.auto in ("P", "T", "F"):
                continue
            if any(_match(e, l) for e in allow):
                continue
            out[l.file].append(f"{l.file}:{l.line} (c) {l.text} ({l.role} {l.name or ''} in {l.scope})"
                               + (f"  # {l.comment[:80]}" if l.comment else ""))
    return dict(out)


def _rel_path(p: Path, repo: Path = REPO) -> str:
    try:
        return p.resolve().relative_to(repo).as_posix()
    except ValueError:
        return p.name


def _unknown_assumption_keys(p: Path, lits: List["Literal"]) -> List[str]:
    """`assumptions:` keys that match no field of their record (a typo would otherwise leave the real field
    silently covered by the record's source). A key may name a numeric field (judged with that field by
    ``yaml_field_problem``) or a non-numeric key present in the record (an enum such as `location` or
    `fold_pipelining`, a list such as `staged_through`): that declaration's justification is judged here."""
    import yaml
    from fnmatch import fnmatchcase

    try:
        data = yaml.safe_load(p.read_text())
    except Exception:
        return []
    out: List[str] = []
    fields_by_rec: Dict[str, List[str]] = defaultdict(list)
    for l in lits:
        if l.record and l.field:
            fields_by_rec[l.record].append(l.field)

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            asm = node.get("assumptions")
            rec = path or "<root>"
            if isinstance(asm, dict):
                fields = fields_by_rec.get(rec, [])
                for k, why in asm.items():
                    k = str(k)
                    ok = any(f == k or f.startswith(k + ".") or f.startswith(k + "[") or f.rsplit(".", 1)[-1] == k
                             or (any(c in k for c in "*?[") and fnmatchcase(f, k)) for f in fields)
                    if ok:
                        continue
                    if k in node and k not in ("source", "assumptions"):
                        pb = justification_problem("" if why is None else str(why))
                        if pb:
                            out.append(f"{_rel_path(p)} (a) record `{rec}`: assumptions[{k!r}] (a non-numeric "
                                       f"field) has a justification that fails: {pb}")
                        continue
                    out.append(f"{_rel_path(p)} (a) record `{rec}`: assumptions key {k!r} matches no field of the "
                               f"record (typo?)")
            for k, v in node.items():
                if k not in ("assumptions", "source"):
                    walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(data, "")
    return out


def yaml_policy_messages(p: Path, repo: Path = REPO, part: str = "ab") -> List[str]:
    """Policy (a) and/or (b) failures for one preset YAML."""
    import yaml

    lits = scan_yaml(p, repo)
    try:
        declared = declared_sources(yaml.safe_load(p.read_text(encoding="utf-8")))
    except yaml.YAMLError:
        declared = {}
    msgs: List[str] = []
    seen = set()
    for l in lits:
        if l.role == "error":
            msgs.append(f"{l.file}: does not parse: {l.comment}")
            continue
        if "a" in part:
            pb = yaml_field_problem(l)
            if pb:
                msgs.append(f"{l.file}:{l.line} (a) {l.name} = {l.text}: {pb}")
        if "b" in part and l.source and l.record not in seen:
            seen.add(l.record)
            # a record's source is judged if it covers at least one field (not all fields declared)
            if any(x.record == l.record and x.assumption is None for x in lits):
                spb = source_problem(l.source, declared)
                if spb:
                    msgs.append(f"{l.file}:{l.line} (b) record `{l.record}`: {spb}")
    if "a" in part:
        msgs += _unknown_assumption_keys(p, lits)
    return msgs


if __name__ == "__main__":
    if "--guard" in sys.argv:
        v = guard_violations()
        for f in sorted(v):
            print(f"== {f}: {len(v[f])}")
            for m in v[f]:
                print("  " + m)
        sys.exit(1 if v else 0)
    sys.exit(main())
