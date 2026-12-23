"""Turn a hardware datasheet or a kernel/model description into workbench inputs.

* Hardware (PDF, Markdown, text): a ``vlsr.rates/1`` document. Every number the document states is a
  ``published`` (or ``derived``, with its arithmetic) evidence entry whose location quotes the document verbatim;
  everything the document does not state is a ``default_assumption`` that is also listed in ``gaps`` with the value
  used and why, so nothing is filled silently.
* Kernel or model (Hugging Face ``config.json``, Python, Triton, CUDA, JSON): a workload, either the model config
  itself (which the evaluator reads directly) or a custom-workload JSON skeleton, with an ``op_graph`` checklist of
  what was detected and what still needs a shape.

A deterministic extractor (regular expressions, JSON parsing) always runs; a language-model extractor is used on top
when an API key is supplied, and its values are kept only where they quote the document.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

HARDWARE_EXT = {".pdf", ".md", ".markdown", ".txt", ".rst", ".html", ".htm"}
KERNEL_EXT = {".py", ".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp", ".triton", ".ptx", ".mlir"}
VECTOR_OPS = ("fma", "mul", "add", "compare", "exp", "reduce", "div", "convert", "rsqrt", "rotate", "max", "select",
              "sqrt", "int_add", "int_to_float")

# Limits on what one document may cost. A datasheet, model config or kernel source is far below every one of them.
MAX_DOCUMENT_CHARS = 2_000_000      # text left after the markup is stripped
MAX_LINE_CHARS = 4000               # the part of one line the patterns read
MAX_DETECTED_OPS = 500              # operations recognized in one kernel source
MAX_WORKLOAD_OPS = 5000             # operations in one custom workload
MAX_JSON_DEPTH = 32
MAX_OUTPUT_CHARS = 4_000_000        # the configuration handed back
MAX_PDF_PAGES = 2000
MAX_JSON_INTEGER = 10 ** 30         # above any count of bytes or operations a model or workload states
MAX_NAME_CHARS = 120
PDF_TIMEOUT_S = 45                  # below the server's limit on one extraction, so the reader learns why
# What YAML and terminals cannot carry: control characters, unpaired surrogates and the two non-characters.
_UNPRINTABLE = re.compile("[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f\ud800-\udfff\ufeff\ufffe\uffff]")
_BIDI = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")     # reorder the text around them


class ExtractError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------------------
# Reading documents
# ----------------------------------------------------------------------------------------------------------------

def safe_filename(name: Optional[str], default: str = "upload") -> str:
    """The last component of an uploaded file's name, as one short printable line: it is quoted in citations."""
    name = re.split(r"[\\/]", str(name or ""))[-1]
    name = re.sub(r"\s+", " ", _BIDI.sub("", _UNPRINTABLE.sub("", name))).strip()
    if len(name) > MAX_NAME_CHARS:
        suffix = Path(name).suffix[:12]
        name = name[:MAX_NAME_CHARS - len(suffix)] + suffix
    return default if name in ("", ".", "..") else name


def _printable(text: str) -> str:
    return _UNPRINTABLE.sub("", text.replace("\x0b", "\n").replace("\x0c", "\n"))


def document_text(data: bytes, filename: str) -> Tuple[str, List[Tuple[int, str]]]:
    """Plain text and (page, line) pairs. PDFs keep their page numbers for citations."""
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".pdf" or data[:5] == b"%PDF-":
        pages = [_printable(page) for page in _pdf_pages(data)]
        lines = [(index + 1, line) for index, page in enumerate(pages) for line in page.splitlines()]
        return "\n".join(pages), lines
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    text = _printable(data.decode(encoding, errors="replace"))
    if suffix in (".html", ".htm") or re.search(r"<(table|html|body)\b", text[:2000], re.I):
        text = re.sub(r"</(td|th)>", " | ", text, flags=re.I)
        text = re.sub(r"<br\s*/?>|</(tr|p|div|li|h\d)>", "\n", text, flags=re.I)
        text = re.sub(r"<[^<>]+>", " ", text)      # stops at the next "<", so a run of "<" stays linear
    return text, [(0, line) for line in text.splitlines()]


def _pdf_pages(data: bytes) -> List[str]:
    try:
        from pypdf import PdfReader  # type: ignore
        import io

        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ExtractError(f"the PDF has {len(reader.pages):,} pages; at most {MAX_PDF_PAGES:,} are read. Upload "
                               "the specification pages only")
        pages, size = [], 0
        for page in reader.pages:
            pages.append(page.extract_text() or "")
            size += len(pages[-1])
            if size > MAX_DOCUMENT_CHARS:       # extract() refuses it with the same limit; do not read the rest
                break
        return pages
    except ImportError:
        pass
    except ExtractError:
        raise
    except Exception as error:
        raise ExtractError(f"could not read the PDF; it may be damaged, encrypted or incomplete "
                           f"({type(error).__name__}). Paste the text instead") from error
    binary = shutil.which("pdftotext")
    if binary:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "input.pdf"
            src.write_bytes(data)
            try:
                out = subprocess.run([binary, "-layout", "-l", str(MAX_PDF_PAGES), str(src), "-"],
                                     stdin=subprocess.DEVNULL, capture_output=True, timeout=PDF_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise ExtractError(f"reading the PDF took more than {PDF_TIMEOUT_S} s; upload the specification pages "
                                   "only, or paste the text") from None
        if out.returncode:
            raise ExtractError("could not read the PDF; it may be damaged, encrypted or incomplete. Paste the text "
                               "instead")
        return out.stdout.decode("utf-8", errors="replace").split("\f")
    raise ExtractError("PDF text extraction needs pypdf (pip install pypdf) or pdftotext; paste the text instead")


def _load_json(text: str) -> Any:
    """The JSON value in ``text``, or None when it is not JSON. Refuses JSON that no model or workload file holds."""
    too_deep = f"the JSON is nested more than {MAX_JSON_DEPTH} levels deep"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    except RecursionError:
        raise ExtractError(too_deep) from None
    except ValueError:      # Python's limit on the digits of one integer
        raise ExtractError("the JSON holds a number with too many digits") from None
    if _json_depth(data) > MAX_JSON_DEPTH:
        raise ExtractError(too_deep)
    pending = [data]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending += [*item, *item.values()]
        elif isinstance(item, list):
            pending += item
        elif isinstance(item, float) and not math.isfinite(item):
            raise ExtractError("the JSON holds a number that is not finite (NaN or Infinity)")
        elif isinstance(item, int) and abs(item) > MAX_JSON_INTEGER:
            raise ExtractError(f"the JSON holds a number above {MAX_JSON_INTEGER:.0e}")
        elif isinstance(item, str) and any("\ud800" <= c <= "\udfff" for c in item):
            raise ExtractError("the JSON holds broken Unicode (an unpaired surrogate)")
    return data


def detect_kind(text: str, filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix in KERNEL_EXT:
        return "kernel"
    stripped = text.lstrip()
    if suffix == ".json" or stripped.startswith("{"):
        data = _load_json(stripped)
        if isinstance(data, dict) and ({"hidden_size", "num_hidden_layers"} & set(data) or "model_type" in data
                                       or "ops" in data):
            return "kernel"
    if suffix in HARDWARE_EXT:
        pass
    hw = len(re.findall(r"\b(TFLOPS?|TOPS|PFLOPS?|HBM\w*|GDDR\w*|LPDDR\w*|GB/s|TB/s|TDP|mm²|mm2|nm process|"
                        r"memory bandwidth|tensor cores?)\b", text, re.I))
    code = len(re.findall(r"(\bdef \w+\(|__global__|tl\.dot|torch\.|#include|@triton\.jit|import \w+|"
                          r"\breturn\b|threadIdx|blockIdx)", text))
    return "kernel" if code > hw else "hardware"


# ----------------------------------------------------------------------------------------------------------------
# Hardware datasheets
# ----------------------------------------------------------------------------------------------------------------

# Starts only at the head of a digit run and bounds its length: a long run of digits is read once, and is no quantity.
_NUM = r"(?<!\d)(\d{1,3}(?:,\d{3}){1,6}|\d{1,15}(?!\d)(?:\.\d+)?)"
_SCALE = {"": 1.0, "k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12, "p": 1e15, "e": 1e18}


def _f(text: str) -> float:
    return float(text.replace(",", ""))


def _quote(line: str) -> str:
    line = re.sub(r"\s+", " ", line.strip().strip("|").strip())
    return line[:200]


def _cite(page: int, index: int, line: str) -> str:
    where = f"p.{page}" if page else f"line {index + 1}"
    return f"{where}: '{_quote(line)}'"


_INTERCONNECT = re.compile(r"nvlink|pcie|pci express|interconnect|\bici\b|ethernet|infinity fabric|xgmi|"
                           r"scale[- ]?(up|out)|network|fabric link|chip-to-chip|c2c|io die", re.I)


def _find(lines, pattern, *, near=None, avoid=None, prefer=None):
    """First match of ``pattern`` on a line that also matches ``near`` (when given) and not ``avoid``."""
    found = []
    for index, (page, line) in enumerate(lines):
        if near is not None and not re.search(near, line, re.I):
            continue
        if avoid is not None and re.search(avoid, line, re.I):
            continue
        m = re.search(pattern, line, re.I)
        if m:
            found.append((index, page, line, m))
    if prefer is not None:
        better = [row for row in found if not re.search(prefer, row[2], re.I)]
        if better:
            return better[0]
    return found[0] if found else None


def extract_hardware(text: str, lines: List[Tuple[int, str]], filename: str) -> Dict[str, Any]:
    lines = _table_lines(lines)
    doc = Path(filename).name if filename else "pasted specification"
    extractions: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    notes: List[str] = []

    name = _chip_name(text, filename)
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:48] or "custom_chip_v1"

    def add(field, label, value, status, citation, formula=None):
        row = {"field": field, "label": label, "value": value, "status": status, "citation": citation}
        if formula:
            row["formula"] = formula
        extractions.append(row)

    # Matrix rate: BF16/FP16 dense first.
    rates: Dict[str, Tuple[float, str, Optional[str]]] = {}
    for fmt, near in (("bf16", r"bf16|bfloat16"), ("fp16", r"fp16|half"), ("fp8", r"fp8"), ("int8", r"int8")):
        unit = r"([KMGTPE])\s*(?:FLOPS?|FLOP/s|OPS|OP/s)\b" if fmt != "int8" else r"([KMGTPE])\s*(?:OPS|OP/s|FLOPS?)\b"
        hit = _find(lines, _NUM + r"\s*" + unit, near=near, avoid=_INTERCONNECT.pattern, prefer=r"sparse|sparsity")
        if hit:
            index, page, line, m = hit
            ops = _f(m.group(1)) * _SCALE[m.group(2).lower()]
            sparse = bool(re.search(r"sparse|sparsity", line, re.I)) and not re.search(r"dense", line, re.I)
            macs = ops / 2 / (2 if sparse else 1)
            if macs <= 0:
                continue        # "0 TFLOPS" states no rate; the gap below says so
            formula = f"{m.group(0)} / 2 FLOP per MAC" + (" / 2 (sparsity)" if sparse else "")
            rates[fmt] = (macs, _cite(page, index, line), formula)
    for fmt, (macs, cite, formula) in rates.items():
        add(f"compute[0].macs_per_s.{fmt}", f"{fmt.upper()} matrix rate", _rate_text(macs, "MAC/s"), "derived",
            cite, f"{formula} = {_rate_text(macs, 'MAC/s')}")
    if not rates:
        gaps.append({"field": "compute[0].macs_per_s.bf16", "label": "BF16 matrix rate", "default_value": None,
                     "impact_label": "sets compute-bound time", "reason": "No BF16/FP16/INT8 throughput found; "
                     "the document needs a TFLOPS or TOPS figure before this chip can be evaluated."})

    # Memory.
    mem_type = None
    hit = _find(lines, r"\b(HBM\s?\d[eE]?|HBM\d?|GDDR\s?\d[xX]?|LPDDR\s?\d[xX]?|DDR\s?\d)\b")
    if hit:
        mem_type = re.sub(r"\s", "", hit[3].group(1)).lower()
        add("memory[0].technology", "Memory technology", mem_type, "extracted", _cite(hit[1], hit[0], hit[2]))
    capacity = _find(lines, _NUM + r"\s*(GB|GiB|TB)\b(?!/s)", near=r"memory|hbm|gddr|lpddr|dram|capacity",
                     avoid=r"/s|bandwidth|cache|sram|l2|l1")
    if capacity is None:            # "144 GB HBM3E, 4.8 TB/s": size and speed on one line; the pattern itself leaves out a rate
        capacity = _find(lines, _NUM + r"\s*(GB|GiB|TB)\b(?!/s)", near=r"hbm|gddr|lpddr|dram|memory", avoid=r"cache|sram|\bl[12]\b|per second")
    cap_text = None
    if capacity:
        index, page, line, m = capacity
        cap_text = f"{_f(m.group(1)):g}{m.group(2)}"
        add("memory[0].capacity", "Memory capacity", cap_text, "extracted", _cite(page, index, line))
    else:
        gaps.append({"field": "memory[0].capacity", "label": "Memory capacity", "default_value": "80GB",
                     "impact_label": "decides whether the model fits", "reason": "Capacity not stated."})
    bw = _find(lines, _NUM + r"\s*(TB/s|GB/s|TBps|GBps)", near=r"memory|hbm|gddr|lpddr|dram|bandwidth",
               avoid=_INTERCONNECT.pattern)
    bw_text = None
    if bw:
        index, page, line, m = bw
        unit = m.group(2).replace("ps", "/s")
        bw_text = f"{_f(m.group(1)):g}{unit}"
        add("memory[0].bandwidth", "Memory bandwidth", bw_text, "extracted", _cite(page, index, line))
    else:
        gaps.append({"field": "memory[0].bandwidth", "label": "Memory bandwidth", "default_value": "2TB/s",
                     "impact_label": "sets decode tokens/s", "reason": "Peak memory bandwidth not stated."})

    tdp = _find(lines, _NUM + r"\s*W\b", near=r"tdp|power|watts|board|module")
    tdp_w = None
    if tdp:
        tdp_w = _f(tdp[3].group(1))
        add("tdp_w", "Board/module power (TDP)", f"{tdp_w:g} W", "extracted",
            _cite(tdp[1], tdp[0], tdp[2]))
    node = _find(lines, r"\b(\d{1,2})\s*(?:nm|-nm|nanometer)\b", near=r"process|node|tsmc|samsung|intel|nm",
                 avoid=r"wavelength")
    tech = "unknown"
    if node:
        tech = f"{int(node[3].group(1))}nm"
        add("tech", "Process node", tech, "extracted", _cite(node[1], node[0], node[2]))
    area = _find(lines, _NUM + r"\s*mm(?:²|2|\^2| sq)", avoid=r"package size|footprint")
    area_mm2 = None
    if area:
        area_mm2 = _f(area[3].group(1))
        add("package.area_mm2", "Die area", f"{area_mm2:g} mm²", "extracted", _cite(area[1], area[0], area[2]))
    clock = _find(lines, _NUM + r"\s*(GHz|MHz)", near=r"clock|boost|frequency|core")
    freq = None
    if clock:
        freq = _f(clock[3].group(1)) / (1000.0 if clock[3].group(2).lower() == "mhz" else 1.0)
        add("compute[1].freq_ghz", "Core clock", f"{freq:g} GHz", "extracted", _cite(clock[1], clock[0], clock[2]))
    cores = _find(lines, r"\b(\d{2,6})\s*(?:SMs?\b|streaming multiprocessors|compute units|CUs\b|tensor cores|"
                         r"cores\b|tensix|neuron ?cores)")
    count = None
    if cores:
        count = int(cores[3].group(1))
        add("compute[1].count", "Core count", count, "extracted", _cite(cores[1], cores[0], cores[2]))
    link = _find(lines, _NUM + r"\s*(TB/s|GB/s)", near=_INTERCONNECT.pattern)
    if link:
        notes.append(f"Scale-up link bandwidth {link[3].group(0)} ({_cite(link[1], link[0], link[2])}) is not "
                     f"emitted: multi-chip links need a link declaration (lanes, energy) the document does not give.")
    sram = _find(lines, _NUM + r"\s*(MB|MiB|KB)\b", near=r"sram|l2|cache|on-chip|shared memory")
    if sram:
        notes.append(f"On-chip SRAM/cache {sram[3].group(0)} ({_cite(sram[1], sram[0], sram[2])}) is listed but not "
                     f"emitted as a tier: its bandwidth and energy are not stated.")
    if re.search(r"sparsity|sparse", text, re.I):
        notes.append("Structured-sparsity peaks are not modelled; dense rates are used.")

    # Gaps that always take a labelled default.
    gaps += [
        {"field": "compute[0].energy_pj_per_mac.bf16", "label": "Matrix energy per MAC", "default_value": None,
         "impact_label": "±25% J/token", "reason": "Datasheets state peak rates, not energy per operation; derived "
         "from a compute share of the TDP when a TDP is given, else a 1 pJ/MAC estimate."},
        {"field": "compute[1].vector_rates", "label": "Vector issue rates", "default_value": 64,
         "impact_label": "small unless vector-bound (softmax, norms)", "reason": "Per-core vector rates not stated; "
         "64 results per core per cycle assumed for every element operation."},
        {"field": "memory[0].stream_efficiency", "label": "Memory stream efficiency", "default_value": 0.85,
         "impact_label": "±14% tok/s", "reason": "Datasheet states peak bandwidth only; sustained efficiency "
         "not specified."},
        {"field": "memory[0].energy_pj_per_bit", "label": "Memory energy per bit", "default_value": None,
         "impact_label": "±30% J/token", "reason": "Device access energy not stated; a typical value for the "
         "memory technology is used."},
        {"field": "memory[0].latency_ns", "label": "Memory latency", "default_value": 120,
         "impact_label": "small for streamed decode", "reason": "Access latency not stated."},
        {"field": "memory[0].random_access_efficiency", "label": "Random-read efficiency", "default_value": 0.5,
         "impact_label": "embedding gathers only", "reason": "Random-access behaviour not stated."},
    ]
    if count is None:
        gaps.append({"field": "compute[1].count", "label": "Core count", "default_value": 100,
                     "impact_label": "scales vector throughput", "reason": "Core count not stated."})
    if freq is None:
        gaps.append({"field": "compute[1].freq_ghz", "label": "Core clock", "default_value": 1.5,
                     "impact_label": "scales vector throughput", "reason": "Clock not stated."})
    if area_mm2 is None:
        gaps.append({"field": "package.area_mm2", "label": "Die area", "default_value": 800,
                     "impact_label": "power-density screen and cost only", "reason": "Die area not stated."})

    doc_yaml = _rates_yaml(name, slug, tech, doc, rates, mem_type, cap_text, bw_text, tdp_w, area_mm2, freq,
                           count, extractions, gaps, notes)
    return {"detected_kind": "hardware", "suggested_name": slug, "config_yaml": doc_yaml,
            "extractions": extractions, "gaps": gaps, "op_graph": [], "unmodeled_notes": notes}


def _table_lines(lines):
    """Markdown/HTML table rows become 'header: cell' lines so a row label and its value share a line."""
    out = []
    header: Optional[List[str]] = None
    for page, line in lines:
        if line.count("|") >= 2:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if header is None and not any(re.search(r"\d", c) for c in cells):
                header = cells
            out.append((page, line))
        else:
            header = None
            out.append((page, line))
    return out


def _chip_name(text: str, filename: str) -> str:
    for line in text.splitlines()[:15]:
        line = line.strip().lstrip("#").strip()
        if 3 <= len(line) <= 80 and re.search(r"[A-Za-z]", line) and not line.startswith("|"):
            return re.sub(r"\s*(data ?sheet|specifications?|product brief)\s*$", "", line, flags=re.I) or line
    return Path(filename).stem if filename else "custom_chip_v1"


def _rate_text(value: float, unit: str) -> str:
    for prefix, scale in (("P", 1e15), ("T", 1e12), ("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if value >= scale:
            return f"{value / scale:.4g}{prefix}{unit}"
    return f"{value:.4g}{unit}"


_MEM_PJ_PER_BIT = {"hbm": 3.9, "hbm2": 3.9, "hbm2e": 3.9, "hbm3": 3.5, "hbm3e": 3.4, "hbm4": 3.0,
                   "gddr6": 7.5, "gddr6x": 7.25, "gddr7": 6.0, "lpddr5": 4.5, "lpddr5x": 4.0, "ddr5": 15.0}


def _rates_yaml(name, slug, tech, doc, rates, mem_type, cap_text, bw_text, tdp_w, area_mm2, freq, count,
                extractions, gaps, notes) -> str:
    cite = {row["field"]: row for row in extractions}

    def published(field):
        row = cite[field]
        return {"kind": "published", "source": {"document": doc, "location": row["citation"]}}

    def derived(field):
        row = cite[field]
        return {"kind": "derived", "source": {"document": doc, "location": row["citation"]},
                "inputs": [row.get("formula") or row["value"]]}

    def default(basis, source_class="design_budget"):
        return {"kind": "default_assumption", "source_class": source_class, "basis": basis}

    def gap_value(field, value):
        for gap in gaps:
            if gap["field"] == field:
                gap["default_value"] = value
        return value

    matrix_rates = {fmt: _rate_text(macs, "MAC/s") for fmt, (macs, _, _) in rates.items()}
    if not matrix_rates:
        matrix_rates = {"bf16": "100TMAC/s"}
    peak_macs = max((macs for macs, _, _ in rates.values()), default=1e14)
    if tdp_w:
        pj = round(tdp_w * 0.6 / peak_macs * 1e12, 4)
        energy_basis = (f"Board power envelope proxy: 60% of the stated {tdp_w:g} W TDP divided by the peak "
                        f"{_rate_text(peak_macs, 'MAC/s')} gives {pj} pJ per MAC. Not a measured per-unit energy.")
    else:
        pj = 1.0
        energy_basis = "Engineering estimate of 1 pJ per MAC; the document states no power figure."
    gap_value("compute[0].energy_pj_per_mac.bf16", pj)
    matrix = {"name": "matrix", "kind": "matrix", "macs_per_s": matrix_rates,
              "energy_pj_per_mac": {fmt: pj for fmt in matrix_rates},
              "evidence": {**({f"macs_per_s.{fmt}": derived(f"compute[0].macs_per_s.{fmt}") for fmt in rates}
                              or {"macs_per_s.bf16": default("Placeholder rate: no throughput in the document.")}),
                           **{f"energy_pj_per_mac.{fmt}": default(energy_basis) for fmt in matrix_rates}}}
    vec_count = count or gap_value("compute[1].count", 100)
    vec_freq = freq or gap_value("compute[1].freq_ghz", 1.5)
    vector = {"name": "vector", "kind": "vector", "count": vec_count, "freq_ghz": vec_freq,
              "executes": ["vector", "gather"], "vector_rates": {op: 64 for op in VECTOR_OPS},
              "energy_pj_per_vector_op": {op: (10.0 if op in ("exp", "div", "rsqrt", "sqrt") else 2.0)
                                          for op in VECTOR_OPS},
              "evidence": {
                  "count": published("compute[1].count") if count else default("Assumed 100 cores."),
                  "freq_ghz": published("compute[1].freq_ghz") if freq else default("Assumed 1.5 GHz."),
                  "vector_rates": default("64 element results per core per cycle for every operation class."),
                  "energy_pj_per_vector_op": default("2 pJ per simple element operation and 10 pJ per "
                                                     "special function, engineering estimates."),
              }}
    tech_key = (mem_type or "hbm3").lower()
    mem_pj = _MEM_PJ_PER_BIT.get(tech_key, 4.0)
    gap_value("memory[0].energy_pj_per_bit", mem_pj)
    memory = {"name": "dram", "technology": tech_key, "attachment": "off-die memory interface",
              "capacity": cap_text or "80GB", "bandwidth": bw_text or "2TB/s", "stream_efficiency": 0.85,
              "energy_pj_per_bit": mem_pj, "access_granularity_bytes": 64, "random_access_efficiency": 0.5,
              "latency_ns": 120,
              "evidence": {
                  "capacity": published("memory[0].capacity") if cap_text else default("Assumed 80 GB."),
                  "bandwidth": published("memory[0].bandwidth") if bw_text else default("Assumed 2 TB/s."),
                  "stream_efficiency": default("Sustained streaming at 85% of the peak pin bandwidth, a typical "
                                               "figure for large sequential DRAM reads."),
                  "energy_pj_per_bit": default(f"Typical {tech_key.upper()} device plus interface access energy, "
                                               f"{mem_pj} pJ/bit.", "standard_range"),
                  "access_granularity_bytes": default("64-byte access granule.", "standard_range"),
                  "random_access_efficiency": default("Half of peak bandwidth for scattered row reads."),
                  "latency_ns": default("120 ns unloaded access latency.", "standard_range"),
              }}
    area = area_mm2 or gap_value("package.area_mm2", 800)
    package: Dict[str, Any] = {"area_mm2": area,
                               "evidence": {"area_mm2": published("package.area_mm2") if area_mm2
                                            else default("Assumed 800 mm² die for the power-density screen.")}}
    density = round((tdp_w / area), 4) if tdp_w and area else 0.5
    thermal = {"model": "w_per_mm2", "max_w_per_mm2": density,
               "evidence": {"max_w_per_mm2": (
                   {"kind": "derived", "source": {"document": doc, "location": cite["tdp_w"]["citation"]},
                    "inputs": [f"{tdp_w:g} W / {area:g} mm²"]} if tdp_w else
                   default("First-order air-cooled power-density budget, 0.5 W/mm².")) }}
    limitations = ["Extracted from the document named in each citation. Values marked default_assumption were not in "
                   "the document; the workbench lists them as gaps with their impact."]
    limitations += notes
    rates_doc = {"format": "vlsr.rates/1", "name": slug, "tech": tech if tech != "unknown" else "unspecified",
                 "limitations": limitations, "compute": [matrix, vector], "memory": [memory], "package": package,
                 "thermal": thermal, "fusion": {"patterns": ["none"]}}
    header = f"# {name}: rate-level hardware extracted from {doc}\n"
    return header + yaml.safe_dump(rates_doc, sort_keys=False, allow_unicode=True, width=120)


# ----------------------------------------------------------------------------------------------------------------
# Kernels and models
# ----------------------------------------------------------------------------------------------------------------

def extract_kernel(text: str, filename: str) -> Dict[str, Any]:
    stripped = text.strip()
    data = None
    if stripped.startswith("{"):
        data = _load_json(stripped)
    if isinstance(data, dict) and ("hidden_size" in data or "num_hidden_layers" in data or
                                   "text_config" in data):
        return _hf_config(data, filename)
    if isinstance(data, dict) and isinstance(data.get("ops"), list):
        return _custom_workload(data, filename)
    return _code(text, filename)


def _json_depth(data: Any) -> int:
    depth, level = 0, [data]
    while level and depth <= MAX_JSON_DEPTH:
        depth += 1
        level = [item for node in level if isinstance(node, (dict, list))
                 for item in (node.values() if isinstance(node, dict) else node) if isinstance(item, (dict, list))]
    return depth


def _hf_config(cfg: Dict[str, Any], filename: str) -> Dict[str, Any]:
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    unread = []

    def get(*keys):
        """The first of these fields that holds a count; per-layer lists and text are reported, not used."""
        for key in keys:
            value = text_cfg.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 and value == int(value):
                return int(value)
            if value is not None:
                unread.append(key)
        return None

    hidden, layers = get("hidden_size", "d_model", "n_embd"), get("num_hidden_layers", "n_layer", "num_layers")
    heads, kv_heads = get("num_attention_heads", "n_head"), get("num_key_value_heads")
    inter = get("intermediate_size", "ffn_dim")
    vocab = get("vocab_size")
    experts = get("num_experts", "num_local_experts", "n_routed_experts")
    active = get("num_experts_per_tok", "moe_top_k")
    moe_inter = get("moe_intermediate_size")
    head_dim = get("head_dim") or (hidden // heads if hidden and heads else None)
    extractions = []
    for key, label in (("model_type", "Model type"), ("hidden_size", "Hidden size"),
                       ("num_hidden_layers", "Layers"), ("num_attention_heads", "Attention heads"),
                       ("num_key_value_heads", "KV heads"), ("head_dim", "Head dimension"),
                       ("intermediate_size", "MLP width"), ("vocab_size", "Vocabulary"),
                       ("num_experts", "Experts"), ("num_local_experts", "Experts"),
                       ("num_experts_per_tok", "Active experts per token"),
                       ("moe_intermediate_size", "Expert MLP width"),
                       ("max_position_embeddings", "Max context"), ("torch_dtype", "Checkpoint dtype")):
        if text_cfg.get(key) is not None:
            extractions.append({"field": key, "label": label, "value": text_cfg[key], "status": "extracted",
                                "citation": f'config.json: "{key}": {json.dumps(text_cfg[key])}'})
    gaps = []
    notes = [f"{key} is not a whole number; it is left out of this summary" for key in dict.fromkeys(unread)]
    params = None
    if hidden and layers and vocab:
        kv = (kv_heads or heads or 1) * (head_dim or 0)
        attn = hidden * (heads or 1) * (head_dim or 0) * 2 + hidden * kv * 2
        if experts and moe_inter:
            mlp = experts * 3 * hidden * moe_inter
        else:
            mlp = 3 * hidden * (inter or 4 * hidden)
        params = layers * (attn + mlp) + vocab * hidden * (1 if cfg.get("tie_word_embeddings") else 2)
        extractions.append({"field": "params_b", "label": "Parameters (estimate)", "value": round(params / 1e9, 2),
                            "status": "derived", "citation": "config.json shapes",
                            "formula": "layers × (attention + MLP) + embeddings"})
    if not hidden or not layers:
        gaps.append({"field": "hidden_size", "label": "Model shape", "default_value": None,
                     "impact_label": "required", "reason": "hidden_size and num_hidden_layers are required."})
    for key in ("tensor_patterns", "checkpoint_totals"):
        pass
    op_graph = []
    if hidden and layers:
        q = (heads or 1) * (head_dim or 0)
        kvw = (kv_heads or heads or 1) * (head_dim or 0)
        op_graph += [
            {"op": "embed", "kind": "gather", "shape": f"vocab {vocab} × {hidden}", "status": "modeled"},
            {"op": "input_norm", "kind": "vector", "shape": f"{hidden}", "status": "modeled", "per_layer": True},
            {"op": "qkv_proj", "kind": "matmul", "shape": f"{hidden} → {q} + 2×{kvw}", "status": "modeled",
             "per_layer": True},
            {"op": "attention", "kind": "attention", "shape": f"{heads} heads, {kv_heads or heads} KV heads, "
             f"head_dim {head_dim}", "status": "modeled", "per_layer": True},
            {"op": "o_proj", "kind": "matmul", "shape": f"{q} → {hidden}", "status": "modeled", "per_layer": True},
        ]
        if experts:
            op_graph += [{"op": "router", "kind": "matmul", "shape": f"{hidden} → {experts}", "status": "modeled",
                          "per_layer": True},
                         {"op": "experts", "kind": "matmul", "shape": f"top-{active} of {experts}, "
                          f"{hidden} ↔ {moe_inter or inter}", "status": "modeled", "per_layer": True}]
        else:
            op_graph.append({"op": "mlp", "kind": "matmul", "shape": f"{hidden} ↔ {inter}", "status": "modeled",
                             "per_layer": True})
        op_graph.append({"op": "lm_head", "kind": "matmul", "shape": f"{hidden} → {vocab}", "status": "modeled"})
    for key in ("linear_attention", "layer_types", "sliding_window", "rope_scaling", "quantization_config",
                "mla", "kv_lora_rank"):
        if text_cfg.get(key) is not None:
            notes.append(f"{key} is present; the evaluator reads it from the config where it is supported "
                         f"(check the op graph of the first evaluation).")
    name = re.sub(r"[^a-z0-9]+", "_", str(cfg.get("_name_or_path") or text_cfg.get("model_type") or
                                          Path(filename or "model").stem).lower()).strip("_") or "custom_model"
    return {"detected_kind": "kernel", "subkind": "hf_config", "suggested_name": name[:48],
            "config_yaml": json.dumps(cfg, indent=2), "extractions": extractions, "gaps": gaps,
            "op_graph": op_graph, "unmodeled_notes": notes,
            "params_b": round(params / 1e9, 3) if params else None, "is_moe": bool(experts)}


def _custom_workload(data: Dict[str, Any], filename: str) -> Dict[str, Any]:
    ops = data.get("ops") or []
    if len(ops) > MAX_WORKLOAD_OPS:
        raise ExtractError(f"the workload lists {len(ops)} operations; at most {MAX_WORKLOAD_OPS} are read here")
    op_graph = [{"op": _label(op.get("name")), "kind": _label(op.get("kind")), "shape": _shape_text(op),
                 "status": "modeled" if op.get("flops") is not None else "needs_shape"}
                for op in ops if isinstance(op, dict)]
    gaps = [{"field": f"ops.{row['op']}.flops", "label": f"{row['op']} work", "default_value": None,
             "impact_label": "required", "reason": "Operation has no flops count."}
            for row in op_graph if row["status"] != "modeled"]
    return {"detected_kind": "kernel", "subkind": "custom_workload",
            "suggested_name": re.sub(r"[^a-z0-9]+", "_", str(data.get("name") or "custom_workload").lower())[:48],
            "config_yaml": json.dumps(data, indent=2), "extractions": [], "gaps": gaps, "op_graph": op_graph,
            "unmodeled_notes": []}


def _label(value: Any) -> Optional[str]:
    return None if value is None else str(value)[:200]


def _shape_text(op: Dict[str, Any]) -> str:
    dims = [f"{k}={_label(op[k])}" for k in ("m", "n", "k") if k in op]
    return ", ".join(dims)


_CODE_PATTERNS = (
    ("matmul", r"tl\.dot\(|torch\.matmul|torch\.mm\(|torch\.bmm\(|F\.linear\(|nn\.Linear\(|\bmma\b|wmma::|"
               r"cublas\w*gemm|\bgemm\b|einsum\(|\s@\s"),
    ("softmax", r"softmax|tl\.exp\(.*-\s*\w*max|online softmax"),
    ("exp", r"tl\.exp\(|torch\.exp\(|__expf|expf\(|\bexp2?\("),
    ("norm", r"layer_?norm|rms_?norm|rsqrt"),
    ("activation", r"silu|gelu|swiglu|relu|sigmoid"),
    ("reduce", r"tl\.sum\(|tl\.max\(|\.sum\(|atomicAdd|__shfl|warp_reduce|reduce"),
    ("load", r"tl\.load\(|__ldg|cp\.async|cp_async|tma|ld\.global"),
    ("store", r"tl\.store\(|st\.global"),
    ("collective", r"all_reduce|allreduce|all_gather|reduce_scatter|nccl"),
    ("rope", r"rotary|rope|cos_sin"),
)


def _code(text: str, filename: str) -> Dict[str, Any]:
    lines = [line[:MAX_LINE_CHARS] for line in text.splitlines()]
    constants: Dict[str, int] = {}
    for line in lines:
        for m in re.finditer(r"\b([A-Z][A-Z0-9_]*)\s*(?::\s*tl\.constexpr\s*)?=\s*(\d{1,9})\b", line):
            constants[m.group(1)] = int(m.group(2))
        m = re.match(r"\s*#define\s+([A-Z][A-Z0-9_]*)\s+(\d{1,9})\b", line)
        if m:
            constants[m.group(1)] = int(m.group(2))
    kernels = re.findall(r"(?:@triton\.jit[^\S\n]*\n\s*def|__global__\s+void|def)\s+(\w+)\s*\(", text)
    op_graph, seen = [], set()
    for index, line in enumerate(lines):
        if len(op_graph) >= MAX_DETECTED_OPS:
            break
        if line.strip().startswith(("#", "//")):
            continue
        for kind, pattern in _CODE_PATTERNS:
            if re.search(pattern, line, re.I) and (kind, index) not in seen:
                seen.add((kind, index))
                op_graph.append({"op": f"{kind}@{index + 1}", "kind": kind, "line": index + 1,
                                 "source": _quote(line), "status": "detected"})
                break
    m_, n_, k_ = (_dim(constants, names) for names in (("M", "BLOCK_M", "BLOCK_SIZE_M", "SEQ_LEN", "N_CTX"),
                                                       ("N", "BLOCK_N", "BLOCK_SIZE_N", "HEAD_DIM", "D"),
                                                       ("K", "BLOCK_K", "BLOCK_SIZE_K", "HEAD_DIM", "D")))
    extractions = [{"field": f"constants.{k}", "label": k, "value": v, "status": "extracted",
                    "citation": f"{k} = {v}"} for k, v in sorted(constants.items())][:24]
    gaps = []
    ops, tensors = [], []
    matmuls = [row for row in op_graph if row["kind"] == "matmul"]
    shape_known = all(v is not None for v in (m_, n_, k_))
    if not shape_known:
        gaps.append({"field": "shapes.m_n_k", "label": "Problem shape (m, n, k)", "default_value": [1024, 1024, 1024],
                     "impact_label": "required for timing", "reason": "Tile sizes are not problem sizes; give the "
                     "full m, n and k the kernel runs at (the skeleton uses 1024 each)."})
    m_, n_, k_ = m_ or 1024, n_ or 1024, k_ or 1024
    for i, row in enumerate(matmuls or ([{"op": "matmul@?"}] if not op_graph else [])):
        name = f"matmul_{i}"
        a, b, c = f"{name}.a", f"{name}.b", f"{name}.out"
        tensors += [{"name": a, "cls": "activation", "bytes": m_ * k_ * 2, "fmt": "bf16"},
                    {"name": b, "cls": "weight", "bytes": k_ * n_ * 2, "fmt": "bf16"},
                    {"name": c, "cls": "activation", "bytes": m_ * n_ * 2, "fmt": "bf16"}]
        ops.append({"name": name, "kind": "matmul", "phase": "prefill", "compute_fmt": "bf16",
                    "flops": 2 * m_ * n_ * k_, "m": m_, "n": n_, "k": k_,
                    "accesses": [{"tensor": a, "read_bytes": m_ * k_ * 2}, {"tensor": b, "read_bytes": k_ * n_ * 2},
                                 {"tensor": c, "write_bytes": m_ * n_ * 2}]})
        row["status"] = "modeled" if shape_known else "needs_shape"
    vector_kinds = {"softmax", "exp", "norm", "activation", "reduce"}
    vec_rows = [row for row in op_graph if row["kind"] in vector_kinds]
    if vec_rows and ops:
        elems = m_ * n_
        prev = ops[-1]["name"]
        out = f"vector_0.out"
        tensors.append({"name": out, "cls": "activation", "bytes": elems * 2, "fmt": "bf16"})
        vops = {}
        for row in vec_rows:
            for op in {"softmax": ("mul", "compare", "add", "exp", "reduce", "div"), "exp": ("exp",),
                       "norm": ("mul", "add", "reduce", "rsqrt"), "activation": ("mul", "exp", "add", "div"),
                       "reduce": ("reduce",)}[row["kind"]]:
                vops[op] = elems
            row["status"] = "modeled" if shape_known else "needs_shape"
        ops.append({"name": "vector_0", "kind": "vector", "phase": "prefill", "compute_fmt": "fp32",
                    "flops": sum(vops.values()), "m": m_, "n": n_, "deps": [prev], "vector_ops": vops,
                    "accesses": [{"tensor": ops[-1]["accesses"][-1]["tensor"], "read_bytes": elems * 2},
                                 {"tensor": out, "write_bytes": elems * 2}]})
    notes = []
    if len(op_graph) >= MAX_DETECTED_OPS:
        notes.append(f"Only the first {MAX_DETECTED_OPS} recognized operations are listed (up to line "
                     f"{op_graph[-1]['line']} of {len(lines)}).")
    for row in op_graph:
        if row["kind"] == "collective":
            row["status"] = "unmodeled"
            notes.append(f"Line {row['line']}: collectives inside a single-kernel workload are not priced; model "
                         f"them with workload.parallelism instead.")
        elif row["kind"] in ("load", "store", "rope") and row["status"] == "detected":
            row["status"] = "folded"
    workload = {"name": (kernels[0] if kernels else Path(filename or "kernel").stem), "phase": "prefill",
                "batch": 1, "seq_len": m_, "tokens_per_step": m_,
                "meta": {"precision": {"weights": "bf16", "activations": "bf16", "kv_cache": "bf16",
                                       "compute": "bf16"}},
                "tensors": tensors, "ops": ops}
    if not ops:
        notes.append("No matrix or vector operations were recognized; nothing to evaluate yet.")
    name = re.sub(r"[^a-z0-9]+", "_", workload["name"].lower()).strip("_") or "custom_kernel"
    return {"detected_kind": "kernel", "subkind": "code", "suggested_name": name[:48],
            "config_yaml": json.dumps(workload, indent=2), "extractions": extractions, "gaps": gaps,
            "op_graph": op_graph[:80], "unmodeled_notes": notes, "kernels": kernels[:16]}


def _dim(constants: Dict[str, int], names) -> Optional[int]:
    for name in names:
        if name in constants:
            return constants[name]
    return None


# ----------------------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------------------

def extract(data: bytes, filename: str, kind: str = "auto") -> Dict[str, Any]:
    if not data or not data.strip():
        raise ExtractError("nothing to extract: upload a file or paste text")
    filename = safe_filename(filename)
    text, lines = document_text(data, filename)
    if not text.strip():
        raise ExtractError("no text could be read from the document (a scanned PDF needs OCR first)")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise ExtractError(f"the document holds {len(text):,} characters of text; at most {MAX_DOCUMENT_CHARS:,} are "
                           "read. Upload the specification pages only")
    lines = [(page, line[:MAX_LINE_CHARS]) for page, line in lines]
    detected = detect_kind(text, filename) if kind in (None, "", "auto") else kind
    if detected not in ("hardware", "kernel"):
        raise ExtractError("kind must be auto, hardware or kernel")
    result = extract_hardware(text, lines, filename) if detected == "hardware" else extract_kernel(text, filename)
    if len(result["config_yaml"]) > MAX_OUTPUT_CHARS:
        raise ExtractError(f"the extracted configuration is larger than {MAX_OUTPUT_CHARS:,} characters")
    result["ok"] = True
    result["source_chars"] = len(text)
    return result


def merge_llm_values(result: Dict[str, Any], llm_rows: List[Dict[str, Any]], text: str) -> int:
    """Add language-model extractions that quote the document verbatim and fill a field the rules missed."""
    have = {row["field"] for row in result["extractions"]}
    flat = re.sub(r"\s+", " ", text)
    added = 0
    for row in llm_rows if isinstance(llm_rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("field"), str) or row["field"] in have:
            continue
        value = row.get("value")
        if isinstance(value, float) and not math.isfinite(value) or isinstance(value, (dict, list)):
            continue
        quote = str(row.get("quote") or "").strip()
        if len(quote) < 4 or re.sub(r"\s+", " ", quote) not in flat:
            continue
        result["extractions"].append({"field": str(row.get("field")), "label": str(row.get("label") or row["field"]),
                                      "value": value, "status": "extracted_llm",
                                      "citation": f"'{quote[:200]}'"})
        added += 1
    return added


def finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)
