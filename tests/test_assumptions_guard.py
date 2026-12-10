"""Assumptions guard: no unsourced preset numbers, no unexplained literals in the new core.

Runs ``tools/check_constants.py`` over the new core (``GUARD_PY`` there: noblewoods/*.py,
noblewoods/mappers/, noblewoods/backends/, silicon/links.py, silicon/tech.py, workloads/hf.py,
workloads/builders.py, workloads/adapters.py) and every preset YAML. Files that do not exist yet
are skipped. Checks:

(a) A preset numeric field passes if its record (the nearest enclosing mapping with ``source:`` or
    ``assumptions:``) has a non-empty ``source`` and the field is not listed in ``assumptions``, or
    the field is listed in ``assumptions`` with a justification of substance: at least 8 words, a
    replacement plan or a reason no source exists, and none of "typical", "from literature", "TBD",
    "approx", "assumed"-only and similar non-justifications.
(b) A record-level ``source`` that covers at least one field must name a document (title, standard,
    URL, DOI, datasheet, paper), a measurement by a named procedure, a declared ``design:`` input or a
    derivation, and must not be vague or admit it is not a source ("estimate", "assumption",
    "uncalibrated", "legacy", "UNSOURCED", ...): such fields belong in ``assumptions:``.
(c) A numeric literal in a new-core Python file must be a unit conversion / physical constant (P),
    test code (T) or non-model plumbing (F: indices, accumulators, formatting, exit codes), or be
    listed in ``tools/constants_allowlist.yaml`` (P/D entries only, each with a justification).

One test case per file, so a failure names the file (and so the owner) directly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_TOOL = REPO / "tools" / "check_constants.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("check_constants", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_constants"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


ac = _load_tool()
PY_FILES, YAML_FILES = ac.guard_files(REPO)
ALLOW = ac.load_entries(ac.ALLOWLIST_PATH)


def _rel(p: Path) -> str:
    return p.resolve().relative_to(REPO).as_posix()


# ----------------------------------------------------------------------------- (a)

@pytest.mark.parametrize("path", YAML_FILES, ids=_rel)
def test_preset_fields_are_sourced_or_declared_assumptions(path: Path) -> None:
    bad = ac.yaml_policy_messages(path, REPO, part="a")
    assert not bad, (f"{len(bad)} preset numbers are neither covered by their record's source nor declared in "
                     f"its `assumptions:` with a justification of substance:\n  " + "\n  ".join(bad))


# ----------------------------------------------------------------------------- (b)

@pytest.mark.parametrize("path", YAML_FILES, ids=_rel)
def test_preset_sources_name_a_document(path: Path) -> None:
    bad = ac.yaml_policy_messages(path, REPO, part="b")
    assert not bad, (f"{len(bad)} record sources are vague or name no document; cite the document, or move "
                     f"the fields concerned to the record's `assumptions:`:\n  " + "\n  ".join(bad))


# ----------------------------------------------------------------------------- (c)

@pytest.mark.parametrize("path", PY_FILES, ids=_rel)
def test_new_core_literals_are_justified(path: Path) -> None:
    allow = [e for e in ALLOW if e.get("class") in ("P", "D")]
    bad = []
    for l in ac.scan_python(path, REPO):
        if l.role == "error":
            bad.append(f"  {l.file}:{l.line} does not parse: {l.comment}")
            continue
        if l.auto in ("P", "T", "F"):
            continue
        if any(ac._match(e, l) for e in allow):
            continue
        bad.append(f"  {l.file}:{l.line} {l.text}  ({l.role} {l.name or ''} in {l.scope})"
                   + (f"  # {l.comment[:70]}" if l.comment else ""))
    assert not bad, (f"{len(bad)} numeric literals are neither P/T/F nor allowlisted. Move literature "
                     f"values to a preset YAML with source:, make policy knobs required inputs, or (only for "
                     f"physical/derived/structural numbers) add a justified P/D entry to "
                     f"tools/constants_allowlist.yaml:\n" + "\n".join(bad))


def test_allowlist_is_only_p_or_d_with_justification() -> None:
    bad = [e for e in ALLOW if e.get("class") not in ("P", "D") or not e.get("file")
           or not str(e.get("justification", "")).strip()
           or ac.VAGUE_ALWAYS.search(str(e.get("justification", "")))]
    assert not bad, f"allowlist entries must be class P or D with a non-vague justification: {bad[:10]}"


def test_scanner_contains_no_study_rules(tmp_path: Path) -> None:
    """The scanner accepts explicit classifications and ships no project study."""
    assert not {"LEGACY", "LEGACY_KEY", "LEDGER"} & vars(ac).keys()
    assert "ASSUMPTIONS.md" not in _TOOL.read_text()

    probe = tmp_path / "fixture.py"
    probe.write_text("bandwidth = 37.25\n")
    literals = ac.scan_python(probe, tmp_path)
    assert len(literals) == 1
    ac.apply_classification(literals, [])
    assert literals[0].cls == "?"
    ac.apply_classification(literals, [{
        "file": probe.name,
        "name": "bandwidth",
        "value": 37.25,
        "class": "S",
        "justification": "Declared input for this fixture.",
    }])
    assert (literals[0].cls, literals[0].note) == ("S", "Declared input for this fixture.")


# ----------------------------------------------------------------------------- (d)

@pytest.mark.parametrize("path", ac.derive_check_files(REPO), ids=_rel)
def test_derivable_fields_are_derived(path: Path) -> None:
    bad = ac.derivable_assumption_messages(path, REPO)
    assert not bad, (f"{len(bad)} `assumptions:` entries borrow a value that a Noble Woods layer derives; derive it "
                     f"with that layer, or say in the justification why it does not apply:\n  " + "\n  ".join(bad))


# ----------------------------------------------------------------------------- self-tests

@pytest.mark.parametrize("text", ["", "typical", "assumed", "unsourced", "TBD", "from literature", "approx 0.5",
                                  "typical value used for this kind of device in many papers",
                                  "assumed equal to the H100 value for the time being here",
                                  "this is a reasonable number that most people would accept"])
def test_policy_rejects_non_justifications(text: str) -> None:
    assert ac.justification_problem(text) is not None


@pytest.mark.parametrize("text", [
    "NVIDIA publishes no die-only power for H100; replace with DCGM-measured GPU power on H100 SXM",
    "Toggle probability of i.i.d. random data; measure toggle statistics of real weights and sweep 0.1-0.5",
])
def test_policy_accepts_justifications_with_a_plan(text: str) -> None:
    assert ac.justification_problem(text) is None


@pytest.mark.parametrize("text,ok", [
    ("Horowitz, ISSCC 2014, Fig. 1.1.9", True), ("NVIDIA H100 datasheet: 80 GB", True),
    ("JEDEC JESD238: 1024 DQ at 6.4 Gb/s", True), ("https://example.org/spec.pdf", True),
    ("spice: silicon.calibrate on ptm45hp.pm (ngspice-42)", True), ("design: single chip study tile", True),
    ("estimate, uncalibrated", False), ("legacy hand-set", False), ("typical HBM number", False),
    ("some number that works", False), ("", False),
])
def test_policy_source_check(text: str, ok: bool) -> None:
    assert (ac.source_problem(text) is None) is ok, (text, ac.source_problem(text))


def test_assumptions_semantics(tmp_path: Path) -> None:
    y = tmp_path / "hw.yaml"
    y.write_text(
        "memory:\n"
        "  - name: hbm\n"
        "    bandwidth: 3.35TB/s\n"
        "    stream_efficiency: 0.9\n"
        "    random_access_efficiency: 1.0\n"
        "    source: 'NVIDIA H100 datasheet: 3.35 TB/s'\n"
        "    assumptions:\n"
        "      stream_efficiency: 'NVIDIA does not publish achievable bandwidth; replace with nvbandwidth copy'\n"
        "      random_access_efficiency: typical\n"
        "orphan:\n"
        "  value: 2.5\n")
    lits = {l.name: l for l in ac.scan_yaml(y, REPO)}
    assert ac.yaml_field_problem(lits["memory[0].bandwidth"]) is None            # covered by source
    assert ac.yaml_field_problem(lits["memory[0].stream_efficiency"]) is None    # declared, justified
    assert ac.yaml_field_problem(lits["memory[0].random_access_efficiency"])     # declared, vague
    assert ac.yaml_field_problem(lits["orphan.value"])                           # no record at all


_SHA = "ab" * 32


def _bib(tmp_path: Path) -> Path:
    b = tmp_path / "refs.bib"
    b.write_text("@misc{goodkey, title = {A checked document}, url = {https://example.org/a.pdf},\n"
                 "  verified = {2026-12-08; fetched and read}}\n"
                 "@misc{nolink, title = {No link}, verified = {2026-12-08; read}}\n"
                 "@misc{unchecked, title = {Unchecked}, url = {https://example.org/u.pdf},\n"
                 "  verified = {NO; the URL redirects to a sign-in page}}\n")
    return b






def test_assumptions_on_non_numeric_fields(tmp_path: Path) -> None:
    """An `assumptions` key may name a non-numeric field present in its record (an enum, a list); its
    justification is judged like any other. A key naming nothing in the record is a typo."""
    y = tmp_path / "hw.yaml"
    y.write_text(
        "memory:\n"
        "  - name: hbm\n"
        "    bandwidth: 1TB/s\n"
        "    location: package_25d\n"
        "    source: 'NVIDIA H100 datasheet'\n"
        "    assumptions:\n"
        "      location: 'the vendor does not describe the interposer under the HBM stacks; replace with its package description'\n"
        "      locaton: 'a misspelt field name that matches nothing in this record at all, so it must fail'\n"
        "  - name: l2\n"
        "    bandwidth: 1TB/s\n"
        "    scope: per_chip\n"
        "    source: 'NVIDIA H100 whitepaper'\n"
        "    assumptions:\n"
        "      scope: typical\n")
    msgs = ac.yaml_policy_messages(y, REPO, part="a")
    assert len(msgs) == 2, msgs
    assert any("'locaton'" in m and "typo" in m for m in msgs)
    assert any("memory[1]" in m and "'scope'" in m and "vague" in m for m in msgs)


def test_real_presets_are_checked_not_exempt(tmp_path: Path) -> None:
    """The real-chip presets pass because their references resolve, not because they are skipped:
    a dangling reference in a copy of one fails."""
    real = sorted((REPO / "noblewoods" / "presets" / "hw" / "real").glob("*.yaml"))
    if not real:
        pytest.skip("no real-chip presets in this tree")
    text = real[0].read_text()
    sid = sorted(ac.declared_sources(__import__("yaml").safe_load(text)), key=lambda s: int(s[1:]))[-1]
    dangling = f"S{int(sid[1:]) + 1}"
    import re as _re
    m = _re.search(r"^(\s+source: \")(S\d+)", text, _re.M)
    assert m, "expected a record source that cites S<n>"
    cp = tmp_path / real[0].name
    cp.write_text(text[:m.start(2)] + dangling + text[m.end(2):])
    assert any(dangling in x for x in ac.yaml_policy_messages(cp, REPO, part="b"))


_ICI_PATCH = (
    "system:\n"
    "  chips: 8\n"
    "  source: 'design: 8 tiles'\n"
    "  interconnect:\n"
    "    topology: torus2d\n"
    "    dims: [2, 4]\n"
    "    link_bandwidth: 45GB/s\n"
    "    links_per_chip: 4\n"
    "    energy_pj_per_bit: 1.3\n"
    "    latency_us: 1.0\n"
    "    source: 'Cloud TPU v5e docs: 4 ICI ports per chip; How to Scale Your Model Part 2'\n"
    "    assumptions:\n"
    "      link_bandwidth: '{why}'\n"
    "      links_per_chip: 'four ports per tile as TPU v5e because no port count has been designed; replace with a floorplan'\n"
    "      energy_pj_per_bit: '{why}'\n"
    "      latency_us: '{why}'\n")


def _derive_msgs(tmp_path: Path, rel: str, text: str) -> list:
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return ac.derivable_assumption_messages(p, REPO)


def test_planted_borrowed_interconnect_fails(tmp_path: Path) -> None:
    """The case the owner caught: a tile-to-tile interconnect patch borrowing TPU v5e ICI values as declared
    assumptions, although silicon.links derives interposer and serdes links."""
    plan = ("the TPU v5e ICI value stands in for a tile-to-tile link that nobody has characterized; replace with a "
            "silicon.links serdes or interposer_25d derivation of the tile-to-tile link")
    msgs = _derive_msgs(tmp_path, "experiments/systems/hyp_x.yaml", _ICI_PATCH.replace("{why}", plan))
    keys = sorted(m.split("assumptions['", 1)[1].split("'", 1)[0] for m in msgs)
    assert keys == ["energy_pj_per_bit", "latency_us", "link_bandwidth"], msgs   # links_per_chip is a design count
    assert all("silicon.links" in m for m in msgs)
    reason = ("silicon.links cannot model a board-level SerDes with its retimers, which this link is; replace with a "
              "measured link of that kind")
    assert _derive_msgs(tmp_path, "experiments/systems/hyp_y.yaml", _ICI_PATCH.replace("{why}", reason)) == []


def test_derivable_rule_scope(tmp_path: Path) -> None:
    """Derived records, real chips without a tech card, standards Ramulator does not simulate, junction limits
    and non-capacitance fields are out of the rule; everything else in its table is in."""
    j = "a value borrowed from another part because nothing is characterized yet; replace with a measurement"
    # a link with a derive: block was derived by silicon.links; its assumptions describe the derivation
    linked = ("links:\n  tile_link:\n    derive: {kind: interposer_25d, length_mm: 15}\n    energy_pj_per_bit: 0.3\n"
              f"    source: 'design: one lane'\n    assumptions: {{energy_pj_per_bit: '{j}'}}\n")
    assert _derive_msgs(tmp_path, "experiments/systems/a.yaml", linked) == []
    # a real chip (no silicon tech card): silicon.links / openroad / openram / hotspot cannot run; Ramulator can
    real = ("name: chip\ntech: ''\n"
            "compute:\n  - {name: mxu, kind: systolic, count: 1, freq_ghz: 1.0, energy_pj_per_mac: {int8: 0.3},\n"
            f"     source: 'Vendor datasheet', assumptions: {{energy_pj_per_mac: '{j}'}}}}\n"
            "memory:\n"
            f"  - {{name: hbm, technology: hbm3, stream_efficiency: 1.0, source: 'Vendor datasheet', assumptions: {{stream_efficiency: '{j}'}}}}\n"
            f"  - {{name: gd, technology: gddr6, stream_efficiency: 1.0, source: 'Vendor datasheet', assumptions: {{stream_efficiency: '{j}'}}}}\n"
            "  - {name: d2, technology: hbm3, stream_efficiency: 0.9, source: 'Ramulator 2.1 HBM3 table',\n"
            f"     assumptions: {{stream_efficiency: '{j}'}}}}\n"
            "system:\n  interconnect: {link_bandwidth: 50GB/s, energy_pj_per_bit: 1.0, source: 'Vendor docs',\n"
            f"    assumptions: {{energy_pj_per_bit: '{j}'}}}}\n"
            "thermal: {model: hotspot, tj_max_c: {logic: 105}, max_w_per_mm2: 0.86, source: 'Vendor TDP',\n"
            f"  assumptions: {{tj_max_c.logic: '{j}', max_w_per_mm2: '{j}'}}}}\n")
    msgs = _derive_msgs(tmp_path, "real.yaml", real)
    assert len(msgs) == 1 and "memory[0]" in msgs[0] and "ramulator" in msgs[0], msgs
    # the same chip on a Noble Woods tech card: MAC energy (openroad), the interconnect (silicon.links) and the
    # power-density cap (hotspot) are derivable too; tj_max_c is a limit, not a derived temperature
    msgs = _derive_msgs(tmp_path, "tile.yaml", real.replace("tech: ''", "tech: 45nm"))
    recs = sorted(m.split("record `", 1)[1].split("`", 1)[0] for m in msgs)
    assert recs == ["compute[0]", "memory[0]", "system.interconnect", "thermal"], msgs
    assert not any("tj_max_c" in m for m in msgs)
    # a glob key on a bond record covers its capacitances (fastercap), not its resistances
    bond = ("vertical:\n  hybrid_bond:\n    r_ref_ohm: 1.0\n    c_self_a_ff: 1.1\n    c_diag_over_axial: 0.25\n"
            f"    source: 'unpublished device estimate'\n    assumptions: {{'*': '{j}'}}\n")
    msgs = _derive_msgs(tmp_path, "card.yaml", bond)
    assert len(msgs) == 1 and "c_self_a_ff, c_diag_over_axial" in msgs[0] and "r_ref_ohm" not in msgs[0], msgs


def test_ramulator_technologies_match_the_backend() -> None:
    try:
        from noblewoods.backends import ramulator as ram
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"ramulator backend not importable: {e}")
    assert set(ac.RAMULATOR_TECHNOLOGIES) == set(ram.TECHNOLOGIES) | {"sedram"}


def test_scanner_finds_the_known_stories(tmp_path: Path) -> None:
    """The scanner must see the kinds of literal the checks found."""
    src = (
        "from dataclasses import dataclass\n"
        "@dataclass\nclass U:\n    efficiency: float = 1.0   # 100% busy\n"
        "def f(x, overlap=0.8):\n    e_sram = 0.065 * x\n    d = {}\n    d.setdefault('activity', 0.5)\n"
        "    return 1.15 * e_sram + 2 * x + x[0]\n"
        "def stream_eff(level):\n    return 1.0, level.energy\n"
    )
    tmp = tmp_path / "stories.py"
    tmp.write_text(src)
    lits = ac.scan_python(tmp, REPO)
    seen = {(l.name, l.value) for l in lits}
    for want in [("efficiency", 1.0), ("overlap", 0.8), ("e_sram", 0.065), ("setdefault('activity')", 0.5)]:
        assert want in seen, f"scanner missed {want}; saw {sorted(map(str, seen))}"
    assert any(l.value == 1.15 for l in lits)
    assert any(l.value == 1.0 and l.role == "return" for l in lits), "a returned 1.0 efficiency must be listed"
    assert not any(l.value == 2 for l in lits), "trivial arithmetic 2 should be skipped"
