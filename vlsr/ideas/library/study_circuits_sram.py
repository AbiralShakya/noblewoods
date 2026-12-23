"""SRAM energy and leakage against silicon: 18 published chips from 250 to 14 nm beside the macros every VLSR chip is built from.

    python -m vlsr.ideas.library.study_circuits_sram                  # 5 seconds
    python -m vlsr.ideas.library.study_circuits_sram rows.csv         # the same as a table

``ours`` asks for the published macro as a chip file or ``machine`` would get it: 4 KiB OpenRAM banks of 512 words of 64 bits and their H-tree, 45 nm, 1.0 V. Published energies are brought
there by E ~ F V^2, the rule Cosemans uses to compare the same chips (thesis, section 8.4; he calls it optimistic for old nodes). 16 and 14 nm have the 64 nm metal pitch of 20 nm, so F = 20.
Nothing is fitted.
"""
from __future__ import annotations

import csv
import math
import sys
from typing import Any, Dict, List, Optional

T86 = "Cosemans, PhD thesis, KU Leuven 2009, Table 8.6 (lirias.kuleuven.be/retrieve/76632), measured rows; static and dynamic at the stated clock"
ROO = "Rooseleer, Cosemans, Dehaene, ESSCIRC 2011 (lirias.kuleuven.be/retrieve/159090)"
MORI = "Mori et al., TCAS-I 66(4), 2019, Table III (hdl.handle.net/20.500.14094/90008144), which quotes "
LENGTH = {16: 20, 14: 20}

# goal: "energy" where low energy is what the paper is about, "product" where it is density, yield, speed or a compiler's macro.
# pj: one access of one word; reads where the source separates them. celsius None: not stated.
ENERGY: List[Dict[str, Any]] = [
    dict(id="Mai 1998", nm=250, kbit=32, word=16, volts=2.4, pj=55, goal="energy", mhz=None, source=T86, note="half-swing word lines and write bit lines"),
    dict(id="Yang 2005", nm=250, kbit=256, word=32, volts=2.5, pj=135, goal="energy", mhz=220, source=T86, note="local sense amplifiers"),
    dict(id="Cosemans 2007", nm=180, kbit=64, word=16, volts=1.6, pj=9.5, goal="energy", mhz=250, source="the same thesis, Table 8.2", note="0.4 V global bit lines"),
    dict(id="Bhavnagarwala 2003", nm=130, kbit=256, word=64, volts=1.5, pj=87.1, goal="product", mhz=1000, source=T86, note="SOI"),
    dict(id="Sharma 2009", nm=130, kbit=40, word=20, volts=0.9, pj=6.5, goal="product", mhz=100, source=T86, note=""),
    dict(id="Cosemans 2009", nm=90, kbit=128, word=32, volts=1.2, pj=8.4, goal="energy", mhz=850, source="the same thesis, Table 8.4", note="0.1 to 0.2 V on the global bit lines, one word on a word line"),
    dict(id="Takeda 2006", nm=90, kbit=64, word=16, volts=1.0, pj=12.9, goal="product", mhz=833, source=T86, note="7T cell"),
    dict(id="Sinangil 2008", nm=65, kbit=64, word=128, volts=1.2, pj=23, goal="product", mhz=200, source=T86, note="8T, 0.25 to 1.2 V", celsius=None),
    dict(id="Kushida 2009", nm=65, kbit=256, word=256, volts=0.9, pj=35, goal="product", mhz=127, source=T86, note="0.495 um2 cell"),
    dict(id="Rooseleer 2011", nm=65, kbit=256, word=32, volts=1.0, pj=3.9, goal="energy", mhz=850, source=ROO + ", section VI: read 3.9 pJ, write 4.6", note="0.16 V on the data link"),
    dict(id="Ramadurai 2009", nm=45, kbit=512, word=16, volts=1.0, pj=31.8, goal="product", mhz=2200, source=T86, note="SOI, 2.2 GHz, 8 Mb"),
    dict(id="Rooseleer 2013", nm=40, kbit=256, word=256, volts=1.1, pj=29, goal="energy", mhz=454, source="ESSCIRC 2013, doi 10.1109/esscirc.2013.6649107, abstract: 29 pJ, 114 fJ a bit",
         note="low swing for reads and writes; 1.1 V assumed, the abstract gives none"),
    dict(id="Lien 2014", nm=40, kbit=512, word=64, volts=0.65, pj=4.51, goal="product", mhz=200, source=MORI + "TCAS-I 2014: 902 uW at 200 MHz, 25 C", note="8T cross-point"),
    dict(id="Yoshimoto 2012", nm=40, kbit=512, word=16, volts=0.5, pj=1.25, goal="energy", mhz=6.25, source="IEICE Trans. E95-C(4) 2012, doi 10.1587/transele.E95.C.572, Table 2: 12.9 pJ, half reads, "
         "less 72.8 uW of leakage (Fig. 12) over 160 ns", note="8T, 16 cells on a read bit line"),
    dict(id="Yabuuchi 2013", nm=28, kbit=512, word=32, volts=1.0, pj=9.69 / 2, goal="product", mhz=1690, source=MORI + "CICC 2013: 16.4 mW at 1.69 GHz, 125 C", note="a read and a write each clock, halved here; leakage at 125 C is in it"),
    dict(id="Fujiwara 2013", nm=20, kbit=128, word=32, volts=0.6, pj=2.1, goal="energy", mhz=200, source="VLSI 2013, title: 2.1 uW/MHz; word and clock from Haine et al., S3S 2018, Table I", note="6T, no half-selected cells"),
    dict(id="Yabuuchi 2016", nm=16, kbit=256, word=64, volts=0.88, pj=12.09 / 2, goal="product", mhz=1200, source=MORI + "VLSI 2016: 14.5 mW at 1.2 GHz, 125 C", note="a read and a write each clock, halved here; leakage at 125 C is in it"),
    dict(id="Haine 2018", nm=28, kbit=64, word=32, volts=0.55, pj=0.0329 * 32, goal="energy", mhz=80, source="S3S 2018 (research.dial.uclouvain.be), section IV: read 32.9 fJ a bit, write 7.8", note="FDSOI, 8T"),
]
# Watts a bit, idle with data held, no power gate. type: the transistors of the cell.
LEAKAGE: List[Dict[str, Any]] = [
    dict(id="Sinangil 2008", nm=65, kbit=64, volts=1.2, pw=840, type="standard", source=ROO + ", Table II: 55 uW"),
    dict(id="Rooseleer 2011", nm=65, kbit=256, volts=1.0, pw=96, type="high threshold", source=ROO + ", Table II: 25.2 uW"),
    dict(id="Rooseleer 2013", nm=40, kbit=256, volts=1.1, pw=328, type="low power", source="ESSCIRC 2013, abstract: 86 uW in retention"),
    dict(id="Yoshimoto 2012", nm=40, kbit=512, volts=0.8, pw=706, type="low power", source="IEICE 2012, Fig. 12, read off: 370 uW at 0.8 V, 72.8 at 0.5 V, room temperature"),
    dict(id="Haine 2018", nm=28, kbit=64, volts=0.55, pw=40.7, type="low threshold, back bias", source="S3S 2018, section IV, active mode"),
    dict(id="Fujiwara 2013", nm=20, kbit=128, volts=0.6, pw=34, type="low power", source="Haine et al., S3S 2018, Table I"),
    dict(id="Kim 2025", nm=14, kbit=None, volts=0.5, pw=5.34, type="high density, stacked supplies", source="JSSC 2025, doi 10.1109/jssc.2025.3582974, abstract"),
]


def ours(kbit: float, word: int, *, bitline: Optional[str] = None) -> Dict[str, float]:
    """pJ to read one word at 45 nm and 1.0 V: whole 64-bit banks, the word's own bits over the tree. ``answer`` is what the engine charges, by the bit, whatever the width."""
    from vlsr import sram_bitline
    from vlsr.fabric import process_node
    from vlsr.presets import tile_derivations as td
    size = max(int(kbit * 128), td.SRAM_MACRO_KB * 1024)
    size += -size % (td.SRAM_MACRO_KB * 1024)
    banks = math.ceil(word / td.SRAM_WORD_BITS)
    got = td.sram(True, capacity_bytes=size, port_bits_per_cycle=banks * td.SRAM_WORD_BITS, process=process_node("freepdk45", "study"))
    macro, tree = got["macro_pj_per_bit"]["read"], got["htree"]["distribution_pj_per_bit"]                      # reads
    if bitline:
        macro += sram_bitline.added_pj(bitline) / td.SRAM_WORD_BITS
    return {"answer": (macro + tree) * word, "access": macro * banks * td.SRAM_WORD_BITS + tree * word, "tree": tree * word, "leak_pw_bit": got["fields"]["leakage_w"] / size / 8 * 1e12}


def home(row: Dict[str, Any]) -> float:
    """The published energy at 45 nm and 1.0 V."""
    return row["pj"] * 45 / LENGTH.get(row["nm"], row["nm"]) / row["volts"] ** 2


def compared() -> List[Dict[str, Any]]:
    out = []
    for r in ENERGY:
        there, row = home(r), {}
        for name, bitline in (("ours", None), ("drawn", "drawn"), ("sensed", "sensed")):
            pj = ours(r["kbit"], r["word"], bitline=bitline)["answer"]
            row.update({f"{name}_pj": pj, f"{name}_over_silicon": pj / there})
        out.append({**r, "pj_at_45nm_1v": there, **row})
    return out


def middle(ratios: List[float]) -> tuple:
    """Geometric mean and spread (one standard deviation, as a factor)."""
    logs = [math.log(x) for x in ratios]
    m = sum(logs) / len(logs)
    return math.exp(m), math.exp((sum((x - m) ** 2 for x in logs) / max(len(logs) - 1, 1)) ** 0.5)


GROUPS = (("all", lambda r: True), ("energy is the paper's goal", lambda r: r["goal"] == "energy"), ("density, yield or speed is", lambda r: r["goal"] == "product"),
          ("250 to 90 nm", lambda r: r["nm"] >= 90), ("65 to 40 nm", lambda r: 40 <= r["nm"] <= 65), ("28 to 16 nm", lambda r: r["nm"] <= 28),
          ("up to 8 KiB", lambda r: r["kbit"] <= 64), ("16 and 32 KiB", lambda r: 128 <= r["kbit"] <= 256), ("64 KiB", lambda r: r["kbit"] >= 512),
          ("words of 16 and 20 bits", lambda r: r["word"] <= 20), ("32 bits", lambda r: r["word"] == 32), ("64 bits and more", lambda r: r["word"] >= 64))


def main(path: Optional[str] = None) -> None:
    rows = compared()
    print(f"{'pJ a word':20s}{'nm':>5s}{'KiB':>5s}{'bits':>5s}{'V':>6s}{'published':>11s}{'at 45, 1 V':>11s}{'ours':>8s}{'ratio':>7s}{'drawn':>8s}{'ratio':>7s}{'sensed':>8s}{'ratio':>7s}")
    for r in rows:
        print(f"{r['id']:20s}{r['nm']:5d}{r['kbit'] / 8:5.0f}{r['word']:5d}{r['volts']:6.2f}{r['pj']:11.2f}{r['pj_at_45nm_1v']:11.2f}{r['ours_pj']:8.2f}{r['ours_over_silicon']:7.2f}{r['drawn_pj']:8.2f}{r['drawn_over_silicon']:7.2f}{r['sensed_pj']:8.2f}{r['sensed_over_silicon']:7.2f}")
    print(f"\n{'ours over silicon, geometric mean (x spread)':46s}{'n':>3s}{'as is':>16s}{'drawn':>16s}{'sensed':>16s}")
    for name, keep in GROUPS:
        some = [r for r in rows if keep(r)]
        print(f"{name:46s}{len(some):3d}" + "".join("{:9.2f} x {:4.2f}".format(*middle([r[f"{k}_over_silicon"] for r in some])) for k in ("ours", "drawn", "sensed")))
    print("\npW a bit, held, no power gate; ours at 50 C, the engine's own SRAM temperature:", f"{ours(256, 64)['leak_pw_bit']:,.0f} at 45 nm and 1.0 V")
    for r in LEAKAGE:
        print(f"  {r['id']:18s}{r['nm']:4d} nm {r['volts']:.2f} V{r['pw']:8.1f}  {r['type']}")
    if path:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:2])
