"""SRAM, DRAM and HBM: a real bit cell layout with one SPICE-solved read, HBM timing sets, and Ramulator 2.1 runs beside our own schedule."""

RAMULATOR = "Ramulator 2.1, CMU-SAFARI, github.com/CMU-SAFARI/ramulator2 commit 7bead6cb (2026), python/ramulator/dram/hbm4.py"
FOLDED = "Adhinarayanan et al. (AMD), Folded Banks: 3D-Stacked HBM Design for Fine-Grained Random-Access Bandwidth, ISCA 2025, doi.org/10.1145/3695053.3731111"

# Every entry was opened and read. `where` is the table or sentence the figure comes from.
PUBLISHED = {
    "sram": [
        {"maker": "Intel", "part": "45 nm product cell", "year": 2007, "value": 0.346, "unit": "µm²",
         "source": "Mistry et al., A 45nm Logic Technology with High-k+Metal Gate Transistors, IEDM 2007", "where": "abstract: SRAM cell size of 0.346 µm²"},
        {"maker": "TSMC", "part": "N2 SRAM", "year": 2025, "value": 38.1, "unit": "Mb/mm²",
         "source": "A 38.1Mb/mm2 SRAM in a 2nm-CMOS-Nanosheet Technology for High-Density and Energy-Efficient Compute, ISSCC 2025, ieeexplore.ieee.org/document/10904759", "where": "title; about 38 Mb/mm² in Yeap et al., IEDM 2024, abstract"},
    ],
    "dram": [
        {"maker": "NVIDIA", "part": "HBM2 model", "year": 2017, "value": 3.92, "unit": "pJ/bit",
         "source": "O'Connor et al., Fine-Grained DRAM, MICRO 2017, doi.org/10.1145/3123939.3124545", "where": "section 2: 1.21 activation, 2.24 moving on the DRAM, 0.3 I/O; Table 3: 909 pJ per 1 KiB row"},
        {"maker": "AMD", "part": "HBM4 class, long reads", "year": 2025, "value": 2.60, "unit": "pJ/bit", "source": FOLDED, "where": "Table 6, Iso-HBM4 stream energy, 0.18 of it interposer; random access 16.02"},
        {"maker": "ETH Zurich", "part": "HBM4 model", "year": 2026, "value": 6.73, "unit": "pJ/bit",
         "source": "Olgun et al., Ayna, MICRO 2026, arXiv:2610.14244", "where": "section 6.3: 1.05 V core and 0.9 V I/O, four reads per opened row, standby and refresh included"},
    ],
    "hbm": [
        {"maker": "Samsung", "part": "HBM4 stack", "year": 2026, "value": 3.3, "unit": "TB/s",
         "source": "Joo et al., A 36GB 3.3TB/s HBM4 DRAM, ISSCC 2026, paper 15.6, ieeexplore.ieee.org/document/11409139", "where": "abstract: 2048 I/Os, 3.3 TB/s, 36 GB, 4 nm base die"},
        {"maker": "SK hynix", "part": "HBM3E stack", "year": 2024, "value": 1.28, "unit": "TB/s",
         "source": "Lee et al., A 48GB 16-High 1280GB/s HBM3E DRAM, ISSCC 2024, paper 13.4, ieeexplore.ieee.org/document/10454440", "where": "abstract"},
    ],
}


def timing_sets():
    """Nanoseconds. The engine's own budgets come from its yaml; the other two are published guesses at vendor values."""
    from vlsr.dram_timing import dram_timing_catalog
    from vlsr.hbm_knobs import JEDEC_HBM3_TCCD_S_CLOCKS
    cat = dram_timing_catalog()
    a, c, ck = cat["array_budget_ns"], cat["command_budget_cycles"], 0.5
    engine = {"tCK": ck, "burst": 1.0, "tCCD_S": c["tCCD_S"] * ck, "tCCD_L": c["tCCD_L"] * ck, "tRCD": a["tRCD_read"], "tRP": a["tRP"], "tRAS": a["tRAS"],
              "tRTP": a["tRTP"], "tRRD_S": a["tRRD_S"], "tRRD_L": a["tRRD_L"], "tFAW": a["tFAW"], "tCL": a["tCL"], "tRFC": a["tRFC_all"],
              "tREFI": cat["devices"]["hbm4"]["refresh_interval_budget"]["tREFI"]}
    return {
        "engine": {"name": "This engine's budgets", "source": "vlsr/presets/memory/dram_timing.yaml, array_budget_ns and command_budget_cycles",
                   "ns": engine, "jedec_tCCD_S": JEDEC_HBM3_TCCD_S_CLOCKS * ck},
        "ramulator": {"name": "Ramulator 2.1, HBM4 at 8 Gb/s", "source": RAMULATOR + ", preset HBM4_8000Mbps: tCCD, tRFC and tREFI cite JESD270-4A Table 108, the rest are marked as guesses",
                      "ns": {"tCK": ck, "burst": 1.0, "tCCD_S": 1.0, "tCCD_L": 2.5, "tRCD": 19.5, "tRP": 16.5, "tRAS": 28.5, "tRTP": 6.0, "tRRD_S": 2.5, "tRRD_L": 3.5,
                             "tFAW": 15.0, "tCL": 10.0, "tRFC": 490.0, "tREFI": 3900.0}},
        "folded": {"name": "AMD's HBM4 baseline, ISCA 2025", "source": FOLDED + ", Table 1, Iso-HBM4; tRTP, tRFC and tREFI from Ramulator",
                   "ns": {"tCK": ck, "burst": 1.0, "tCCD_S": 1.0, "tCCD_L": 2.0, "tRCD": 16.0, "tRP": 16.0, "tRAS": 29.0, "tRTP": 6.0, "tRRD_S": 2.0, "tRRD_L": 2.0,
                          "tFAW": 16.0, "tCL": 16.0, "tRFC": 490.0, "tREFI": 3900.0}},
    }


# OpenRAM's own library cells: W in nanometres, every L is 50 nm
DEVICES = {
    "cell": {"pull_down": 205, "pull_up": 90, "access": 135}, "sense_amp": {"pair_n": 270, "pair_p": 540, "tail": 270, "isolate_p": 720, "out_n": 270, "out_p": 540}, "length_nm": 50, "bitline_cells": 131, "wordline_cells": 259,
    "clk_to_dout_ns": 0.672, "min_period_ns": 1.953,
    "source": "OpenRAM, technology/freepdk45/sp_lib/cell_1rw.sp and sense_amp.sp, github.com/VLSIDA/OpenRAM; cells on each line: data/openram/intra_macro; delay and period: SPICE of the whole macro, data/openram/freepdk45.json"}


def hbm4_device():
    """The two-group HBM4 this chip is priced with: clocks of 0.5 ns, and the stored shares of the pins by bytes read in a row."""
    import json

    from vlsr.backends import ramulator
    table = json.loads(ramulator._data_root().joinpath("hbm4.json").read_text())
    rows = [r for r in table["rows"] if r["timing"] == "ramulator" and r["mapping"] == "page" and not r["pattern"].startswith("step_")]
    size = lambda p: 0 if p == "read" else int(p[5:])
    reads = sorted([r["tccdr"], r["queue"], size(r["pattern"]), r["share"]] for r in rows if r["pattern"] == "read" or r["pattern"].startswith("runs_"))
    return {"clocks": {"nBL": 2, "nCL": 20, "nRTP": 12, "nRRDS": 5, "nRRDL": 7, **table["clocks"]["ramulator:3"]}, "stack_ids": 3, "reads": reads,
            "refresh_per_bank_ns": 280, "source": table["tool"] + "; " + table["device"]}


def ramulator_share(organization, timing, pattern):
    from vlsr.stack.steps._memory_data import RAMULATOR as runs
    rows = [r for r in runs if r[:3] == [organization, timing, pattern]]
    return sum(r[4] for r in rows) / len(rows), sum(r[5] for r in rows) / len(rows)


def data():
    from vlsr.stack.steps._memory_data import CELL_SHAPES, RAMULATOR as runs, READ_WAVE
    expert = {}
    for org, timing in (("engine", "engine"), ("engine", "folded"), ("jedec12", "ramulator")):
        expert[timing] = {p: dict(zip(("share", "activates_per_read"), ramulator_share(org, timing, p))) for p in ("stripe", "expert", "expert_1MiB", "stream")}
    return {
        "cell": {"width_um": 0.705, "height_um": 1.345, "shapes": CELL_SHAPES, "source": "OpenRAM FreePDK45 cell_1rw.gds",
                 # bottom and thickness in micrometres; metals from the NanGate45 LEF, the gate's height is assumed
                 "layers": {"active": [-0.05, 0.05], "poly": [0.0, 0.085], "contact": [0.0, 0.37], "metal1": [0.37, 0.13], "via1": [0.50, 0.12], "metal2": [0.62, 0.14]}},
        "macro": {"rows": 128, "columns": 256, "word_bits": 64, "bytes": 4096, "area_um2": 47860.07, "read_pj_per_bit": 0.12086, "write_pj_per_bit": 0.14318,
                  "read_current_ua": 84.35, "source": "data/openram/freepdk45.json, freepdk45_w64_d512_b1_1rw"},
        # third_party runs of CACTI 7 (commit 1ffd8dfb) by this step's author: ram, 1 port, 300 K, itrs-hp, 45 nm
        "cacti": {"4096": {"read_pj_per_bit": 0.0518, "area_mm2": 0.0150}, "2097152": {"read_pj_per_bit": 1.077, "area_mm2": 8.52}, "16777216": {"read_pj_per_bit": 2.998, "area_mm2": 58.8},
                  "source": "CACTI 7, 45 nm, itrs-hp, 300 K: 4 KiB with 64-bit words, 2 MiB in 8 banks and 16 MiB in 64 banks with 512-bit words"},
        "wave": READ_WAVE, "devices": DEVICES, "hbm4": hbm4_device(), "timing": timing_sets(), "ramulator": {"rows": runs, "expert": expert, "source": RAMULATOR},
        "stack": {"dies": 12, "channels": 32, "pseudochannels": 2, "channels_per_die": 8, "banks_per_pseudochannel_per_rank": 16, "outline_mm": [14.2, 11.0], "page_bytes": 1024,
                  "source": "JESD270-4A Table 4 and JESD270-4A Table 111, as transcribed by Ramulator 2.1 and this repository's HBM4 tier"},
        "energy": {"read_pj_per_bit": 2.61787109375, "row_pj": 1716.06875, "standby_w_per_stack": 9.9264, "refresh_w_per_stack": 0.8927261538461538,   # memory.hbm.dram_energy of the compiled chip
                   "attachment_pj_per_bit": 0.2496,
                   "source": "this engine's HBM4 estimate from the Ayna model's HBM3E currents (vlsr/backends/ramulator_data/hbm3.json)"},
        "published": PUBLISHED,
    }
