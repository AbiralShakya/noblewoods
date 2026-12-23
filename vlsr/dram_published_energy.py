"""Bind datasheet IDD differences to command-addressed array energy totals."""

import json
from pathlib import Path
from functools import lru_cache

from vlsr.accuracy import choice
from vlsr.presets import HW_DIR
from vlsr.spec import load_yaml

# Memory power nvidia-smi reports on three idle H200s: six HBM3E stacks, 192 pseudochannels, refresh included. The refresh the same study's model has
# for one pseudochannel, (258.72 - 158.18) mW for 350 ns in every 3,900 ns, is taken off, because the engine charges refresh by itself.
MEASURED_IDLE = {"w": (44.95, 35.55, 34.75), "stacks": 6, "pseudochannels": 192, "refresh_w_per_pseudochannel": (.25872 - .15818) * 350 / 3900,
                 "source": "Olgun et al., Ayna, MICRO 2026, arXiv:2610.14244, Figure 22; data in github.com/CMU-SAFARI/HBM-Power, case_studies/hbm3e_validation/data"}


def measured_hbm_standby(basis, pseudochannels):
    """accuracy.hbm_standby: watts of one stack, and how. per_stack: a stack idles like an HBM3E stack. per_channel: each pseudochannel does,
    and HBM4 has twice as many. per_channel_high: the same from the hungriest of the three boards."""
    m = MEASURED_IDLE
    board = max(m["w"]) if basis == "per_channel_high" else sum(m["w"]) / len(m["w"])
    each = board / m["pseudochannels"] - m["refresh_w_per_pseudochannel"]
    count = m["pseudochannels"] / m["stacks"] if basis == "per_stack" else pseudochannels
    return each * count, f"{1e3 * each:.1f} mW x {count:g} pseudochannels, from {board:.1f} W for six idle HBM3E stacks less refresh"


# The HBM currents are for static data: "IDD4R/IDD4W are the currents with static data (all knobs 0)" (HBM-Power, config/HBM3E_6400MTs/power.json). What toggling adds is a part of its own.
# HBM2: the source's own model, pJ a bit, fitted to 32 beat patterns on 36 HBM2 chips: a floor, and what the pins, the through-silicon bus and the bank-group bus add when every wire toggles.
# Random data toggle half of each.
PATTERN = {"floor": 3.1798, "pins": 1.04, "vias": 1.4875, "bank_groups": 1.41,
           "source": "Olgun et al., arXiv:2610.14244, section 5; github.com/CMU-SAFARI/HBM-Power, docs/explanation/data-pattern-model.md"}
PIN_SHARE = PATTERN["pins"] / (PATTERN["pins"] + PATTERN["vias"] + PATTERN["bank_groups"])      # of what random data add to a read; a write is driven from the other end


@lru_cache
def h200():
    """pJ a bit above idle in the memory of an H200 streaming at 4.5 TB/s, from vlsr/backends/ramulator_data/h200_hbm3e_measured.json. nvidia-smi memory power: NVIDIA does not say what it
    includes or how exact it is. The board reading of the same tool is within 5% (Yang et al., SC 2024, arXiv:2312.02741); 5% of this one is 0.35 pJ a bit. The idle of one board wanders by 2 W, 0.05."""
    data = json.loads((Path(__file__).resolve().parent / "backends" / "ramulator_data" / "h200_hbm3e_measured.json").read_text())        # in the package itself, installed or not
    above = lambda watts, idle, rate: (watts - idle) / (rate * 8e-3)
    boards = [above(u["read_rand_total_W"], u["idle_W"], u["read_GBps"]) for u in data["units"]]
    idle, more = data["units"][0]["idle_W"], data["unit1_other_kernels"]
    return {"read, random": boards[0], "read, random, three boards": sum(boards) / len(boards),
            **{name: above(more[k]["mem_w_steady"], idle, more[k]["bw_sustained_GBps"]) for name, k in (("read, zeros", "read_const_00"), ("write, zeros", "write_const_00"), ("copy, random", "copy_rand"))}}


def random_data(family, direction, transfer_pj, *, pins=True):
    """pJ a bit that random data add to the static transfer. HBM3 and later: measured on HBM3E, one H200 reading random data less the same board reading zeros, which every constant offset
    leaves. HBM2: the source's own ratio. ``pins``: with the DRAM's drivers, which only a read uses; a chip whose link already pays for that wire leaves them out. A write crosses the same
    buses inside the stack."""
    if family in ("hbm2", "hbm2e"):
        read = transfer_pj * 0.5 * (PATTERN["pins"] + PATTERN["vias"] + PATTERN["bank_groups"]) / PATTERN["floor"]
    else:
        read = h200()["read, random"] - h200()["read, zeros"]
    return read if pins and direction == "read" else read * (1 - PIN_SHARE)


def on_a_published_chip(hw, asked):
    """accuracy.hbm_data on a chip file built on a published chip, whose energies are typed in: only zeros, by taking out what the file says random data add."""
    part = (hw.get("meta") or {}).get("hbm_random_data")
    if asked != "zeros":
        raise ValueError(f"accuracy.hbm_data: {asked!r}: a published chip has its own energies typed in; it takes zeros, or an override of memory.<level>.energy_pj_per_bit")
    if not part:
        raise ValueError(f"accuracy.hbm_data: the HBM energy of {hw.get('name')} is measured or published as a whole and does not say what random data add")
    level = next(m for m in hw["memory"] if m["name"] == part["memory"])
    if taken := sorted(set((hw.get("asserted") or {})) & {f"memory.{level['name']}.energy_pj_per_bit"}):
        raise ValueError(f"accuracy.hbm_data: {taken[0]} is asserted in this file; change it there")
    level["energy_pj_per_bit"] -= part["read_pj_per_bit"]
    level["write_energy_pj_per_bit"] -= part["write_pj_per_bit"]
    return f"accuracy.hbm_data: zeros: {level['name']} without what random data add, {part['read_pj_per_bit']} pJ/bit read and {part['write_pj_per_bit']} written"


def _toggled(family, direction, transfer_pj, row_pj):
    """The transfer of our own chips, whose link pays for the pins. accuracy.hbm_data names the other readings."""
    asked = choice("hbm_data")
    if asked == "zeros":
        return transfer_pj, "all-zero data"
    if asked == "hbm2_pattern":
        return transfer_pj + random_data("hbm2", direction, transfer_pj, pins=False), "random data by the ratio measured on HBM2"
    if asked == "h200":
        board = h200()["read, random"] if direction == "read" else 2 * h200()["copy, random"] - h200()["read, random"]
        pins = PIN_SHARE * random_data("hbm3", "read", transfer_pj) if direction == "read" else 0.0
        return board - row_pj - pins, "all that an H200's memory power rises by, less rows and pins"
    more = random_data(family, direction, transfer_pj, pins=False)
    return transfer_pj + more, f"{transfer_pj:.4g} with static data + {more:.4g} for random data, pins apart"


@lru_cache
def references():
    return load_yaml(HW_DIR.parent / "memory" / "dram_published_energy.yaml")


def published_energy(technology, binding, timing, parallelism):
    """Return aggregate quantities and their calculation inputs."""
    if binding is None:
        return {}
    data = references()[binding["profile"]]
    if data["generation"].casefold() != technology.casefold() or data.get("status") == "source_record":
        return {}
    org = timing["organization"]
    page_bytes = org["page_bytes"]
    if (page_bytes != data["page_bytes"] * parallelism
            or timing["pin_rate_gbps"] != data["pin_rate_gbps"]
            or org["bits_per_pseudochannel"] != data["dq_bits"] * parallelism):
        return {}

    power = {mode: sum(data["rails_v"][rail] * ma for rail, ma in currents.items()
                       if rail not in data["external_rails"])
             for mode, currents in data["currents_ma"].items()}
    scope = ("Device supplies excluding " + ", ".join(data["external_rails"]) + ". " + binding["scope"])
    quantities = {}

    def quantity(key, value, unit, mode, derivation):
        quantities[key] = {"status": "default", "label": f"default (published datasheet, {data['source']})",
                           "value": value, "unit": unit, "generation": data["generation"],
                           "document": data["document"], "test_method": data["method"],
                           "table_and_conditions": data["conditions"], "mode": mode, "scope": scope,
                           "derivation": derivation, "rails_v": data["rails_v"],
                           "excluded_rails": data["external_rails"],
                           "currents_ma": {test: data["currents_ma"][test] for test in mode.split("/")}}

    background = data["transfer_background_mode"]
    for field, mode in (("read_pj_per_dq_bit", "IDD4R"), ("write_pj_per_dq_bit", "IDD4W")):
        bits = data["dq_bits"] * data["burst_beats"]
        value = (power[mode] - power[background]) * data["transfer_window_ns"] / bits
        quantity(field, value, "pJ/DQ bit", f"{mode}/{background}",
                 f"({mode} rail mW minus {background} rail mW) × {data['transfer_window_ns']:g} ns / "
                 f"{bits} transferred DQ bits. {data['transfer_background']}")

        quantities[field]["label"] += " | transfer, WCK and bank overhead"

    active_ns, precharged_ns = data["act_window_ns"], data["pre_window_ns"]
    value = ((power["IDD0"] - power["IDD3N"]) * active_ns +
             (power["IDD0"] - power["IDD2N"]) * precharged_ns) * parallelism
    quantity("activation_precharge_pj_per_page", value, "pJ/opened page", "IDD0/IDD3N/IDD2N",
             f"IDD0 rail mW × {active_ns + precharged_ns:g} ns minus active standby for {active_ns:g} ns "
             f"and precharged standby for {precharged_ns:g} ns, × {parallelism} components per opened page.")

    mode = timing["refresh_mode"]
    capacity = timing["instance_capacity_bytes"]
    if capacity is not None and mode in ("all_bank", "array_rows"):
        reference_rows = (data["component_capacity_bytes"] / data["page_bytes"]
                          / data["refresh_commands_per_rotation"])
        refresh_mode = data["refresh_mode"]
        energy_per_row = (power[refresh_mode] - power["IDD2N"]) * data["refresh_window_ns"] / reference_rows
        rows = (1 if mode == "array_rows" else capacity / page_bytes /
                org["pseudochannels_per_instance"] / data["refresh_commands_per_rotation"])
        banks = org["banks_per_pseudochannel"]
        quantity("refresh_w_per_instance", None, "W/instance", f"{refresh_mode}/IDD2N",
                 f"({refresh_mode} rail mW minus IDD2N rail mW) × {data['refresh_window_ns']:g} ns / "
                 f"{reference_rows:g} reference pages refreshed per command, as average energy per page "
                 f"including command overhead. Charge {rows:g} installed pages and {parallelism} components per "
                 "command at the installed cadence.")
        quantities["refresh_w_per_instance"]["command"] = {
            "rows_per_bank": rows / banks, "banks_per_command": banks,
            "command_energy_pj": energy_per_row * rows * parallelism,
        }

    if capacity is not None and (standby_scope := binding.get("capacity_normalized_standby")):
        equivalents = capacity / data["component_capacity_bytes"]
        limits = data["standby_temperature_c"]
        quantity("standby_w_per_instance", power["IDD2N"] * equivalents / 1000, "W/instance", "IDD2N",
                 f"Sum nominal VDD1, VDD2H and VDD2L voltage × IDD2N current and multiply by "
                 f"installed capacity / 8 Gib ({equivalents:g} reference die equivalents). "
                 f"Use a constant modeled envelope over {limits[0]:g} to {limits[1]:g} °C.")
        standby = quantities["standby_w_per_instance"]
        standby["label"] += " | assumed capacity-normalized LPDDR5 standby"
        standby["scope"] += " " + standby_scope
        standby["table_and_conditions"] += " " + data["standby_conditions"]
        standby["temperature_range_c"] = limits
        standby["reference_die_equivalents"] = equivalents
    return quantities


def estimated_energy(technology, timing):
    """Estimate device-internal energy; the attachment accounts for data-pin switching.

    Use a reference device's energy per transferred bit and per opened byte. Scale
    HBM background by active interface width and refresh by installed capacity.
    """
    from vlsr.backends.ramulator import load_table

    org = timing["organization"]
    page = org["page_bytes"]
    capacity = timing.get("instance_capacity_bytes")
    if not capacity:
        return {}
    if technology in ("hbm2", "hbm2e", "hbm3", "hbm3e", "hbm4", "sedram"):
        family = technology if technology in ("hbm2", "hbm2e") else "hbm3"
        table = load_table(family)
        device = table["resolved_org"]
        t = table["resolved_timing"]
        currents = table["results"][0]["energy"]["currents_mA_per_pseudochannel"]
        rail = currents["vDD"]
        power = {"I" + key[1:]: rail * value for key, value in currents.items() if key.startswith("iDD")}
        rails = {"VDDC": rail}
        ref_bytes = device["channel_density"] * 2**17 / device["pseudochannel"]
        ref_page = device["column"] * device["dq"] / 8
        gbps = t["rate"] * device["dq"] / 1000
        cycle_ns = t["tCK_ps"] / 1000
        act_ns, pre_ns = t["nRAS"] * cycle_ns, t["nRP"] * cycle_ns
        refresh_ns = t["nRFC"] * cycle_ns
        active = power["IDD3N1"]
        transfer_background = power["IDD3N16"]
        reference = "HBM3E-6400 currents from the Ayna HBM power model" if family == "hbm3" else f"Ayna {family.upper()}"
        document = f"vlsr/backends/ramulator_data/{family}.json"
    elif technology in ("ddr5", "ddr4", "gddr6"):
        table = load_table("ddr5")
        device = table["device_currents_source"]
        t = table["resolved_timing"]
        currents = device["currents_mA"]
        volts = device["voltages_V"]
        rails = {rail: volts[rail] for rail in ("VDD", "VPP")}
        power = {"IDD" + mode: volts["VDD"] * currents["IDD" + mode] +
                 volts["VPP"] * currents["IPP" + mode] for mode in ("0", "2N", "3N", "4R", "4W", "5B")}
        ref_bytes = device["density_gbit"] * 2**27
        ref_page = table["resolved_org"]["column"] * device["dq"] / 8
        gbps = device["data_rate_mtps"] * device["dq"] / 1000
        cycle_ns = t["tCK_ps"] / 1000
        act_ns, pre_ns = t["nRAS"] * cycle_ns, t["nRP"] * cycle_ns
        refresh_ns = t["nRFC"] * cycle_ns
        banks = table["resolved_org"]["bankgroup"] * table["resolved_org"]["bank"]
        active = power["IDD2N"] + (power["IDD3N"] - power["IDD2N"]) / banks
        transfer_background = active
        reference = "Micron DDR5-6400 x8 current limits"
        document = device["source"]["url"]
    elif technology in ("lpddr4", "lpddr4x", "lpddr5", "lpddr5x"):
        data = references()["micron_y31m_lpddr5"]
        currents = data["currents_ma"]
        rails = {k: v for k, v in data["rails_v"].items() if k not in data["external_rails"]}
        power = {k: sum(rails[r] * row[r] for r in rails) for k, row in currents.items()}
        power["IDD5B"] = power["IDD5"]
        ref_bytes, ref_page = data["component_capacity_bytes"], data["page_bytes"]
        gbps = data["pin_rate_gbps"] * data["dq_bits"]
        act_ns, pre_ns = data["act_window_ns"], data["pre_window_ns"]
        refresh_ns = data["refresh_window_ns"]
        active, transfer_background = power["IDD3N"], power["IDD2N"]
        reference, document = data["source"], data["document"]
    else:
        return {}

    # mW / (Gbit/s) = pJ/bit. mW ns = pJ. The device is precharged between commands.
    idle = power["IDD2N"]
    act_pj = ((power["IDD0"] - active) * act_ns + (power["IDD0"] - idle) * pre_ns)
    pcs = org["pseudochannels_per_instance"]
    # The HBM currents are per pseudochannel. A taller stack exposes the
    # same interface, even though more rows must be refreshed.
    if technology.startswith("hbm"):
        population = pcs * org["bits_per_pseudochannel"] / device["dq"]
        unit_name = "reference pseudochannels"
    else:
        population = capacity / ref_bytes
        unit_name = "reference devices"
    banks = org["banks_per_pseudochannel"]
    mode = timing["refresh_mode"]
    targets = banks
    if mode == "per_bank":
        ns = timing["timings_ns"]
        targets = (1 if "jesd238a_commands" in timing else
                   max(1, round(banks * ns["tREFI_bank_command"] / ns["tREFI"])))
    ref_commands = 8192
    pages_per_refresh = capacity / (pcs * page * ref_commands) if mode != "array_rows" else 1
    pages_per_refresh *= targets / banks
    refresh_per_page = (power["IDD5B"] - idle) * refresh_ns * ref_commands * ref_page / ref_bytes
    label = f"engineering estimate for {technology.upper()} from {reference}"
    scope = ("Device core only, excluding DQ and the host PHY. Transfer energy per bit is held constant "
             "across pin rates. ACT/PRE scales with page width, refresh scales with capacity. "
             "Standby is held constant across temperature. Refresh follows the derated rate.")
    scope += (" Standby scales with equivalent pseudochannel count." if technology.startswith("hbm")
              else " Standby scales with capacity.")
    if technology in ("hbm2", "hbm2e"):
        scope += " HBM2 current estimates extrapolate from 1200 MT/s and have limited idle-power validation."
    if technology == "gddr6":
        scope += " The DDR5 proxy omits continuously running graphics clocks and may substantially understate idle power."
    if technology in ("ddr5", "ddr4", "gddr6"):
        scope += " Page-open energy is sensitive to small differences between current limits."

    def row(value, unit, formula):
        return {"status": "default", "basis": "estimate", "label": label, "value": value, "unit": unit,
                "generation": technology.upper(), "document": document, "scope": scope,
                "derivation": formula, "rails_v": rails, "reference_power_mw": power,
                "reference_capacity_bytes": ref_bytes, "reference_page_bytes": ref_page}

    result = {}
    for direction, key in (("read", "IDD4R"), ("write", "IDD4W")):
        result[direction + "_pj_per_dq_bit"] = row(
            (power[key] - transfer_background) / gbps, "pJ/DQ bit",
            f"({power[key]:g} - {transfer_background:g}) mW / {gbps:g} Gbit/s")
        if technology in ("hbm2", "hbm2e", "hbm3", "hbm3e", "hbm4", "sedram"):
            item = result[direction + "_pj_per_dq_bit"]
            item["value"], how = _toggled(family, direction, item["value"], act_pj / (ref_page * 8))
            item["derivation"] += f"; {how}"
    result["activation_precharge_pj_per_page"] = row(
        act_pj * page / ref_page, "pJ/opened page",
        f"({power['IDD0']:g} mW × {act_ns + pre_ns:g} ns - {active:g} mW × {act_ns:g} ns "
        f"- {idle:g} mW × {pre_ns:g} ns) × {page:g}/{ref_page:g}")
    wide = timing.get("wide_io_standby") if technology.startswith("hbm") else None
    if wide:
        io_bits = timing["io_bits_per_instance"]
        base = population * wide["reference_io_bits"] / io_bits
        added = io_bits - wide["reference_io_bits"]
        result["standby_w_per_instance"] = row(
            idle * base / 1000 + added * wide["w_per_added_dq"], "W/instance",
            f"{idle:g} mW × {base:g} {unit_name} of the declared {wide['reference_io_bits']}-DQ interface / 1000 "
            f"+ {added} added DQ × {wide['w_per_added_dq'] * 1e3:g} mW ({wide['source']})")
    else:
        result["standby_w_per_instance"] = row(idle * population / 1000, "W/instance",
                                               f"{idle:g} mW × {population:g} {unit_name} / 1000")
    if technology.startswith("hbm") and (basis := choice("hbm_standby")):
        watts, how = measured_hbm_standby(basis, population)
        result["standby_w_per_instance"] = {**row(watts, "W/instance", how), "document": MEASURED_IDLE["source"],
                                            "label": f"engineering estimate for {technology.upper()} from HBM3E idle power measured on three H200"}
    result["refresh_w_per_instance"] = row(None, "W/instance",
        f"{refresh_per_page:g} pJ per reference page × {pages_per_refresh:g} installed pages "
        f"× {page:g}/{ref_page:g} × installed command rate. Assume {ref_commands} reference refresh commands per rotation.")
    result["refresh_w_per_instance"]["command"] = {
        "rows_per_bank": pages_per_refresh / targets, "banks_per_command": targets,
        "command_energy_pj": refresh_per_page * pages_per_refresh * page / ref_page}
    return result
