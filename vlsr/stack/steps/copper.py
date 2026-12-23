"""Copper SerDes: nine IEEE 802.3 channels with their equalised pulses, the noise that closes the eye, and the energy fit.

_copper.json is written by _copper_build.py from the task forces' own channel files. Losses, official margins and the energy
fit are read from data/serdes.
"""
import json
from pathlib import Path

NAMES = {
    "Bch1_3p5": ["Backplane, short, measured", "board"], "Bch2_7": ["Backplane, measured", "board"],
    "KR_1mCabledBP_TP0TP5_19p3dB_PCBHost_3p8dB": ["1 m cabled backplane, short boards", "cable"],
    "KR-CR_CH03_4dBHost_1p5m26AWG_4dBHost": ["1.5 m cable, 4 dB boards", "cable"],
    "KR_ch_3in_PCB_NPC_400mm_29AWG_BP_800mm_27AWG": ["1.6 m of cable from the package", "cable"],
    "li_dj_CR_Design_C_Rev1": ["1 m cable, 8.25 in of board", "cable"],
    "KR-CR_CH01_8dBHost_1m26AWG_8dBHost": ["1 m cable, 8 dB boards", "cable"],
    "KR_1mCabledBP_TP0TP5_31p4dB_PCBHost_9p8dB": ["1 m cabled backplane, long boards", "cable"],
    "KR-CR_CH02_10dBHost_1m26AWG_10dBHost": ["1 m cable, 10 dB boards", "cable"],
}

STATE_OF_THE_ART = [
    {"maker": "Pfaff et al.", "part": "224 Gb/s transceiver, 3 nm", "year": 2024, "pj_per_bit": 3.0, "loss_db": 40, "note": "analog part only, without the digital equaliser",
     "title": "A 224 Gb/s 3 pJ/bit 40 dB Insertion Loss Transceiver in 3-nm FinFET CMOS", "authors": "D. Pfaff, M. Nummer, N. Hai et al.", "venue": "IEEE JSSC", "url": "https://doi.org/10.1109/JSSC.2024.3466092",
     "sentence": "achieving 1e-6 bit error rate (BER) with a 40 dB insertion loss channel, while operating with an analog energy efficiency of 3 pJ/bit"},
    {"maker": "Huawei Canada", "part": "116 Gb/s transceiver, 7 nm", "year": 2021, "pj_per_bit": 6.0, "loss_db": 45, "note": "whole transceiver with its DSP", "id": "lacroix2021_isscc"},
    {"maker": "Marvell", "part": "113 Gb/s die-to-die transceiver, 5 nm", "year": 2025, "pj_per_bit": 1.1, "loss_db": 12, "note": "short reach", "id": "gangasani2025_lssc"},
]

# Circuits that run at 200 Gb/s a pair, for the blocks of the drawing. Read 2026-12-22 (abstracts).
CIRCUITS = {
    "tx": {"pj_per_bit": 0.92, "node": "3 nm", "what": "7-bit DAC driver, nine-tap digital FFE, 28 GHz quarter-rate clock, 4:1 multiplexer in the output stage, 1 V peak to peak differential, 62 fs rms jitter",
           "source": "M. Cusmai, N. Familia, E. Kuperberg et al., A 0.92-pJ/b PAM-4 and 0.61-pJ/b PAM-6 224-Gb/s DAC-Based Transmitter in 3-nm FinFET, IEEE JSSC, 2024", "url": "https://doi.org/10.1109/JSSC.2024.3456672"},
    "rx": {"pj_per_bit": 1.41, "node": "5 nm", "adc_ways": 64, "adc_bits": 6, "what": "hybrid CTLE, 64-way time-interleaved 6-bit ADC, digital FFE of up to 30 taps, optional DFE; analog power only",
           "source": "A. Khairi, Y. Krupnik, A. Laufer et al., A 1.41-pJ/b 224-Gb/s PAM4 6-bit ADC-Based SerDes Receiver With Hybrid AFE Capable of Supporting Long Reach Channels, IEEE JSSC 58(1), 2023", "url": "https://doi.org/10.1109/JSSC.2022.3211475"},
}


def _network(kind):
    """The die, package and receiver the channel was run through: the two official IEEE configuration sheets, as _copper_build.py holds them."""
    from vlsr.stack.steps._copper_build import CFG

    c = CFG[kind]
    return {"r_ohm": c["rd"], "c_die_ff": [1e15 * v for v in c["cd"]], "l_die_ph": [1e12 * v for v in c["ls"]], "c_bump_ff": 1e15 * c["cb"], "c_ball_ff": 1e15 * c["cp"], "zc_ohm": c["zc"],
            "swing_mv": 1e3 * c["av"], "filter_ghz": c["fr"] * c["baud"] / 1e9, "zero_ghz": c["fz"] / 1e9, "pole_ghz": c["fp2"] / 1e9, "low_ghz": c["fhp"] / 1e9, "adc_bits": c["qbits"], "dfe_taps": c["ndfe"]}


def data():
    from vlsr._resources import resource_path
    from vlsr.serdes_links import energy_pj_per_bit, load_fit, load_rows

    built = json.loads(Path(__file__).with_name("_copper.json").read_text())
    files = json.loads(resource_path("data", "serdes", "ieee_channels.json").read_text())
    com = {r["channel"]: r for r in json.loads(resource_path("data", "serdes", "com_results.json").read_text())["rows"]}
    channels = {}
    for name in NAMES:
        kind = built["channels"][name]["kind"]
        row = next(r for r in files["rows"] if name in r["id"])
        rate = row["rates"]["53.125" if kind == "ck" else "106.25"]
        src = files["archives"][row["archive"]]
        channels[name] = {**built["channels"][name], "label": NAMES[name][0], "medium": NAMES[name][1], "what": row["description"], "measured": row["measured"], "baud_gbd": rate["baud_gbd"],
                          "nyquist_ghz": rate["nyquist_ghz"], "loss_db": rate["il_nyquist_db"], "contributor_loss_db": row["contributor_il"]["il_db"] if row["contributor_il"] else None,
                          "official_loss_db": com[name]["cases"][0]["IL_dB_channel_only_at_Fnq"], "pass_db": com[name]["pass_db"], "source": f"{src['authors']}. {src['presentation']}", "file_top_ghz": row["f_max_ghz"]}
    fit, rows = load_fit(), {r["id"]: r for r in load_rows()}
    art = []
    for a in STATE_OF_THE_ART:
        if "id" in a:
            r = rows[a["id"]]
            a = {**a, "title": r["title"], "venue": r["venue"], "url": r["url"], "authors": ", ".join(r["authors"][:3]) + " et al.", "pj_per_bit": energy_pj_per_bit(r), "bound": r["energy"].get("bound") == "lt", "loss_db": r["loss"]["value_db"]}
        art.append(a)
    return {**{k: built[k] for k in ("samples_per_symbol", "first_symbol", "last_symbol")}, "channels": channels, "state_of_the_art": art, "network": {k: _network(k) for k in ("ck", "dj")}, "circuits": CIRCUITS,
            "fit": {"a": fit["params"]["a_pj_per_bit"], "b": fit["params"]["b_pj_per_bit_per_db"], "median_error": fit["test_median_abs_rel_err"], "worst_error": fit["test_max_abs_rel_err"],
                    "loss_range_db": [min(r["loss_db"] for r in fit["train_rows"] + fit["test_rows"]), max(r["loss_db"] for r in fit["train_rows"] + fit["test_rows"])],
                    "points": [[r["loss_db"], r["measured_pj_per_bit"]] for r in fit["train_rows"] + fit["test_rows"]]},
            "noise": {"ck": {"receiver": "8.2e-9 V²/GHz", "snr_tx_db": 33.0, "random_jitter_ui": .01, "dual_dirac_ui": .02, "error_rate": 1e-4}, "dj": {"receiver": "7.5e-9 V²/GHz", "snr_tx_db": 33.5, "random_jitter_ui": .01, "dual_dirac_ui": .02, "error_rate": 2e-4}}}
