import { createElement } from "react";
import type { StackView } from "../types";
import { CopperSheet, EQ, chosen, lateIsi, linkPj } from "../sheets/copper";

const signed = (v: number) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}`;

export const view: StackView = {
  id: "copper", order: 80, title: "Copper SerDes", about: "One pair of a chip-to-chip link: circuit, pulse response, eye and noise budget. Channels are the IEEE 802.3 task forces' own files.",
  options: { channel: "KR-CR_CH01_8dBHost_1m26AWG_8dBHost", pkg: 0, eq: "all", noise: true, port: 900 },
  sheet: (ctx, o) => createElement(CopperSheet, { ctx, o }),
  controls: (ctx, o, set) => [
    { type: "select", label: "Channel", options: Object.entries<any>(ctx.data.channels).map(([k, c]) => [k, `${c.loss_db.toFixed(0)} dB, ${c.label}`]), value: o.channel, set: (channel) => set({ channel }) },
    { type: "select", label: "Package traces", options: ctx.data.channels[o.channel].cases.map((c: any, i: number) => [i, `${c.tx_mm[0]} mm and ${c.rx_mm[0]} mm`]), value: o.pkg, set: (v) => set({ pkg: Number(v) }) },
    { type: "select", label: "Eye and pulse after", options: EQ, value: o.eq, set: (eq) => set({ eq }) },
    { type: "check", label: "Noise and jitter in the eye", value: o.noise, set: (noise) => set({ noise }) },
    { type: "select", label: "Port, each way", options: [225, 450, 900, 1800].map((v) => [v, `${v.toLocaleString()} GB/s`]), value: o.port, set: (v) => set({ port: Number(v) }) },
  ],
  facts: (ctx, o) => {
    const d = ctx.data, c = chosen(d, o), f = d.fit, n = d.noise[c.kind], dj = c.kind === "dj", of = c.official, e = linkPj(d, c.loss_db);
    return {
      rows: [
        ["Rate per pair", `${2 * c.baud_gbd} Gb/s, PAM4`], [`Loss at ${c.nyquist_ghz.toFixed(1)} GHz`, `${c.loss_db.toFixed(1)} dB`], ["Contributor's own figure", c.contributor_loss_db ? `${c.contributor_loss_db.toFixed(1)} dB` : "not given"],
        ["Operating margin, this model", `${signed(c.margin_db)} dB`], ["Official code, same receiver", `${signed(of.com_before_mlse_db)} dB`], ...(dj ? [["Official, sequence detection", `${signed(of.com_db)} dB`] as [string, string]] : []), ["Needed to pass", `${c.pass_db.toFixed(0)} dB`],
        ["Signal over residual ISI", `${c.sir_db.toFixed(1)} dB, official ${of.sir_db.toFixed(1)}`], ["Energy, from the fit", `${e.toFixed(2)} pJ/bit`], ["Published transceivers", ""], ...d.state_of_the_art.map((x: any) => [`${x.maker}, ${x.part}, ${x.year}`, `${x.bound ? "under " : ""}${x.pj_per_bit} pJ/bit, ${x.loss_db} dB`] as [string, string]),
      ],
      equations: ["y = Σ a_k h(t − kT) + noise", "margin = 20 log₁₀(A_s / N_i)", `A_s = ${c.levels_mv.toFixed(2)} mV, N_i = ${c.interference_mv.toFixed(2)} mV`, `energy = ${f.a.toFixed(3)} + ${f.b.toFixed(3)} × loss (dB)`],
      warning: c.margin_db < c.pass_db ? (of.com_db >= c.pass_db ? "Below the pass line without sequence detection. The official code passes it with sequence detection." : `Below the ${c.pass_db} dB pass line, in this calculation and in the official one.`) : undefined,
      notes: [
        `Noise is that of the IEEE operating margin method: receiver ${n.receiver}, transmitter signal to noise ${n.snr_tx_db} dB, random jitter ${n.random_jitter_ui} of a symbol rms, a further ±${n.dual_dirac_ui} of a symbol, error rate ${n.error_rate} before error correction.`,
        `The ${dj ? "analog equaliser gain" : "transmit taps and analog gain"} come from the official run${dj ? ", which also chose no transmit shaping" : ""}. The receiver taps, timing, noise and margin are calculated here.`,
        ...(dj ? [`The official margin step leaves out the quantiser noise that passes the main tap. Copying that gives ${signed(c.margin_like_official_db)} dB. This model keeps it.`] : []),
        c.measured ? `This channel was measured on real boards. ${Math.round((100 * lateIsi(d, c) ** 2) / c.sigma_mv.isi ** 2)}% of its residual ISI power arrives more than 30 symbols late: the signal bounces between the package and a structure 0.5 ns inside the board, which the bare board's own reflection also shows. The feedback taps reach 25 symbols.` : "This channel is its contributor's simulation, not a measurement.",
        `The energy fit uses 7 published transceivers and was tested on 6 others: median error ${(100 * f.median_error).toFixed(0)}%, worst ${(100 * f.worst_error).toFixed(0)}%. It mixes nodes from 5 to 28 nm and depends on loss only${c.loss_db < f.loss_range_db[0] ? "; this loss is outside its range" : ""}.`,
      ],
      sources: [c.source, "Losses: data/serdes/ieee_channels.json", "Official margins: data/serdes/com_results.json, IEEE 802-COM code run unmodified", "Calculation: vlsr/stack/steps/_copper_build.py, IEEE 802.3 Annex 93A and draft Annex 178A", "Energy fit: data/serdes/loss_energy_fit.json", ...Object.values<any>(d.circuits).map((x) => `${x.source}. ${x.url} (${x.what})`), ...d.state_of_the_art.map((x: any) => `${x.authors} ${x.title}. ${x.venue}. ${x.url} (${x.note})`), "Port bandwidths: TPU v4, 6 links at 50 GB/s, N. Jouppi et al., ISCA 2023, https://arxiv.org/abs/2304.01433; Ironwood, 1.2 TB/s of links counted both ways, Hot Chips 2025, https://hc2025.hotchips.org/assets/program/conference/day2/61_Google_Ironwood-Final.pdf; NVLink 5, 1.8 TB/s counted both ways, NVIDIA DGX SuperPOD GB200 reference architecture, 2025"],
    };
  },
};
