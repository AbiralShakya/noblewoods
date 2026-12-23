import { createElement } from "react";
import type { StackView } from "../types";
import { ringState } from "../scenes/optics";
import { OpticsSheet, PART, budget, swingLoss } from "../sheets/optics";

const signed = (v: number, n = 1) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(n)}`;

export const view: StackView = {
  id: "optics", order: 85, title: "Optical link", about: "Four wavelengths on one fibre: the parts in order, the light left after each, the ring that modulates, and the energy per bit.",
  options: { mod: "ring", laser: "dfb", rate: 112, metres: 50, warm: 0, heater: true, loss: "engine", port: 900 },
  sheet: (ctx, o) => createElement(OpticsSheet, { ctx, o }),
  controls: (_, o, set) => [
    { type: "select", label: "Modulator", options: [["ring", "Microring"], ["mzm", "Mach-Zehnder"]], value: o.mod, set: (mod) => set({ mod }) },
    { type: "select", label: "Laser", options: [["dfb", "One per colour"], ["comb", "Comb, many colours"]], value: o.laser, set: (laser) => set({ laser }) },
    { type: "select", label: "Rate per colour", options: [100, 112, 200, 224].map((r) => [r, `${r} Gb/s`]), value: o.rate, set: (v) => set({ rate: Number(v) }) },
    { type: "select", label: "Fibre", options: [2, 50, 500, 2000].map((m) => [m, m < 1000 ? `${m} m` : "2 km"]), value: o.metres, set: (v) => set({ metres: Number(v) }) },
    ...(o.mod === "ring" ? [
      { type: "select" as const, label: "Ring loss", options: [["engine", "2 dB, assumed"], ["measured", "6.9 dB, measured loss"], ["levels", "9.2 dB, measured levels"]] as Array<[string, string]>, value: o.loss, set: (loss: string) => set({ loss }) },
      { type: "slider" as const, label: "Chip warms by", min: 0, max: 30, step: .5, value: o.warm, unit: "K", set: (warm: number) => set({ warm }) },
      { type: "check" as const, label: "Heater holds the ring in place", value: o.heater, set: (heater: boolean) => set({ heater }) },
    ] : []),
    { type: "select", label: "Port, each way", options: [225, 450, 900, 1800].map((v) => [v, `${v.toLocaleString("en-US")} GB/s`]), value: o.port, set: (v) => set({ port: Number(v) }) },
  ],
  facts: (ctx, o) => {
    const d = ctx.data, b: any = budget(d, o), R = d.ring, s: any = ringState(d, o), ring = o.mod === "ring", S = d.stanford, need = S.laser_dbm - S.split_db - S.margin_db, same: any = budget(d, { ...o, rate: 100, metres: 50, mod: o.mod, laser: "dfb" }), shares = d.published.map((x: any) => x.share), bc = d.cited[0], plug = d.cited[1], lost = ring && !o.heater && o.warm > 0;
    return {
      warning: lost ? `Without the heater, ${o.warm} K moves the ring ${s.drift.toFixed(2)} nm, ${(s.drift / R.fwhm_nm).toFixed(1)} times its width. The two light levels are ${s.er.toFixed(1)} dB apart${s.one < s.two ? " and swapped" : ""}.` : `The parts with a source add up to ${(100 * Math.min(...shares)).toFixed(0)} to ${(100 * Math.max(...shares)).toFixed(0)}% of three published links. The total is a floor, not an estimate.`,
      bars: { unit: "pJ/bit", parts: Object.entries<number>(b.parts).map(([k, v]) => [PART[k] ?? k, v]) },
      rows: [
        ["Total, parts with a source", `${b.total.toFixed(2)} pJ/bit`], ["Without the hops to the chips", `${(b.total - b.parts.host_xsr_hops).toFixed(2)} pJ/bit`], ["Light leaving each laser", `${b.mw.toFixed(1)} mW, ${signed(b.tx)} dBm`], ["Lost on the way, with margin", `${b.tot.toFixed(1)} dB`], ["Photodiode needs", `${signed(b.rx)} dBm`],
        ...(ring ? [["Ring light levels, on and off", `${s.er.toFixed(1)} dB apart`] as [string, string], ...(o.warm ? [["Heater reserve for this warming", `${s.heat.toFixed(1)} mW`] as [string, string]] : [])] : []),
        ["Published", ""], [`${bc.maker} ${bc.part}, ${bc.year}`, `${bc.pj_per_bit.toFixed(2)} pJ/bit`], [`${plug.maker}'s figure for a pluggable, ${plug.year}`, `${plug.pj_per_bit.toFixed(1)} pJ/bit`], [`${d.cited[2].maker} ${d.cited[2].part}, ${d.cited[2].year}`, `${d.cited[2].pj_per_bit} pJ/bit, no laser`],
        ["Laser light at 100 Gb/s, here", `${signed(same.tx)} dBm`], ["Stanford design study, 2021", `${signed(need)} dBm at least`],
      ],
      equations: ["laser (dBm) = needed at photodiode + losses (dB)", "laser energy = light ÷ efficiency ÷ rate", ...(ring ? ["T = (a² − 2ra cos φ + r²) / (1 − 2ra cos φ + r²a²)", `a = ${R.a.toFixed(3)}, r = ${R.r.toFixed(3)},  φ = 2π × detuning / ${R.fsr_nm} nm`] : [])],
      notes: [
        `What is missing: TeraPHY's own breakdown gives ${(100 * d.teraphy["Clock generation (PLL)"] / 4.91).toFixed(0)}% to clock generation and ${(100 * (d.teraphy["Receiver, digital"] + d.teraphy["Transmitter, digital"]) / 4.91).toFixed(0)}% to digital circuits. The parts here have neither, nor clock recovery, control or power conversion.`,
        "Broadcom's figure includes the laser; the article does not say whether the switch chip's own drivers are in it. Meta measured the same switch and found 65% less optics power than pluggable modules (ECOC 2025). The pluggable needs a signal processor because its electrical path is long.",
        `The Stanford study plans for ${signed(S.laser_dbm)} dBm shared by two lanes and has ${S.margin_db} dB to spare, so it needs ${signed(need)} dBm per lane. It counts more loss than this budget (${(S.losses_db.reduce((a: number, x: number) => a + x, 0) + S.crossing_db).toFixed(1)} dB) and a better receiver (${signed(S.sensitivity_dbm)} dBm). It is a calculation, not a measurement.`,
        `Laser efficiency into fibre is ${(100 * d.laser_module.ours).toFixed(0)}% here, from one laser chip. A complete laser module for co-packaged optics measured ${(100 * d.laser_module.efficiency).toFixed(1)}%.`,
        ...(ring ? [
          `The ring is a published one: ${R.radius_um} µm radius, a dip every ${R.fsr_nm} nm that is ${R.fwhm_nm} nm wide. Silicon's index grows with temperature, so 1 K moves the dip about ${(1000 * R.drift_nm_per_k).toFixed(0)} pm (estimated from silicon alone). A heater can only push it one way, so it must start warm.`,
          `The receiver's figure of ${signed(b.rx)} dBm is a modulation amplitude, the difference between the outer light levels (Patel et al., JSSC 2022, section VI). The engine sets it against the laser's power less the ring's loss, which leaves out the modulation penalty. At the published bias the two levels differ by ${swingLoss(d).toFixed(1)} dB less than the laser, with the loss off resonance.`,
          `The engine assumes 2 dB for the ring. The measured ring works at its −6 dB point and loses ${R.off_resonance_loss_db} dB more, which would raise the laser ${(10 ** ((R.bias_loss_db + R.off_resonance_loss_db - d.assumed.ring_insertion_db) / 10)).toFixed(1)} times. Its heater also needs ${R.heater_mw_per_pi} mW where the engine has ${d.engine_heater_mw_per_pi}.`,
        ] : ["Four Mach-Zehnder modulators need a multiplexer to share a fibre. The engine's budget has no loss for it; the Stanford study counts 3 dB."]),
        `Assumed, not sourced: ${ring ? "ring loss 2 dB, " : ""}margin 2 dB, two connectors, fibre 0.4 dB/km, waveguide 1 cm on each chip.`,
      ],
      sources: ["Budget: vlsr/optical_link.py", ...d.cited.map((x: any) => `${x.authors}. ${x.title}. ${x.venue}. ${x.url}. "${x.sentence}"`), "S. Amiralizadeh et al. (Meta), Co-packaged Optics Technology Evaluation for Hyperscale Data Center Fabric Switches, ECOC 2025", "Receiver sensitivity as modulation amplitude: D. Patel, A. Sharif-Bakhtiar and T. Chan Carusone, IEEE JSSC 2022. https://doi.org/10.1109/JSSC.2022.3218558", "Copper and fibre in a TPU rack: P. Makhija, TPU Rack Overview, Hot Chips 2025. https://hc2025.hotchips.org/assets/program/tutorials/HC2025.T1DCRacks.S7.Pankaj.pdf", S.source, d.laser_module.source, `Ring: ${R.source}`, "Ring equation: W. Bogaerts et al., Laser & Photonics Reviews 6 (2012) 47. https://doi.org/10.1002/lpor.201100017", "Silicon index: J. Komma et al., Applied Physics Letters 101 (2012). https://doi.org/10.1063/1.4738989", ...Object.values<string>(d.sources)],
    };
  },
};
