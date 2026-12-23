import type { Scene, StackView } from "../types";
import { NAMES, budget, buildOptics, ringState, ringT } from "../scenes/optics";
import { axes, clipTo, key, line } from "../scenes/links";

const PART: Record<string, string> = { laser: "Laser", ring_heater: "Ring heater", modulator_and_driver: "Modulator and its driver", tia: "Receiver amplifier", host_xsr_hops: "Two hops to the chips (upper bound)" };
const signed = (v: number, n = 1) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(n)}`;
const PUB: Record<string, string> = { priyadarshi2026_hoti_xpo: "Pluggable module, 2026", sun2020_vlsi_teraphy: "TeraPHY engine, 2020", moralis2020_oe: "Ring engine, 2020" };

export const view: StackView = {
  id: "optics", order: 85, title: "Optical link", about: "Four colours of light on one fibre, with the engine's power budget. Parts are in order along the link but not to scale.",
  options: { mod: "ring", laser: "dfb", rate: 112, metres: 50, warm: 0, heater: true, loss: "engine", plot: "power", zoom: "link" },
  build: (ctx, o) => buildOptics({ data: ctx.data }, o) as unknown as Scene,
  controls: (_, o, set) => [
    { type: "select", label: "Modulator", options: [["ring", "Microring"], ["mzm", "Mach-Zehnder"]], value: o.mod, set: (mod) => set({ mod, ...(mod === "mzm" && o.plot === "ring" ? { plot: "power" } : {}) }) },
    { type: "select", label: "Laser", options: [["dfb", "One per colour"], ["comb", "Comb, many colours"]], value: o.laser, set: (laser) => set({ laser }) },
    { type: "select", label: "Rate per colour", options: [100, 112, 200, 224].map((r) => [r, `${r} Gb/s`]), value: o.rate, set: (v) => set({ rate: Number(v) }) },
    { type: "select", label: "Fibre", options: [2, 50, 500, 2000].map((m) => [m, m < 1000 ? `${m} m` : "2 km"]), value: o.metres, set: (v) => set({ metres: Number(v) }) },
    ...(o.mod === "ring" ? [
      { type: "select" as const, label: "Ring loss", options: [["engine", "2 dB, assumed"], ["measured", "6.9 dB, measured"]] as Array<[string, string]>, value: o.loss, set: (loss: string) => set({ loss }) },
      { type: "slider" as const, label: "Chip warms by", min: 0, max: 30, step: .5, value: o.warm, unit: "K", set: (warm: number) => set({ warm, plot: "ring" }) },
      { type: "check" as const, label: "Heater holds the ring in place", value: o.heater, set: (heater: boolean) => set({ heater, plot: "ring" }) },
    ] : []),
  ],
  tools: (_, o, set, look, scene) => [
    { type: "select", label: "Zoom to", options: [["link", "Link"], ["mod", "Modulators"]], value: o.zoom, set: (zoom) => { set({ zoom }); if (scene) look(scene.views[zoom]); } },
    { type: "select", label: "Plot", options: [["power", "Power"], ...(o.mod === "ring" ? [["ring", "Ring"] as [string, string]] : []), ["published", "Published"]], value: o.plot, set: (plot) => set({ plot }) },
  ],
  facts: (ctx, o) => {
    const d = ctx.data, b: any = budget(d, o), R = d.ring, s: any = ringState(d, o), ring = o.mod === "ring", S = d.stanford, need = S.laser_dbm - S.split_db - S.margin_db, same: any = budget(d, { ...o, rate: 100, metres: 50, mod: o.mod, laser: "dfb" }), shares = d.published.map((x: any) => x.share), bc = d.cited[0], plug = d.cited[1], lost = ring && !o.heater && o.warm > 0;
    return {
      warning: lost ? `Without the heater, ${o.warm} K moves the ring ${s.drift.toFixed(2)} nm, ${(s.drift / R.fwhm_nm).toFixed(1)} times its width. The two light levels are ${s.er.toFixed(1)} dB apart${s.one < s.two ? " and swapped" : ""}.` : `The parts we can source add up to only ${(100 * Math.min(...shares)).toFixed(0)} to ${(100 * Math.max(...shares)).toFixed(0)}% of three published links. Read our total as a floor, not an estimate.`,
      bars: { unit: "pJ/bit", parts: Object.entries<number>(b.parts).map(([k, v]) => [PART[k] ?? k, v]) },
      rows: [
        ["Total, our parts", `${b.total.toFixed(2)} pJ/bit`], ["Without the hops to the chips", `${(b.total - b.parts.host_xsr_hops).toFixed(2)} pJ/bit`], ["Light leaving each laser", `${b.mw.toFixed(1)} mW, ${signed(b.tx)} dBm`], ["Lost on the way, with margin", `${b.tot.toFixed(1)} dB`], ["Photodiode needs", `${signed(b.rx)} dBm`],
        ...(ring ? [["Ring light levels, on and off", `${s.er.toFixed(1)} dB apart`] as [string, string], ...(o.warm ? [["Heater reserve for this warming", `${s.heat.toFixed(1)} mW`] as [string, string]] : [])] : []),
        ["Published", ""], [`${bc.maker} ${bc.part}, ${bc.year}`, `${bc.pj_per_bit.toFixed(2)} pJ/bit`], [`${plug.maker}'s figure for a pluggable, ${plug.year}`, `${plug.pj_per_bit.toFixed(1)} pJ/bit`], [`${d.cited[2].maker} ${d.cited[2].part}, ${d.cited[2].year}`, `${d.cited[2].pj_per_bit} pJ/bit, no laser`],
        ["Laser light at 100 Gb/s, ours", `${signed(same.tx)} dBm`], ["Stanford design study, 2021", `${signed(need)} dBm at least`],
      ],
      equations: ["laser (dBm) = needed at photodiode + losses (dB)", "laser energy = light ÷ efficiency ÷ rate", ...(ring ? ["T = (a² − 2ra cos φ + r²) / (1 − 2ra cos φ + r²a²)", `a = ${R.a.toFixed(3)}, r = ${R.r.toFixed(3)},  φ = 2π × detuning / ${R.fsr_nm} nm`] : [])],
      notes: [
        `What is missing: TeraPHY's own breakdown gives ${(100 * d.teraphy["Clock generation (PLL)"] / 4.91).toFixed(0)}% to clock generation and ${(100 * (d.teraphy["Receiver, digital"] + d.teraphy["Transmitter, digital"]) / 4.91).toFixed(0)}% to digital circuits. Our parts have neither, nor clock recovery, control or power conversion.`,
        "Broadcom's figure includes the laser; the article does not say whether the switch chip's own drivers are in it. Meta measured the same switch and found 65% less optics power than pluggable modules (ECOC 2025). The pluggable needs a signal processor because its electrical path is long.",
        `The Stanford study plans for ${signed(S.laser_dbm)} dBm shared by two lanes and has ${S.margin_db} dB to spare, so it needs ${signed(need)} dBm per lane. It counts more loss than ours (${(S.losses_db.reduce((a: number, x: number) => a + x, 0) + S.crossing_db).toFixed(1)} dB) and a better receiver (${signed(S.sensitivity_dbm)} dBm). It is a calculation, not a measurement.`,
        `Laser efficiency into fibre is ${(100 * d.laser_module.ours).toFixed(0)}% here, from one laser chip. A complete laser module for co-packaged optics measured ${(100 * d.laser_module.efficiency).toFixed(1)}%.`,
        ...(ring ? [
          `The ring is a published one: ${R.radius_um} µm radius, a dip every ${R.fsr_nm} nm that is ${R.fwhm_nm} nm wide. Silicon's index grows with temperature, so 1 K moves the dip about ${(1000 * R.drift_nm_per_k).toFixed(0)} pm (our estimate, silicon only). A heater can only push it one way, so it must start warm.`,
          `The engine assumes 2 dB for the ring. The measured ring works at its −6 dB point and loses ${R.off_resonance_loss_db} dB more, which would raise the laser ${(10 ** ((R.bias_loss_db + R.off_resonance_loss_db - d.assumed.ring_insertion_db) / 10)).toFixed(1)} times. Its heater also needs ${R.heater_mw_per_pi} mW where the engine has ${d.engine_heater_mw_per_pi}.`,
        ] : ["Four Mach-Zehnder modulators need a multiplexer to share a fibre. The engine's budget has no loss for it; the Stanford study counts 3 dB."]),
        `Assumed, not sourced: ${ring ? "ring loss 2 dB, " : ""}margin 2 dB, two connectors, fibre 0.4 dB/km, waveguide 1 cm on each chip.`,
        "The size of a moving bead follows the light left at that point.",
      ],
      sources: ["Budget: vlsr/optical_link.py", ...d.cited.map((x: any) => `${x.authors}. ${x.title}. ${x.venue}. ${x.url}. "${x.sentence}"`), "S. Amiralizadeh et al. (Meta), Co-packaged Optics Technology Evaluation for Hyperscale Data Center Fabric Switches, ECOC 2025", S.source, d.laser_module.source, `Ring: ${R.source}`, "Ring equation: W. Bogaerts et al., Laser & Photonics Reviews 6 (2012) 47. https://doi.org/10.1002/lpor.201100017", "Silicon index: J. Komma et al., Applied Physics Letters 101 (2012). https://doi.org/10.1063/1.4738989", ...Object.values<string>(d.sources)],
    };
  },
  plot: {
    height: 236,
    title: (_, o) => (o.plot === "power" ? "Light power along the link, in dBm" : o.plot === "ring" ? "Light the ring lets past, against wavelength" : "Our parts beside published links"),
    draw(c, w, h, ctx, o, _s, css) {
      const d = ctx.data, b: any = budget(d, o);
      if (o.plot === "power") {
        const lo = Math.floor((b.rx - 3) / 5) * 5, hi = Math.ceil((b.tx + 1) / 5) * 5, box = { x: 38, y: 22, w: w - 46, h: h - 100 }, n = b.steps.length, ticks: Array<[number, string]> = []; for (let v = lo; v <= hi; v += 5) ticks.push([v, signed(v, 0)]);
        const [X, Y]: any = axes(c, css, box, { min: 0, max: n, ticks: [] }, { min: lo, max: hi, ticks } as any);
        b.steps.forEach(([k, v]: [string, number], i: number) => { c.fillStyle = css(k === "margin" ? "--s2" : "--s1"); c.globalAlpha = k === "margin" ? .8 : .75; c.fillRect(X(i) + 3, Y(v), X(1) - X(0) - 6, Y(lo) - Y(v)); c.globalAlpha = 1; c.save(); c.translate(X(i + .5) + 3, box.y + box.h + 8); c.rotate(-Math.PI / 3.4); c.fillStyle = css("--ink-2"); c.textAlign = "right"; c.fillText(k === "laser" ? "laser" : (NAMES as any)[k], 0, 4); c.restore(); });
        line(c, css("--danger"), [[box.x, Y(b.rx)], [box.x + box.w, Y(b.rx)]], 1.4, [4, 3]); key(c, css, box.x, 9, [[css("--danger"), `photodiode needs ${signed(b.rx)}`], [css("--s2"), "margin kept for ageing"]]);
      } else if (o.plot === "ring") {
        const R = d.ring, s: any = ringState(d, o), box = { x: 34, y: 24, w: w - 42, h: h - 48 }, far = 1.9, [X, Y] = axes(c, css, box, { min: -.6, max: far, ticks: [[-.5, "−0.5"], [0, "0"], [.5, "0.5"], [1, "1"], [1.5, "1.5 nm"]] }, { min: 0, max: 1.05, ticks: [[0, "0"], [.5, "½"], [1, "1"]] }) as any, curve = (z: number) => Array.from({ length: 501 }, (_, i) => { const x = -.6 + ((far + .6) * i) / 500; return [X(x), Y(ringT(R, x - z))] as [number, number]; });
        key(c, css, box.x, 9, [[css("--s1"), "0 V"], [css("--s2"), `${R.swing_v} V`], [css("--ink"), "laser"]]);
        clipTo(c, box, () => { if (s.shift) line(c, css("--ink-3"), curve(0), 1, [3, 3]); line(c, css("--s1"), curve(s.shift), 1.8); line(c, css("--s2"), curve(s.shift + s.swing), 1.8); line(c, css("--ink"), [[X(R.bias_nm), box.y], [X(R.bias_nm), box.y + box.h]], 1.3); for (const [v, k] of [[s.one, "--s1"], [s.two, "--s2"]] as const) { c.fillStyle = css(k); c.beginPath(); c.arc(X(R.bias_nm), Y(v), 4, 0, 7); c.fill(); } });
      } else {
        const rows: Array<[string, number, number]> = [[`${d.cited[1].maker}: pluggable, 2023`, d.cited[1].pj_per_bit, NaN], ...d.published.map((x: any) => [PUB[x.id] ?? x.id, x.pj_per_bit, x.ours]), [`${d.cited[0].maker}: co-packaged, 2024`, d.cited[0].pj_per_bit, b.total - b.parts.host_xsr_hops]], x0 = 178, top = 20, k = (w - x0 - 44) / 18, rh = (h - 26) / rows.length;
        key(c, css, 0, 7, [[css("--ink-3"), "published, pJ/bit"], [css("--s1"), "our parts for the same link"]]);
        rows.forEach(([t, v, u], i) => { const y = top + i * rh; c.textBaseline = "middle"; c.fillStyle = css("--ink-2"); c.fillText(t, 0, y + rh / 2 - 2); c.globalAlpha = .55; c.fillStyle = css("--ink-3"); c.fillRect(x0, y + 4, v * k, rh * .34); c.globalAlpha = 1; c.fillStyle = css("--ink"); c.fillText(v.toFixed(1), x0 + v * k + 5, y + 4 + rh * .17); if (u === u) { c.fillStyle = css("--s1"); c.fillRect(x0, y + 5 + rh * .36, u * k, rh * .34); c.fillStyle = css("--ink"); c.fillText(u.toFixed(1), x0 + u * k + 5, y + 5 + rh * .53); } }); c.textBaseline = "alphabetic";
      }
    },
    note: (ctx, o) => { const R = ctx.data.ring; return o.plot === "power" ? "Each bar is the power left after that part." : o.plot === "ring" ? `Wavelength from the cold ring's dip near ${R.wavelength_nm.toFixed(0)} nm. Dots are the two light levels sent.` : "Scopes differ: the pluggable and Broadcom rows include the laser; the two engines do not. The last row uses the settings above, without the hops to the chips."; },
  },
};
