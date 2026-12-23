import type { Ctx, Opt, Scene, StackView } from "../types";
import { buildCopper, stage, traces } from "../scenes/copper";
import { axes, clipTo, key, line } from "../scenes/links";

const EQ: Array<[string, string]> = [["channel", "None"], ["ctle", "Transmit taps, CTLE"], ["ffe", "and receive taps"], ["all", "and feedback"]];
const pick = (ctx: Ctx, o: Opt) => { const ch = ctx.data.channels[o.channel], k = ch.cases[o.pkg] ?? ch.cases[0]; return { ...ch, ...k }; };
let kept: { k: string; v: number[][] } = { k: "", v: [] };
const signed = (v: number) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}`;

export const view: StackView = {
  id: "copper", order: 80, title: "Copper SerDes", about: "A serial link over copper: one die sends four-level symbols, the channel smears them, and the other die undoes the smear. Channels are the IEEE 802.3 task forces' own files.",
  options: { channel: "KR-CR_CH01_8dBHost_1m26AWG_8dBHost", pkg: 0, eq: "all", noise: true },
  build: (ctx, o) => buildCopper({ d: ctx.data, c: pick(ctx, o) }, o) as unknown as Scene,
  controls: (ctx, o, set) => [
    { type: "select", label: "Channel", options: Object.entries<any>(ctx.data.channels).map(([k, c]) => [k, `${c.loss_db.toFixed(0)} dB, ${c.label}`]), value: o.channel, set: (channel) => set({ channel }) },
    { type: "select", label: "Package traces", options: ctx.data.channels[o.channel].cases.map((c: any, i: number) => [i, `${c.tx_mm[0]} mm and ${c.rx_mm[0]} mm`]), value: o.pkg, set: (v) => set({ pkg: Number(v) }) },
    { type: "check", label: "Noise and jitter in the eye", value: o.noise, set: (noise) => set({ noise }) },
  ],
  tools: (_, o, set) => [{ type: "select", label: "Equaliser", options: EQ, value: o.eq, set: (eq) => set({ eq }) }],
  facts: (ctx, o) => {
    const c = pick(ctx, o), d = ctx.data, f = d.fit, n = d.noise[c.kind], e = f.a + f.b * c.loss_db, dj = c.kind === "dj", s = c.sigma_mv, of = c.official, sir = o.eq === "all" ? c.sir_db : c.stage_sir_db[o.eq];
    return {
      rows: [
        ["Rate per pair", `${2 * c.baud_gbd} Gb/s, PAM4`], [`Loss at ${c.nyquist_ghz.toFixed(1)} GHz`, `${c.loss_db.toFixed(1)} dB`], ["The contributor's figure", c.contributor_loss_db ? `${c.contributor_loss_db.toFixed(1)} dB` : "not given"],
        ["Signal over smear, this stage", `${signed(sir)} dB`], ["Fully equalised, official code", `${of.sir_db.toFixed(1)} dB`],
        ["Channel operating margin, ours", `${signed(c.margin_db)} dB`], ["Official code, same receiver", `${signed(of.com_before_mlse_db)} dB`], ...(dj ? [["Official, with sequence detection", `${signed(of.com_db)} dB`] as [string, string]] : []), ["Needed to pass", `${c.pass_db.toFixed(0)} dB`],
        ["Energy, from the fit", `${e.toFixed(2)} pJ/bit`], ["Published transceivers", ""], ...d.state_of_the_art.map((x: any) => [`${x.maker}, ${x.part}, ${x.year}`, `${x.bound ? "under " : ""}${x.pj_per_bit} pJ/bit, ${x.loss_db} dB`] as [string, string]),
      ],
      bars: { unit: "mV rms", parts: [["Smear left over", s.isi], ["Crosstalk", s.crosstalk], ["Receiver noise", s.receiver], ["Transmitter noise", s.transmitter], ["Jitter", s.jitter], ...(dj ? [["Quantiser, 6 bits", s.quantiser] as [string, number]] : [])] },
      equations: ["y = Σ a_k h(t − kT)", "margin = 20 log₁₀(level ÷ interference)", `level = ${c.levels_mv.toFixed(2)} mV`, `interference = ${c.interference_mv.toFixed(2)} mV`, `energy = ${f.a.toFixed(3)} + ${f.b.toFixed(3)} × loss (dB)`],
      warning: c.margin_db < c.pass_db ? (of.com_db >= c.pass_db ? "Below the pass line without sequence detection. The official code passes it with sequence detection." : `Below the ${c.pass_db} dB pass line, in our calculation and in the official one.`) : undefined,
      notes: [
        `Noise is IEEE COM's own: receiver ${n.receiver}, transmitter signal to noise ${n.snr_tx_db} dB, random jitter ${n.random_jitter_ui} of a symbol rms, a further ±${n.dual_dirac_ui} of a symbol, error rate ${n.error_rate} before error correction.`,
        `The ${dj ? "analog equaliser gain" : "transmit taps and analog gain"} come from the official run${dj ? ", which also chose no transmit shaping" : ""}. The receiver taps, timing, noise and margin are our own calculation.`,
        ...(dj ? [`The official margin step leaves out the quantiser noise that passes the main tap. Copying that gives ${signed(c.margin_like_official_db)} dB; ours keeps it.`] : []),
        `Interpolated: the file is read between its points in amplitude and phase, extended to zero frequency, and taken as zero above ${c.file_top_ghz.toFixed(0)} GHz. The pulse is computed at 32 points a symbol and drawn at 16, in straight lines.`,
        c.measured ? "This channel was measured on real boards." : "This channel is its contributor's simulation, not a measurement.",
        `Energy is a straight line through 7 published transceivers, tested on 6 others: median error ${(100 * f.median_error).toFixed(0)}%, worst ${(100 * f.worst_error).toFixed(0)}%. It mixes nodes from 5 to 28 nm and depends on loss only${c.loss_db < f.loss_range_db[0] ? "; this loss is outside its range" : ""}.`,
        `Dies are drawn far larger than they are, and the ${c.medium === "cable" ? "cable" : "board"} far shorter. The size of a moving bead is the symbol's level, falling evenly to the channel's loss.`,
      ],
      sources: [c.source, "Losses: data/serdes/ieee_channels.json", "Official margins: data/serdes/com_results.json, IEEE 802-COM code run unmodified", "Our calculation: vlsr/stack/steps/_copper_build.py, IEEE 802.3 Annex 93A and draft Annex 178A", "Energy fit: data/serdes/loss_energy_fit.json", ...d.state_of_the_art.map((x: any) => `${x.authors} ${x.title}. ${x.venue}. ${x.url} (${x.note})`)],
    };
  },
  plot: {
    height: 318, title: (_, o) => `One symbol's pulse, and the eye after: ${o.eq === "channel" ? "no equaliser" : o.eq === "ctle" ? "transmit taps and CTLE" : o.eq === "ffe" ? "receive taps" : "decision feedback"}`,
    draw(c, w, _h, ctx, o, _s, css) {
      const d = ctx.data, k = pick(ctx, o), S = d.samples_per_symbol, a = { x: 34, y: 22, w: w - 42, h: 88 }, b = { x: 34, y: 150, w: w - 42, h: 148 }, st = stage(d, k, o.eq), raw = k.waves_mv.channel, r0 = Math.max(...raw), from = -6, to = 14;
      const [X, Y] = axes(c, css, a, { min: from, max: to, ticks: [-5, 0, 5, 10].map((v) => [v, v === 10 ? "10 symbols" : String(v)]) }, { min: -.75, max: 1.45, ticks: [[0, "0"], [1, "1"]] }) as any;
      const pts = (h: number[], m: number, fix: (t: number) => number = () => 0) => { const out: Array<[number, number]> = []; for (let i = (from - d.first_symbol) * S; i <= (to - d.first_symbol) * S; i++) { const t = i / S + d.first_symbol; out.push([X(t), Y(h[i] / m - fix(t))]); } return out; };
      key(c, css, a.x, 9, o.eq === "channel" ? [[css("--ink-3"), "from the channel"]] : [[css("--ink-3"), "from the channel"], [css("--s1"), "after this equaliser, both scaled to 1"]]);
      clipTo(c, a, () => { line(c, css("--ink-3"), pts(raw, r0)); if (o.eq !== "channel") { line(c, css("--s1"), pts(st.h, st.main, (t) => { const z = st.dfe.find(([q]: number[]) => q === Math.round(t)); return z ? z[1] : 0; }), 1.8); c.fillStyle = css("--s1"); for (let q = from; q <= to; q++) { const z = st.dfe.find(([x]: number[]) => x === q); c.beginPath(); c.arc(X(q), Y(st.h[(q - d.first_symbol) * S] / st.main - (z ? z[1] : 0)), 2.1, 0, 7); c.fill(); } } });
      const id = [o.channel, o.pkg, o.eq, o.noise].join(); if (kept.k !== id) kept = { k: id, v: traces(d, k, o.eq, o.noise) };
      const [U, V] = axes(c, css, b, { min: 0, max: 32, ticks: [[0, "−1"], [16, "sample"], [32, "+1 symbol"]] }, { min: -1.75, max: 1.75, ticks: [[-1, "−1"], [-1 / 3, "−⅓"], [1 / 3, "⅓"], [1, "1"]] }) as any;
      clipTo(c, b, () => { c.globalAlpha = .17; for (const t of kept.v) line(c, css("--s1"), t.map((v, i) => [U(i), V(v)]), 1); c.globalAlpha = 1; });
    },
    note: (ctx, o) => { const k = pick(ctx, o); return `240 random symbols. ${o.noise ? (["ffe", "all"].includes(o.eq) ? "With the noise and jitter listed." : "Noise is added only from the receive taps on.") : "Without noise."}${k.ffe.w.length < 2 && o.eq === "ffe" ? " This receiver has no receive taps." : ""}${o.eq === "all" ? " Feedback switches between symbols, which makes the steps." : ""}`; },
  },
};
