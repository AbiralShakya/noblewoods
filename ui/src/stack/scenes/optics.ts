// @ts-nocheck
const ORDER = ["laser_to_fiber", "fiber_to_tx_pic", "tx_waveguide", "modulator", "tx_pic_to_fiber", "connectors", "fiber", "fiber_to_rx_pic", "demux", "rx_waveguide", "margin"];
/** The engine's budget with another fibre length or modulator loss: more loss, more laser power, the same receiver. */
export function budget(d, o) {
  const b = d.optics[`${o.mod}/${o.laser}/${o.rate}`], R = d.ring, own = o.mod === "ring" && o.loss === "measured", L = { ...b.losses_db, fiber: d.fiber_db_per_m * o.metres, ...(own ? { modulator: R.bias_loss_db + R.off_resonance_loss_db } : {}) }, tot = Object.values(L).reduce((a, x) => a + x, 0), mw = 10 ** ((b.sensitivity_dbm + tot) / 10), wpe = b.laser_optical_mw / b.laser_electrical_mw, parts = { ...b.parts_pj_per_bit, laser: mw / wpe / o.rate };
  let p = 10 * Math.log10(mw); const steps = [["laser", p]]; for (const k of ORDER) steps.push([k, (p -= L[k])]);
  return { L, tot, mw, wpe, parts, steps, total: Object.values(parts).reduce((a, x) => a + x, 0), rx: b.sensitivity_dbm, tx: 10 * Math.log10(mw) };
}
/** Power passed by an all-pass ring (Bogaerts 2012, equation 2), and where the laser sits on it. */
export const ringT = (R, nm) => { const c = Math.cos((2 * Math.PI * nm) / R.fsr_nm), { a, r } = R; return (a * a - 2 * r * a * c + r * r) / (1 - 2 * a * r * c + (r * a) ** 2); };
export function ringState(d, o) { const R = d.ring, drift = R.drift_nm_per_k * o.warm, shift = o.heater ? 0 : drift, swing = (R.shift_pm_per_v * R.swing_v) / 1000, one = ringT(R, R.bias_nm - shift), two = ringT(R, R.bias_nm - shift - swing), db = (x) => 10 * Math.log10(x); return { drift, shift, swing, one, two, er: Math.abs(db(one / two)), open: (one - two) , heat: drift / (R.heater_pm_per_mw / 1000), db }; }
