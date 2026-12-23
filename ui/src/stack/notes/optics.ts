import type { Ctx, Note } from "../types";
import { budget, swingLoss } from "../sheets/optics";

const at = { mod: "ring", laser: "dfb", rate: 112, metres: 50, warm: 0, heater: true, loss: "engine" };
const own = (ctx: Ctx) => { const d = ctx.all.optics; return d?.optics ? { d, b: budget(d, at) } : null; };

export const note: Note = {
  equations: [
    { eq: "P_laser (dBm) = sensitivity + Σ loss", value: (ctx) => { const x = own(ctx); return x && `${x.b.rx.toFixed(1).replace("-", "−")} + ${x.b.tot.toFixed(1)} = ${x.b.tx.toFixed(1)} dBm, ${x.b.mw.toFixed(2)} mW`; } },
    { eq: "e_laser = P_laser / (η R)", value: (ctx) => { const x = own(ctx); return x && `${x.b.mw.toFixed(2)} mW / (${x.b.wpe.toFixed(3)} × ${at.rate} Gb/s) = ${x.b.parts.laser.toFixed(3)} pJ/bit`; } },
    { eq: "OMA = |T(λ, 0 V) − T(λ, 1.6 V)| P", value: (ctx) => { const x = own(ctx); return x && `${swingLoss(x.d).toFixed(1)} dB below the laser for the measured ring, with ${x.d.ring.off_resonance_loss_db} dB off resonance`; } },
    { eq: "ΔT for one dip width = FWHM / (dλ/dT)", value: (ctx) => { const x = own(ctx); return x && `${(1000 * x.d.ring.fwhm_nm).toFixed(0)} pm / ${(1000 * x.d.ring.drift_nm_per_k).toFixed(0)} pm/K = ${(x.d.ring.fwhm_nm / x.d.ring.drift_nm_per_k).toFixed(1)} K`; } },
  ],
  sweeps: [
    { change: "2 km of fibre in place of 50 m", set: { metres: 2000 } },
    { change: "Ring loss from its measured levels, 9.2 dB in place of 2 dB", set: { loss: "levels" } },
    { change: "Mach-Zehnder modulator", set: { mod: "mzm" } },
    { change: "10 K of warming with the heater off", set: { warm: 10, heater: false } },
  ],
};
