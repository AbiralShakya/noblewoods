import type { Ctx, Note } from "../types";
import { budget, swingLoss } from "../sheets/optics";

const at = { mod: "ring", laser: "dfb", rate: 112, metres: 50, warm: 0, heater: true, loss: "engine" };
const own = (ctx: Ctx) => { const d = ctx.all.optics; return d?.optics ? { d, b: budget(d, at) } : null; };

export const note: Note = {
  limit: "Conversion sets the energy, not distance. 50 m of fibre loses 0.02 dB of the 13.9 dB budget, and 2.2 of the 2.97 pJ/bit are the two electrical hops between each chip and its optical engine.",
  equations: [
    { eq: "P_laser (dBm) = sensitivity + Σ loss", value: (ctx) => { const x = own(ctx); return x && `${x.b.rx.toFixed(1).replace("-", "−")} + ${x.b.tot.toFixed(1)} = ${x.b.tx.toFixed(1)} dBm, ${x.b.mw.toFixed(2)} mW`; } },
    { eq: "e_laser = P_laser / (η R)", value: (ctx) => { const x = own(ctx); return x && `${x.b.mw.toFixed(2)} mW / (${x.b.wpe.toFixed(3)} × ${at.rate} Gb/s) = ${x.b.parts.laser.toFixed(3)} pJ/bit`; } },
    { eq: "OMA = |T(λ, 0 V) − T(λ, 1.6 V)| P", value: (ctx) => { const x = own(ctx); return x && `${swingLoss(x.d).toFixed(1)} dB below the laser for the measured ring, with ${x.d.ring.off_resonance_loss_db} dB off resonance`; } },
    { eq: "ΔT for one dip width = FWHM / (dλ/dT)", value: (ctx) => { const x = own(ctx); return x && `${(1000 * x.d.ring.fwhm_nm).toFixed(0)} pm / ${(1000 * x.d.ring.drift_nm_per_k).toFixed(0)} pm/K = ${(x.d.ring.fwhm_nm / x.d.ring.drift_nm_per_k).toFixed(1)} K`; } },
  ],
  consequence: "Light is used where copper does not reach, beyond about 1.5 m at 200 Gb/s a pair, and the engine is put beside the chip to shorten the electrical hop. At 900 GB/s each way the published co-packaged figure of 6.25 pJ/bit is 45 W against 15 W for copper at its reach.",
  sweeps: [
    { change: "2 km of fibre in place of 50 m", set: { metres: 2000 }, result: "The loss rises by 0.8 dB to 14.7 dB and the total to 3.00 pJ/bit from 2.97." },
    { change: "Ring loss from its measured levels, 9.2 dB in place of 2 dB", set: { loss: "levels" }, result: "Each laser must give 19.6 mW in place of 3.8. The total rises to 3.67 pJ/bit." },
    { change: "Mach-Zehnder modulator", set: { mod: "mzm" }, result: "3.64 pJ/bit. The driver takes 0.78 pJ/bit and no heater is needed." },
    { change: "10 K of warming with the heater off", set: { warm: 10, heater: false }, result: "The dip moves 0.59 nm, 1.7 times its width. The gap between levels falls from 0.15 of the laser to 0.02." },
  ],
  open: "The receiver's −8.2 dBm is a modulation amplitude and the default budget compares it with unmodulated laser power, so the laser is under-priced by about 5 times for the measured ring. The option accuracy.optics: modulation_amplitude corrects it: an optical link of the rack goes from 5.70 to 6.30 pJ/bit and a token on 576 chips costs 0.3% more. Reading the ring paper's operating point the other way gives 8.0 dB in place of 9.2. Clock recovery, serialisers, control and power conversion are missing, which is why the parts explain 20 to 28% of three published links. The heater figure assumes half a free spectral range of tuning on average.",
};
