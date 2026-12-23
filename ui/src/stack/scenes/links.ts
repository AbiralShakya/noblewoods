// @ts-nocheck
/** Plot helpers shared by the three link steps. */
export const rng = (seed) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
export const gauss = (r) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
/** Axes in a box, with ticks. Returns the two scales. */
export function axes(c: any, css: any, b: any, x: any, y: any): any[] {
  const X = (v) => b.x + ((v - x.min) / (x.max - x.min)) * b.w, Y = (v) => b.y + b.h - ((v - y.min) / (y.max - y.min)) * b.h;
  c.font = "11px Inter, sans-serif"; c.lineWidth = 1; c.strokeStyle = css("--rule"); c.fillStyle = css("--ink-3"); c.textBaseline = "middle"; c.textAlign = "right";
  for (const [v, t] of y.ticks) { c.beginPath(); c.moveTo(b.x, Y(v)); c.lineTo(b.x + b.w, Y(v)); c.stroke(); if (t !== "") c.fillText(t, b.x - 5, Y(v)); }
  c.textBaseline = "top"; c.textAlign = "center"; for (const [v, t] of x.ticks) c.fillText(t, Math.min(b.x + b.w - c.measureText(t).width / 2, Math.max(b.x + c.measureText(t).width / 2, X(v))), b.y + b.h + 4);
  c.textAlign = "left"; c.textBaseline = "alphabetic"; return [X, Y];
}
export function line(c: any, colour: string, pts: any, width = 1.6, dash: number[] = []) { c.strokeStyle = colour; c.lineWidth = width; c.setLineDash(dash); c.beginPath(); pts.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.stroke(); c.setLineDash([]); }
/** A key along one row: [colour, text]. */
export function key(c: any, css: any, x: number, y: number, items: any) { c.font = "11px Inter, sans-serif"; c.textBaseline = "middle"; c.textAlign = "left"; for (const [col, t] of items) { c.fillStyle = col; c.fillRect(x, y - 1, 12, 2.5); c.fillStyle = css("--ink-2"); c.fillText(t, x + 16, y); x += 28 + c.measureText(t).width; } c.textBaseline = "alphabetic"; }
export const clipTo = (c: any, b: any, f: () => void) => { c.save(); c.beginPath(); c.rect(b.x, b.y, b.w, b.h); c.clip(); f(); c.restore(); };
