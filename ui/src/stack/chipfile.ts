import type { Document } from "yaml";

type Spec = Record<string, unknown>;

/** The chip file with `accuracy: corrected` written out, so that a page reads each correction the engine applies. */
export function stated(spec: Spec, corrected: Record<string, Record<string, string>>): Spec {
  const a = spec.accuracy as string | Record<string, unknown> | undefined, all = a === "corrected" || (typeof a === "object" && a?.use === "corrected");
  if (!all) return spec;
  const node = String((spec.process as Spec | undefined)?.node ?? 45).match(/\d+/g)?.pop() ?? "45", { use, ...own } = typeof a === "object" ? a : ({} as Record<string, unknown>);
  return { ...spec, accuracy: Object.fromEntries(Object.entries({ ...(corrected[node] ?? corrected.other), ...own }).filter(([, v]) => v != null)) };          // null takes one out
}

/** Set a dotted path. A change to one correction of `accuracy: corrected` keeps the others. */
export function setPath(d: Document, path: string, value: unknown) {
  const k = path.split(".");
  if (k[0] === "accuracy" && k.length > 1 && d.get("accuracy") === "corrected") d.set("accuracy", d.createNode({ use: "corrected" }, { flow: true }));
  if (value === undefined) d.deleteIn(k); else d.setIn(k, typeof value === "object" ? d.createNode(value, { flow: true }) : value);
}
