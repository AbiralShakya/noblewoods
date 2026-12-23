import { createElement } from "react";
import type { Control, Ctx, StackView } from "../types";
import { HierarchySheet, path } from "../sheets/hierarchy";
import { chipControls } from "./package";

const over = (ctx: Ctx) => ctx.get<Record<string, unknown>>("overrides", {});
const mib = (v: unknown, otherwise: number) => { const m = /^\s*([\d.]+)\s*MiB\s*$/.exec(String(v)); return m ? Number(m[1]) : otherwise; };
const pick = (label: string, options: Array<[string | number, string]>, value: string | number, set: (v: string) => void): Control => ({ type: "select", label, options, value, set });
const resize = (ctx: Ctx, key: string, v: string, base: number) => { const next = { ...over(ctx) }; if (Number(v) === base) delete next[key]; else next[key] = `${v}MiB`; ctx.edit([["overrides", Object.keys(next).length ? next : undefined]]); };
const list = (base: number[], v: number): Array<[number, string]> => [...new Set([...base, v])].sort((a, b) => a - b).map((n) => [n, `${n} MiB`]);

export const view: StackView = {
  id: "hierarchy", order: 40, title: "Memory hierarchy", about: "Every place data waits between HBM and the array cells, with this run's bandwidths and bytes.", chip: true,
  options: {},
  sheet: (ctx, o) => createElement(HierarchySheet, { ctx, o }),
  controls: (ctx) => {
    const local = mib(over(ctx)["hardware.tiers.local.size"], 2), shared = mib(over(ctx)["hardware.tiers.sram.size"], 16), rules = ctx.get<Array<{ class: string; level: string }>>("memory.placement", []), acts = rules.find((r) => r.class === "activation")?.level ?? "auto";
    return [pick("Local SRAM", list([1, 2, 4], local), local, (v) => resize(ctx, "hardware.tiers.local.size", v, 2)), pick("Shared SRAM", list([4, 8, 16], shared), shared, (v) => resize(ctx, "hardware.tiers.sram.size", v, 16)), ...chipControls(ctx).filter((c) => c.label === "HBM stacks"),
      pick("Activations live in", [["auto", "SRAM when they fit"], ["hbm", "HBM"]], acts, (v) => { const rest = rules.filter((r) => r.class !== "activation"), next = v === "auto" ? rest : [...rest, { class: "activation", level: v }]; ctx.edit([["memory.placement", next.length ? next : undefined]]); })];
  },
  facts: (ctx) => {
    const v = path(ctx), d = ctx.data, pub = (k: string) => d.published.filter((p: any) => p.level === k);
    return {
      rows: [...(v ?? []).map((l) => [l.name, `${(l.bw / 1e12).toFixed(2)} TB/s`] as [string, string]), ...["local", "sram", "stacked", "hbm"].flatMap((k) => pub(k).map((p: any) => [`${p.maker} ${p.part}, ${p.year}`, `${(p.bytes / 2 ** 20).toLocaleString("en-US", { maximumFractionDigits: 0 })} MiB${p.bandwidth ? `, ${(p.bandwidth / 1e12).toFixed(2)} TB/s` : ""}`] as [string, string]))],
      notes: ["The SRAM is a scratchpad: the compiler places every tensor and knows each transfer's time before the step runs. A GPU's L1 and L2 are caches with tags.", "Cell bandwidth is arithmetic: one weight byte and one activation byte for each multiply-add at the arrays' peak rate."],
      sources: ["Capacities, bandwidths, bytes, energies and busy times: this run", d.cacti.source, ...new Set<string>(d.published.map((p: any) => `${p.source}. ${p.where}`)), "Google Cloud documentation, TPU7x performance: 4,614 TFLOPS FP8 a chip, docs.cloud.google.com/tpu/docs/ironwood-performance", "NVIDIA H100 data sheet, 2023: 1,979 TOPS INT8, 3.35 TB/s", "NVIDIA A100 80 GB data sheet, 2021: 624 TOPS INT8, 2,039 GB/s"],
    };
  },
};
