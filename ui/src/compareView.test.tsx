import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { baseColumns } from "./compareTable";
import { CompareTable, type CompareRow } from "./components/CompareTable";
import { DesignPane } from "./components/DockWorkspace";
import { PrimaryStage } from "./components/PrimaryStage";
import { effectiveYamlOf, newDesignDoc, originsOf } from "./designDoc";
import { summarizeSeries } from "./frontierSummary";
import { evalCache, putCache } from "./results";
import type { FrontierPoint } from "./types";

const point = (over: Partial<FrontierPoint>): FrontierPoint => ({
  chip_id: "x", chip_name: "x", chip_short: "x", batch: 64, feasible: true, chips: 1, installed_chips: 1, config_yaml: "", ...over,
});
const row = (id: string, name: string, short: string, idx: number, pt: Partial<FrontierPoint> | null): CompareRow =>
  ({ id, name, short, idx, sum: pt && summarizeSeries({ id, name, short, points: [point(pt)] }), removable: true });

const ROWS = [
  row("amd_mi300x", "AMD Instinct MI300X", "MI300X", 0, {
    throughput_tps: 5164.1, interactivity_tps: 80.69, energy_j_per_token: 0.25937, system_power_w: 1339.4, die_area_mm2: 880, memory_bw_gb_s: 5324.8, memory_cap_gb: 206.16,
    installed_chips: 8, binding_label: "HBM3 pin rate",
  }),
  row("chip:nw45_vlsr", "nw45_vlsr (45 nm)", "nw45_vlsr", 1, {
    throughput_tps: 479.6, interactivity_tps: 7.49, energy_j_per_token: 0.13889, system_power_w: 66.6, die_area_mm2: 840, memory_bw_gb_s: 4096, memory_cap_gb: 103.08,
    binding_label: "SRAM bandwidth",
  }),
];
const REFUSED = row("groq_tsp", "Groq TSP", "Groq", 2, {
  feasible: false, refusal_reason: "tensor 'w' (weight, 1.6e+10 B) fits in no memory level", infeasible_category: "memory",
  infeasible_reason: "Out of memory: weights w (16 GB) fits in no memory level; the most room is 230 MB in sram",
});
const ADDED = row("nvidia_b200", "NVIDIA B200", "B200", 3, null);

const none = () => undefined;
const NAMES = { modelId: (m: string) => m, model: (id: string) => id, design: (id: string) => id };
const table = (over: Partial<Parameters<typeof CompareTable>[0]> = {}) => {
  const html = renderToStaticMarkup(
    <CompareTable
      rows={ROWS} columns={baseColumns()} rowHeight={90} nameWidth={300} baselineId={null} hidden={new Set()} hoverId={null} sortKey="throughput" sortAsc={false}
      busy={false} onSort={none} onHover={none} onToggle={none} onBaseline={none} onRemove={none} onInspect={none} onRemoveColumn={none} addColumn={null} {...over}
    />,
  );
  // The header row, then one per design.
  return html.split("<tr").slice(2).map((r) => ({ html: r, text: r.replace(/^[^>]*>/, "").replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim() }));
};

describe("a row of the comparison", () => {
  it("says what the design is, what limits it and the point its numbers are for, each once", () => {
    const [mi300x, vlsr] = table();
    for (const said of ["AMD Instinct MI300X", "HBM3 pin rate", "batch 64", "1 of 8 chips", "5,164", "80.7", "259", "1,339", "880", "5.32", "206"]) {
      expect(mi300x.text.split(said).length - 1, said).toBe(1);
    }
    expect(vlsr.text).toContain("SRAM bandwidth");
    expect(vlsr.text).toContain("1 chip");
  });

  it("stays in the table while hidden from the chart, dimmed and no longer the best at anything", () => {
    const [shown] = table();
    const [mi300x, vlsr] = table({ hidden: new Set(["amd_mi300x"]) });
    expect(shown.html).toContain('aria-pressed="true"');
    expect(mi300x.html).toContain('aria-pressed="false" aria-label="Show MI300X on the chart"');
    expect(mi300x.html).toContain("opacity-45");
    expect(mi300x.text).toContain("5,164");
    expect([shown.html.includes("font-bold"), mi300x.html.includes("font-bold"), vlsr.html.includes("opacity-45")]).toEqual([true, false, false]);
  });

  it("gives every other design its difference from the baseline", () => {
    const [mi300x, vlsr] = table({ baselineId: "chip:nw45_vlsr" });
    expect(mi300x.text).toContain("10.77×");
    expect(mi300x.text).toContain("+86.7%");
    expect(vlsr.text).toContain("baseline");
    expect(vlsr.text).not.toMatch(/[+−-]\d|×/);
    // What cannot run cannot be compared to.
    expect(table({ rows: [...ROWS, REFUSED], baselineId: "groq_tsp" })[0].text).not.toMatch(/×|%/);
  });

  it("says why it has no numbers, and opens once it has been evaluated", () => {
    const [, , refused, added] = table({ rows: [...ROWS, REFUSED, ADDED], busy: true });
    expect(refused.text).toContain("OOM Out of memory: weights w (16 GB) fits in no memory level; the most room is 230 MB in sram");
    expect(refused.html).toContain('title="Out of memory: weights w (16 GB)');
    expect(added.text).toContain("Evaluating…");
    expect(table({ rows: [ADDED] })[0].text).toContain("Not evaluated");
    expect(refused.html).toContain('title="Inspect Groq TSP"');
    expect(added.html).not.toContain("Inspect");
    // Nothing can be compared to a design without numbers.
    expect(refused.html).not.toContain("Compare the others");
  });
});

it("does not call a design infeasible because its datasheet lacks a figure", () => {
  const infeasible_reason = "The hardware does not state how memory level hbm serves random reads (missing random_access_efficiency)";
  const gap: CompareRow = { ...REFUSED, sum: { ...REFUSED.sum!, refused: { ...REFUSED.sum!.refused!, infeasible_reason, infeasible_category: "unavailable" } } };
  const [none, unknown] = table({ rows: [REFUSED, gap] });
  expect(unknown.text).toContain(`Not evaluated ${infeasible_reason}`);
  expect([none, unknown].map((r) => r.html.includes("text-danger"))).toEqual([true, false]);
});

it("cuts a long reason to the lines its row has room for, and keeps all of it in the tooltip", () => {
  const lines = (rowHeight: number) => table({ rows: [REFUSED], rowHeight })[0].html.match(/-webkit-line-clamp:(\d+)/)?.[1];
  expect([90, 56, 10].map(lines), "56 is the lowest a row gets").toEqual(["5", "3", "1"]);
});

it("gives the reason the room of the drawing under a lens, where the numbers may be down to two columns", () => {
  const [drawn, refused] = table({ rows: [ROWS[0], REFUSED], lens: () => <i>drawing</i> });
  expect([drawn.text.includes("drawing"), refused.text.includes("drawing")]).toEqual([true, false]);
  expect(refused.text).toMatch(/OOM Out of memory: weights w \(16 GB\)[^<]*in sram$/);
  expect(refused.text.match(/Out of memory/g)).toHaveLength(1);
  expect(refused.html.split("<td")[1], "the badge stays under the numbers").not.toContain("-webkit-line-clamp");
});

it("says from which batch a design stops, and leaves the chip count to the tooltip where there is one line", () => {
  const at = (batch: number, over: Partial<FrontierPoint>) => point({ batch, chips: 4, installed_chips: 8, throughput_tps: 100 * batch, ...over });
  const refused = { feasible: false, infeasible_category: "memory", infeasible_reason: "Out of memory: the KV cache" };
  const short: CompareRow = { ...ROWS[0], sum: summarizeSeries({ id: "x", name: "x", short: "x", points: [at(1, {}), at(4, {}), at(16, refused), at(64, refused)] }) };
  const [tall, compact] = [90, 44].map((rowHeight) => table({ rows: [short], rowHeight })[0]);
  expect(tall.text).toContain("batch 4 · 4 of 8 chips OOM from batch 16");
  expect(compact.text).toContain("batch 4 · OOM from 16");
  expect(compact.text).not.toContain("of 8 chips");
  expect(compact.html).toContain("4 of its 8 installed chips run the model; power and energy are for those 4. Batch 16: Out of memory: the KV cache");
});

it("says which part of the model a design reads from host memory", () => {
  const note = "n-gram table, 41 GB, in host memory";
  const noted: CompareRow = { ...ROWS[0], sum: summarizeSeries({ id: "x", name: "x", short: "x", points: [point({ memory_note: note })] }) };
  const [tall, compact, without] = [table({ rows: [noted], rowHeight: 90 })[0], table({ rows: [noted], rowHeight: 44 })[0], table({ rows: [ROWS[0]], rowHeight: 90 })[0]];
  expect(tall.text).toContain(note);
  expect(compact.html).toContain(`The model does not fit in the chip&#x27;s memory: ${note}.`);
  expect(without.html).not.toContain("host memory");
});

it("says when a preset's speed is known to be wrong", () => {
  const wrong: CompareRow = { ...ROWS[0], sum: summarizeSeries({ id: "x", name: "x", short: "x", points: [point({ caution: ["known to be far too fast", "Signals cross the wafer in no time"] })] }) };
  for (const rowHeight of [90, 44]) expect(table({ rows: [wrong], rowHeight })[0].html).toContain("known to be far too fast");
});

it("warns when the default sampler sets a GPU's speed", () => {
  const note = "Too slow as shown: 83% of this step is the default token sampler";
  const slow: CompareRow = { ...ROWS[0], sum: summarizeSeries({ id: "x", name: "x", short: "x", points: [point({ sampler_note: note })] }) };
  for (const rowHeight of [90, 44]) expect(table({ rows: [slow], rowHeight })[0].html).toContain("speed set by a slow sampler");
  expect(table({ rows: [ROWS[0]], rowHeight: 90 })[0].html).not.toContain("slow sampler");
});

describe("a docked design that is not in focus", () => {
  const doc = newDesignDoc("hardware:\n  extends: fabric_hbm\nworkload:\n  model: qwen3_8b\n  batch: 1\n", {
    overrides: [{ path: "workload.batch", value: 4, origin: "clicked" }], fieldOrigins: { "hardware.extends": "preset" },
  });
  const pane = () => renderToStaticMarkup(
    <DesignPane doc={doc} data={null} sweeping={false} names={NAMES} baselineYaml={null}>
      {(d, yaml) => <i>{d.result ? "shown" : d.evaluating ? "evaluating" : "nothing"} {yaml.includes("batch: 4") && "edited"}</i>}
    </DesignPane>,
  );

  it("shows its own configuration, and at once where it was evaluated in the other pane", () => {
    expect(pane()).toContain("evaluating edited");
    putCache(evalCache, effectiveYamlOf(doc), { res: { ok: true }, hasSensitivity: false });
    expect(pane()).toContain("shown edited");
  });

  it("labels where its values came from like the focused one", () => {
    expect(originsOf(doc)).toEqual({ "hardware.extends": "preset", "workload.batch": "clicked" });
    expect(originsOf({ fieldOrigins: {}, overrides: [{ path: "a.b", value: 1, origin: "asserted", source: "datasheet" }] })).toEqual({ "asserted.a.b": "asserted", "a.b": "asserted" });
  });
});

it("gives each swept value its reason, unless the banner has said it for all of them", () => {
  const swept = (design: string | null, reasons: string[]) => {
    vi.stubGlobal("window", { innerHeight: 900, matchMedia: () => ({ matches: false }) });
    const html = renderToStaticMarkup(
      <PrimaryStage
        tab="sweep" setTab={none} result={{ ok: true, feasible: design == null, refusal_reason: design }}
        sweep={{ ok: true, param: "workload.batch", points: reasons.map((why, i) => ({ value: 2 ** i, feasible: false, refusal_reason: why })) }}
        sweepLoading={false} sweepError={null} onSweep={none} selectedSegment={null} onSelectSegment={none} effectiveYaml="" onApplyYaml={none}
        yamlDraft={null} onYamlDraft={none} onAssert={none} extraction={null} onAttach={none} onSavePreset={async () => undefined} onTryHardware={none}
        hosted={false} toast={none} onSweepValues={none} onUseValue={none} names={NAMES} models={[]} onImportModel={async () => ""} sweepParam="workload.batch"
      />,
    );
    vi.unstubAllGlobals();
    return { rows: html.split("<tr").length - 2, same: /The same holds at every value: [^<]*/.exec(html)?.[0] };
  };
  expect(swept("No clock", ["No clock", "No clock", "No clock"])).toEqual({ rows: -1, same: "The same holds at every value: 1, 2, 4." });
  expect(swept("No clock", ["No clock", "Too big"])).toEqual({ rows: 2, same: undefined });
  // A design that runs has no banner.
  expect(swept(null, ["No clock", "No clock"])).toEqual({ rows: 2, same: undefined });
});

it("keeps the most recent results", () => {
  const cache = new Map<string, number>();
  for (let i = 0; i < 64; i++) putCache(cache, String(i), i);
  putCache(cache, "0", 0);
  putCache(cache, "new", 1);
  expect([cache.size, cache.has("0"), cache.has("1"), cache.has("new")]).toEqual([64, true, false, true]);
});
