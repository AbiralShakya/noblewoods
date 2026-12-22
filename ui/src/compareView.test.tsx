import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { baseColumns } from "./compareTable";
import { CompareTable, refusalText, type CompareRow } from "./components/CompareTable";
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
const REFUSED = row("groq_tsp", "Groq TSP", "Groq", 2, { feasible: false, refusal_reason: "weights fits in no memory level" });
const ADDED = row("nvidia_b200", "NVIDIA B200", "B200", 3, null);

const none = () => undefined;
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
    expect(refused.text).toContain("Does not fit in its memory");
    expect(added.text).toContain("Evaluating…");
    expect(table({ rows: [ADDED] })[0].text).toContain("Not evaluated");
    expect(refused.html).toContain('title="Inspect Groq TSP"');
    expect(added.html).not.toContain("Inspect");
    // Nothing can be compared to a design without numbers.
    expect(refused.html).not.toContain("Compare the others");
  });
});

it("does not call a design infeasible because its datasheet lacks a figure", () => {
  const why = "gather 'embed' reads 'embed_tokens' from memory level 'hbm' with a 4096-byte row; missing random-read parameters: random_access_efficiency";
  const gap: CompareRow = { ...REFUSED, sum: { ...REFUSED.sum!, refused: { ...REFUSED.sum!.refused!, refusal_reason: why } } };
  const [none, unknown] = table({ rows: [REFUSED, gap] });
  expect(unknown.text).toContain("Not evaluated: no data on random memory reads");
  expect([none, unknown].map((r) => r.html.includes("text-danger"))).toEqual([true, false]);
});

it("shortens a refusal to what fits in a row", () => {
  expect(refusalText(null)).toBe("Exceeds hardware constraints");
  expect(refusalText("weights fits in no memory level").length).toBeLessThan(40);
  expect(refusalText("x ".repeat(200)).length).toBeLessThanOrEqual(90);
});

describe("a docked design that is not in focus", () => {
  const doc = newDesignDoc("hardware:\n  extends: fabric_hbm\nworkload:\n  model: qwen3_8b\n  batch: 1\n", {
    overrides: [{ path: "workload.batch", value: 4, origin: "clicked" }], fieldOrigins: { "hardware.extends": "preset" },
  });
  const pane = () => renderToStaticMarkup(
    <DesignPane doc={doc} data={null} sweeping={false} baselineYaml={null}>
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
        hosted={false} toast={none}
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
