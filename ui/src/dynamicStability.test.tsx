/// <reference types="vite/client" />
// @ts-ignore: the workbench itself never runs on Node, so its types are not installed
import { readFileSync } from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CategorySweep } from "./components/CategorySweep";
import { FrontierView, INITIAL_FRONTIER_VIEW, type CompareLens } from "./components/FrontierView";
import { MetricsStrip } from "./components/Kpis";
import type { SweepPoint } from "./types";
import { fitCanvas, settledPointer } from "./util";

/**
 * What must hold between two screens, where a screenshot of either one shows nothing wrong: no frame that is blank, old
 * or laid out differently.
 */
const sources = import.meta.glob<string>(["./**/*.{ts,tsx}", "!./**/*.test.*"], { query: "?raw", import: "default", eager: true });
// Read from disk: the test runner empties style sheets that are imported.
const css: string = readFileSync(new URL("./styles.css", import.meta.url), "utf8");
const source = (name: string) => Object.entries(sources).find(([path]) => path.endsWith(`/${name}`))![1];
const none = () => undefined;

describe("a canvas", () => {
  /** Counts the writes that would wipe a real one. */
  const canvas = (w: number, h: number) => {
    const c = { w, h, wipes: 0, get width() { return c.w; }, set width(v) { c.w = v; c.wipes++; }, get height() { return c.h; }, set height(v) { c.h = v; c.wipes++; } };
    return c;
  };

  it("is wiped only when its size changes, and says so", () => {
    const c = canvas(800, 600);
    expect([fitCanvas(c, 800, 600), c.wipes]).toEqual([false, 0]);
    expect([fitCanvas(c, 801, 600), c.width, c.wipes > 0]).toEqual([true, 801, true]);
  });

  it("is sized through that rule everywhere", () => {
    for (const [path, text] of Object.entries(sources)) {
      if (path.endsWith("/util.ts")) continue;
      expect(text.match(/canvas\.(width|height)\s*=[^=]/g), path).toBeNull();
    }
  });

  it("is drawn before the paint that first shows it, and in the same task that wiped it", () => {
    const stage = source("HardwareStage3D.tsx");
    // An effect after the paint leaves a new canvas blank for a frame.
    for (const [, body] of stage.matchAll(/\n {2}useEffect\(\(\) => \{([\s\S]*?)\n {2}\}, \[/g)) expect(body).not.toMatch(/getContext|\bcanvas\b/);
    expect(stage).toMatch(/if \(fitCanvas\(canvas, [^;]*\)\) paint\?\.\(\);/);
  });
});

it("draws a resized chart in the frame of the resize", () => {
  // Every size that React draws from goes through this one hook, which does not leave the redraw for the next frame.
  expect(source("util.ts")).toMatch(/new ResizeObserver\(\(\) => \{[^}]*flushSync\(measure\);/);
  for (const [path, text] of Object.entries(sources)) if (!/\/(util\.ts|HardwareStage3D\.tsx)$/.test(path)) expect(text, path).not.toContain("new ResizeObserver");
});

describe("the part under the pointer", () => {
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });
  const start = () => {
    const marked: Array<string | null> = [];
    return { marked, p: settledPointer<string>((v) => marked.push(v), 70) };
  };

  it("is marked at once, and stays marked across a gap or a sliver of another part", () => {
    const { marked, p } = start();
    p.over("mxu");
    expect(marked).toEqual(["mxu"]);
    for (const crossed of [null, "sram", null, "sram"]) { p.over(crossed); vi.advanceTimersByTime(16); p.over("mxu"); vi.advanceTimersByTime(200); }
    expect(marked, "nothing flickered").toEqual(["mxu"]);
  });

  it("changes once the pointer stays on another part, or on none", () => {
    const { marked, p } = start();
    p.over("mxu"); p.over("memory"); vi.advanceTimersByTime(70);
    p.over(null); vi.advanceTimersByTime(70);
    expect(marked).toEqual(["mxu", "memory", null]);
  });

  it("is never left marked: not by leaving in the middle of a change, nor after something else cleared it", () => {
    const { marked, p } = start();
    p.over("mxu"); p.over("sram"); p.leave(); vi.advanceTimersByTime(500);
    expect(marked).toEqual(["mxu", null]);
    p.over("mxu"); p.sync(null); p.over("mxu");
    expect(marked, "pointing at it again marks it again").toEqual(["mxu", null, "mxu", "mxu"]);
  });

  it("still answers to a part whose change was cut short, as by the start of a drag", () => {
    const { marked, p } = start();
    p.over("mxu"); p.over("sram"); p.stop(); vi.advanceTimersByTime(500);
    expect(marked).toEqual(["mxu"]);
    p.over("sram"); vi.advanceTimersByTime(70);
    expect(marked).toEqual(["mxu", "sram"]);
  });

  it("is none on the controls that lie over the drawing", () => {
    expect(source("HardwareStage3D.tsx")).toMatch(/controlsRef\.current\?\.contains\(e\.target as Node\)\) \{ pointer\.leave\(\); return; \}/);
  });
});

describe("the layout around a change", () => {
  it("keeps the readouts of the thermal drawing in place while a part is pointed at", () => {
    // The drawing is fitted under them: removing one moved every part by 15px, out from under the pointer.
    const stage = source("HardwareStage3D.tsx");
    expect(stage).not.toMatch(/!hoverRole &&/);
    expect(stage.match(/hoverRole && "invisible"/g)).toHaveLength(2);
  });

  it("dims the headline numbers during an evaluation, and changes nothing else about them", () => {
    const h = { tokens_per_s: 4000, power_w: 50, system_power_w: 50, energy_mj_per_token: 12 };
    const strip = (evaluating: boolean) => renderToStaticMarkup(
      <MetricsStrip result={{ ok: true, feasible: true, headline: h }} base={{ ...h, tokens_per_s: 2000 }} evaluating={evaluating} onVerify={none} verifying={false} verifyNote={null} />,
    ).replace(/<[^>]*>/g, "|");
    expect(strip(true).replace(/\|+/g, "|")).toBe(strip(false).replace(/\|+/g, "|"));
  });

  it("gives a swept value the lines its answer will have, so rows do not move apart as answers arrive", () => {
    const row = (param: string, pt: SweepPoint) => renderToStaticMarkup(
      <CategorySweep sweep={{ ok: true, param, points: [pt] }} title="" nameOf={String} ranked={false} onCursor={none} />,
    ).match(/<th scope="row"[\s\S]*?<\/th>/)![0].match(/class="mt-0\.5 block/g)?.length ?? 0;
    const done = { feasible: true, tokens_per_s: 10, step_time_ms: 2, binding_label: "SRAM bandwidth" };
    for (const [param, value, lines] of [["workload.model", "a", 1], ["workload.phase", "decode", 2]] as const) {
      expect(row(param, { value, ...done })).toBe(lines);
      expect(row(param, { value, pending: true })).toBe(lines);
    }
  });

  it("never adds a button to the workload strip after a change: one more can wrap it and push the page down", () => {
    const app = source("App.tsx");
    expect(app).not.toMatch(/isEdited\(doc\) && <Button/);
    expect(app).toMatch(/onClick=\{resetDesign\} disabled=\{!isEdited\(doc\)\}/);
    expect(app).toMatch(/\{onOverview \? \(\s*<>\s*<Button[^>]*onClick=\{undoCanvas\} disabled/);
  });

  it("keeps the names and the numbers of Overview where they are when a lens is picked", () => {
    const table = (lens: CompareLens) => {
      const html = renderToStaticMarkup(
        <FrontierView
          data={null} loading={false} stale={false} error={null} onRetry={none} view={INITIAL_FRONTIER_VIEW} onView={none}
          scrollRef={{ current: 0 }} slotsRef={{ current: new Map() }} leadRef={{ current: null }} phase="decode" batch={null} presets={[]}
          activeChips={["a", "b"]} nameOf={String} onAddChip={none} onRemoveChip={none} lens={lens} onChangeLens={none} yMetric="tok_s_per_w"
          onChangeYMetric={none} pinnedMetrics={[]} customMetrics={[]} onPinMetric={none} onUnpinMetric={none} onAddFormula={none} onInspectChip={none}
        />,
      );
      const widths = [...html.match(/<colgroup>.*?<\/colgroup>/)![0].matchAll(/width:([\d.]+)px/g)].map((m) => Number(m[1]));
      const total = Number(html.match(/style="left:(\d+)px"/)![1]) - 1;
      // Without a lens the names take what the numbers leave.
      return lens === "performance" ? [total - widths.reduce((a, b) => a + b, 0), ...widths] : widths;
    };
    const plain = table("performance");
    for (const lens of ["area", "power_thermal", "memory"] as const) {
      expect(table(lens).slice(0, 4), lens).toEqual(plain.slice(0, 4));
      expect(table(lens).reduce((a, b) => a + b, 0), lens).toBe(plain.reduce((a, b) => a + b, 0));
    }
  });

  it("keeps room for a scrollbar where only some tabs need one", () => {
    expect(source("PrimaryStage.tsx")).toMatch(/overflow-auto \[scrollbar-gutter:stable\]/);
  });
});

describe("a change that is over at once", () => {
  it("shows no busy state", () => {
    expect(css).toMatch(/\.vlsr-late \{\s*animation: vlsrLate 120ms ease-out 240ms backwards;/);
    const ui = source("primitives.tsx");
    expect(ui).toContain('active && "vlsr-late');
    expect(ui).toMatch(/className=\{cn\("vlsr-late flex w-\[280px\]/);
  });

  it("switches the theme in one frame, with no color fading behind", () => {
    expect(css).toMatch(/\[data-theme-switching\] \*[^{]*\{\s*transition: none !important;/);
    const app = source("App.tsx");
    expect(app.indexOf("dataset.themeSwitching = ")).toBeLessThan(app.indexOf("dataset.theme = "));
  });
});
