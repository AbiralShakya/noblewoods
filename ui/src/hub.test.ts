import { renderToStaticMarkup } from "react-dom/server";
import { createElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ImportError, importModel } from "./api";
import { WorkloadStrip } from "./components/TopBar";
import { findHubRef, hubName, importable, modelForRef, shortHubId } from "./hub";
import type { ModelEntry } from "./types";

const SHA = "b968826d9c46dd6066d109eabc6255188de91218";
const MODEL: ModelEntry = { id: "qwen3_8b", name: "Qwen3-8B", kind: "Dense", params_b: 8.19, hf_repo: "Qwen/Qwen3-8B", revision: SHA };

describe("a Hugging Face reference in a prompt", () => {
  it.each([
    ["Qwen/Qwen3-8B on b200", "Qwen/Qwen3-8B"], ["run Qwen/Qwen3-8B@main, batch 4", "Qwen/Qwen3-8B@main"],
    ["https://huggingface.co/Qwen/Qwen3-8B.", "https://huggingface.co/Qwen/Qwen3-8B"], ["(huggingface.co/a/b)", "huggingface.co/a/b"],
    ["compare a100 with deepseek-ai/DeepSeek-R1", "deepseek-ai/DeepSeek-R1"],
  ])("%s", (prompt, ref) => {
    const found = findHubRef(prompt)!;
    expect(found.text).toBe(ref);
    expect(prompt.slice(found.start, found.end)).toBe(ref);
  });

  it.each(["prefill/decode", "A100/H100", "int8/bf16", "tok/s", "throughput / (power * area)", "batch-1/batch-4", "energy/token", "b200/mi300x", "4k/8k", "HBM3/DDR5"])(
    "%s is not one", (prompt) => expect(findHubRef(prompt)).toBeNull());
});

describe("what the model menu offers to import", () => {
  it.each(["Qwen/Qwen3-8B", " org/repo/ ", "org/repo@v1.0", "https://huggingface.co/org/repo/blob/main/config.json", "http://evil.example/x", "/models/x/config.json"])(
    "%s", (q) => expect(importable(q)).toBe(q.trim()));
  it.each(["", "qwen", "MoE", "linear attention + MLA", "a/b c/d"])("%j only filters", (q) => expect(importable(q)).toBeNull());
  it.each([
    ["https://huggingface.co/org/repo", "org/repo"], ["huggingface.co/org/repo/tree/main", "org/repo"], ["https://huggingface.co/org/repo/blob/main/config.json?x=1", "org/repo"],
    ["https://huggingface.co/org/repo/tree/v2", "org/repo/tree/v2"], ["org/repo@v1.0", "org/repo@v1.0"], ["http://evil.example/x", "evil.example/x"],
  ])("%s is called %s", (ref, name) => expect(hubName(ref)).toBe(name));
});

describe("a reference to a model already here", () => {
  it.each(["Qwen/Qwen3-8B", "qwen/qwen3-8b", "https://huggingface.co/Qwen/Qwen3-8B/", "https://huggingface.co/Qwen/Qwen3-8B/tree/main", `Qwen/Qwen3-8B@${SHA}`])(
    "%s", (ref) => expect(modelForRef(ref, [MODEL])).toBe(MODEL));
  it.each(["Qwen/Qwen3-8B@old", "https://huggingface.co/Qwen/Qwen3-8B/tree/v2", "Qwen/Qwen3-8B-Base"])(
    "%s is another model", (ref) => expect(modelForRef(ref, [MODEL])).toBeUndefined());
  it("shows an id without its commit", () => {
    expect(shortHubId(`org/repo@${SHA}`)).toBe("org/repo");
    expect(shortHubId("qwen3_8b")).toBe("qwen3_8b");
  });
});

describe("importModel", () => {
  afterEach(() => vi.unstubAllGlobals());
  const answer = (status: number, body: unknown) =>
    vi.stubGlobal("fetch", vi.fn(async () => new Response(typeof body === "string" ? body : JSON.stringify(body), { status })));

  it("returns the model", async () => {
    answer(200, { ok: true, model: MODEL });
    await expect(importModel("Qwen/Qwen3-8B")).resolves.toEqual(MODEL);
  });

  it.each([
    [403, { error: "org/x is gated", code: "gated", retryable: false }, "org/x is gated", false],
    [503, { error: "Hugging Face took too long to answer; try again", code: "unavailable", retryable: true }, "too long", true],
    [502, "<html>bad gateway</html>", "HTTP 502", true],
    [200, {}, "HTTP 200", false],
  ])("a %i answer becomes one readable error", async (status, body, message, retryable) => {
    answer(status, body);
    const error = await importModel("org/x").catch((e) => e);
    expect(error).toBeInstanceOf(ImportError);
    expect(error.message).toContain(message);
    expect(error.retryable).toBe(retryable);
  });

  it("says so when the server is gone", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    await expect(importModel("org/x")).rejects.toMatchObject({ message: "The VLSR server can't be reached", retryable: true });
  });
});

describe("the model control", () => {
  const none = () => undefined;
  const strip = (model: string) => renderToStaticMarkup(createElement(WorkloadStrip, {
    models: [MODEL], model, onChangeModel: none, onImportModel: async () => "", phase: "decode", onChangePhase: none, context: 4096, onChangeContext: none,
    batch: null, peak: true, onChangeBatch: none, loading: false,
  }));

  it("carries the model's facts, and names a repository it has not listed without its commit", () => {
    expect(strip("qwen3_8b")).toContain('title="Dense · 8.2B"');
    const other = strip(`org/New-7B@${SHA}`);
    expect(other).toContain("org/New-7B");
    expect(other).not.toContain(SHA);
  });
});
