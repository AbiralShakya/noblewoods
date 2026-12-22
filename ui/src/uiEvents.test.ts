import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { connectSharedUiEvents, connectUiEvents, connectUnlessHosted } from "./uiEvents";

class FakeSource {
  readyState = 0;
  onopen: ((ev: Event) => unknown) | null = null;
  onerror: ((ev: Event) => unknown) | null = null;
  listener: ((e: MessageEvent<string>) => void) | null = null;
  addEventListener(_type: string, fn: unknown) { this.listener = fn as (e: MessageEvent<string>) => void; }
  close() { this.readyState = 2; }
  fail(readyState: number) { this.readyState = readyState; this.onerror?.({} as Event); }
  succeed() { this.readyState = 1; this.onopen?.({} as Event); }
}

describe("connectUiEvents", () => {
  let made: FakeSource[];
  const create = () => { const s = new FakeSource(); made.push(s); return s as never; };
  beforeEach(() => { made = []; vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });

  it("reopens after a 502 with growing delays, and resets them once connected", () => {
    connectUiEvents(() => undefined, { create, minDelayMs: 1000, maxDelayMs: 3000 });
    made[0].fail(2);
    vi.advanceTimersByTime(999);
    expect(made).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(made).toHaveLength(2);
    made[1].fail(2);
    vi.advanceTimersByTime(1999);
    expect(made).toHaveLength(2);
    vi.advanceTimersByTime(1);
    made[2].succeed();
    made[2].fail(2);
    vi.advanceTimersByTime(1000);
    expect(made).toHaveLength(4);
  });

  it("leaves a dropped connection to the browser's own retry", () => {
    connectUiEvents(() => undefined, { create });
    made[0].succeed();
    made[0].fail(0);
    vi.advanceTimersByTime(60_000);
    expect(made).toHaveLength(1);
  });

  it("delivers commands, ignores malformed ones, and stops when disposed", () => {
    const got: unknown[] = [];
    const stop = connectUiEvents((c) => got.push(c), { create });
    made[0].listener!({ data: "{nope" } as MessageEvent<string>);
    made[0].listener!({ data: '{"action":"inspect"}' } as MessageEvent<string>);
    expect(got).toEqual([{ action: "inspect" }]);
    made[0].fail(2);
    stop();
    vi.advanceTimersByTime(60_000);
    expect(made).toHaveLength(1);
  });
});

describe("connectSharedUiEvents", () => {
  const settle = () => new Promise((r) => setTimeout(r, 0));

  /** Tabs of one browser: a lock queue and a channel that reaches every tab but the sender. */
  function browser() {
    const made: FakeSource[] = [];
    let held: Promise<unknown> = Promise.resolve();
    const channels: Array<{ onmessage: ((e: MessageEvent) => unknown) | null }> = [];
    const locks = {
      request: (_n: string, o: { signal: AbortSignal }, hold: () => unknown) => {
        const mine = held.then(() => (o.signal.aborted ? undefined : hold()));
        held = mine;
        return mine;
      },
    };
    const channel = () => {
      const c = {
        onmessage: null as ((e: MessageEvent) => unknown) | null,
        postMessage: (data: unknown) => channels.filter((x) => x !== c).forEach((x) => x.onmessage?.({ data } as MessageEvent)),
        close: () => { channels.splice(channels.indexOf(c), 1); },
      };
      channels.push(c);
      return c;
    };
    const create = () => { const s = new FakeSource(); made.push(s); return s as never; };
    return { made, tab: (got: unknown[]) => connectSharedUiEvents((c) => got.push(c), { create, locks: locks as never, channel }) };
  }

  it("opens one stream for all tabs, relays commands, and hands over when that tab closes", async () => {
    const { made, tab } = browser();
    const got: unknown[][] = [[], [], []];
    const close = got.map((g) => tab(g));
    await settle();
    expect(made).toHaveLength(1);
    made[0].listener!({ data: '{"action":"compare"}' } as MessageEvent<string>);
    expect(got).toEqual([[{ action: "compare" }], [{ action: "compare" }], [{ action: "compare" }]]);
    close[0]();
    await settle();
    expect(made).toHaveLength(2);
    made[1].listener!({ data: '{"action":"inspect"}' } as MessageEvent<string>);
    expect(got.map((g) => g.length)).toEqual([1, 2, 2]);
  });
});

describe("connectUnlessHosted", () => {
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });

  it("never opens the stream on the hosted workbench", async () => {
    const connect = vi.fn(() => () => undefined);
    const loadHealth = vi.fn(async () => ({ hosted: true }));
    const onHealth = vi.fn();
    connectUnlessHosted({ loadHealth, onHealth, connect });
    await vi.advanceTimersByTimeAsync(300_000);
    expect(onHealth).toHaveBeenCalledOnce();
    expect(loadHealth).toHaveBeenCalledOnce();
    expect(connect).not.toHaveBeenCalled();
  });

  it("waits for a server that is still starting, then opens one stream and closes it", async () => {
    const disconnect = vi.fn();
    const connect = vi.fn(() => disconnect);
    const loadHealth = vi.fn(async () => ({ hosted: false })).mockRejectedValueOnce(new Error("502"));
    const stop = connectUnlessHosted({ loadHealth, connect, minDelayMs: 1000 });
    await vi.advanceTimersByTimeAsync(999);
    expect(connect).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(connect).toHaveBeenCalledOnce();
    stop();
    expect(disconnect).toHaveBeenCalledOnce();
  });

  it("opens nothing when disposed before health arrives", async () => {
    const connect = vi.fn(() => () => undefined);
    connectUnlessHosted({ loadHealth: async () => ({ hosted: false }), connect })();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(connect).not.toHaveBeenCalled();
  });
});
