import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { connectUiEvents } from "./uiEvents";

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
