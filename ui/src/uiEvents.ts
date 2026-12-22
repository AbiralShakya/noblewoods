export type UiCommand = Record<string, unknown>;

type EventSourceLike = Pick<EventSource, "addEventListener" | "close" | "readyState"> & {
  onopen: ((ev: Event) => unknown) | null;
  onerror: ((ev: Event) => unknown) | null;
};

interface Options {
  create?: (url: string) => EventSourceLike;
  minDelayMs?: number;
  maxDelayMs?: number;
}

const CLOSED = 2;

/**
 * The live command stream (`/api/ui/events`). A browser retries a dropped EventSource by itself but gives up for good on
 * any non-200 answer, such as a proxy's 502 during a restart, so a closed stream is reopened here with backoff.
 */
export function connectUiEvents(onCommand: (cmd: UiCommand) => void, opts: Options = {}): () => void {
  const create = opts.create ?? ((url: string) => new EventSource(url));
  const minDelay = opts.minDelayMs ?? 1000;
  const maxDelay = opts.maxDelayMs ?? 30_000;
  let delay = minDelay;
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let source: EventSourceLike | null = null;

  const open = () => {
    const es = create("/api/ui/events");
    source = es;
    es.onopen = () => { delay = minDelay; };
    es.onerror = () => {
      if (stopped || es !== source || es.readyState !== CLOSED) return;
      es.close();
      source = null;
      timer = setTimeout(open, delay);
      delay = Math.min(maxDelay, delay * 2);
    };
    es.addEventListener("ui_command", (e) => {
      let cmd: unknown;
      try { cmd = JSON.parse((e as MessageEvent<string>).data); } catch { return; }
      if (cmd && typeof cmd === "object") onCommand(cmd as UiCommand);
    });
  };

  open();
  return () => {
    stopped = true;
    clearTimeout(timer);
    source?.close();
  };
}
