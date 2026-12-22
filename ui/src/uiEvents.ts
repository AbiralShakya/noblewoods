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

type Channel = Pick<BroadcastChannel, "postMessage" | "close"> & { onmessage: ((ev: MessageEvent) => unknown) | null };

interface SharedOptions extends Options {
  locks?: Pick<LockManager, "request">;
  channel?: () => Channel;
}

const SHARED = "vlsr.ui-events";

/**
 * One live stream for every tab of the workbench. A browser opens at most six connections to a server, so a stream per
 * tab made the sixth tab wait forever. The tab holding the lock keeps the stream and relays commands to the others; when
 * it closes, the browser hands the lock to the next. Without locks (plain http on another host) each tab keeps its own.
 */
export function connectSharedUiEvents(onCommand: (cmd: UiCommand) => void, opts: SharedOptions = {}): () => void {
  const locks = opts.locks ?? (typeof navigator === "undefined" ? undefined : navigator.locks);
  const open = opts.channel ?? (typeof BroadcastChannel === "undefined" ? undefined : () => new BroadcastChannel(SHARED));
  if (!locks || !open) return connectUiEvents(onCommand, opts);

  const channel = open();
  channel.onmessage = (ev) => onCommand(ev.data as UiCommand);
  const waiting = new AbortController();
  let stopped = false;
  let release: (() => void) | undefined;
  let disconnect: (() => void) | undefined;
  locks.request(SHARED, { signal: waiting.signal }, () => {
    if (stopped) return;
    disconnect = connectUiEvents((cmd) => { channel.postMessage(cmd); onCommand(cmd); }, opts);
    return new Promise<void>((resolve) => { release = resolve; });
  }).catch(() => {
    // Refused locks (a sandboxed frame) must not cost this tab its commands.
    if (!stopped && !disconnect) disconnect = connectUiEvents(onCommand, opts);
  });
  return () => {
    stopped = true;
    waiting.abort();
    disconnect?.();
    release?.();
    channel.close();
  };
}

interface HostedOptions<H> {
  loadHealth: () => Promise<H>;
  onHealth?: (health: H) => void;
  connect: () => () => void;
  minDelayMs?: number;
  maxDelayMs?: number;
}

/**
 * Open the live stream only on a server that has one. The hosted workbench answers it with 403, so nothing is opened
 * until health says which server this is; an unanswered health check is asked again, with backoff.
 */
export function connectUnlessHosted<H extends { hosted?: boolean }>(opts: HostedOptions<H>): () => void {
  const maxDelay = opts.maxDelayMs ?? 30_000;
  let delay = opts.minDelayMs ?? 1000;
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let disconnect: (() => void) | undefined;
  const ask = () => {
    opts.loadHealth().then((health) => {
      if (stopped) return;
      opts.onHealth?.(health);
      if (!health.hosted) disconnect = opts.connect();
    }, () => {
      if (stopped) return;
      timer = setTimeout(ask, delay);
      delay = Math.min(maxDelay, delay * 2);
    });
  };
  ask();
  return () => {
    stopped = true;
    clearTimeout(timer);
    disconnect?.();
  };
}
