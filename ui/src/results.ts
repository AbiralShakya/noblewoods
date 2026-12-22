import { useEffect, useState } from "react";
import * as api from "./api";
import { originsOf, type DesignDoc, type SweepSpec } from "./designDoc";
import type { EvaluateResponse, SweepResponse } from "./types";

const CACHE_LIMIT = 64;

/** Insert as the newest entry and drop the oldest past the limit. */
export function putCache<T>(cache: Map<string, T>, key: string, value: T) {
  cache.delete(key);
  cache.set(key, value);
  if (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value!);
}

/** Results by configuration, shared by every pane: whichever pane a design is in, it is worked out once. */
export const evalCache = new Map<string, { res: EvaluateResponse; hasSensitivity: boolean }>();
const sweepCache = new Map<string, SweepResponse>();

/** What a pane shows of its design. */
export interface PaneData {
  result: EvaluateResponse | null;
  evaluating: boolean;
  error: string | null;
  sweep: SweepResponse | null;
  sweepParam: string | undefined;
  sweepLoading: boolean;
  sweepError: string | null;
}

/** Evaluate a design that is on screen without being the one in focus. Pass no configuration to do nothing. */
export function useEvaluation(yaml: string | null, doc: DesignDoc): Pick<PaneData, "result" | "evaluating" | "error"> {
  const [failure, setFailure] = useState<{ yaml: string; message: string } | null>(null);
  const [, redraw] = useState(0);
  const result = yaml ? evalCache.get(yaml)?.res ?? null : null;
  const error = yaml && failure?.yaml === yaml ? failure.message : null;

  useEffect(() => {
    if (!yaml || evalCache.has(yaml)) return;
    const ctl = new AbortController();
    setFailure(null);
    api.evaluate(yaml, originsOf(doc), ctl.signal, false)
      .then((res) => {
        if (ctl.signal.aborted) return;
        if (res.ok === false && res.error) { setFailure({ yaml, message: res.error }); return; }
        putCache(evalCache, yaml, { res, hasSensitivity: false });
        redraw((n) => n + 1);
      })
      .catch((e: Error) => { if (!ctl.signal.aborted) setFailure({ yaml, message: e.message }); });
    return () => { ctl.abort(); };
  }, [yaml]);

  return { result, evaluating: Boolean(yaml) && !result && !error, error };
}

/**
 * Sweep one setting of a design. The last points stay up, dimmed, while the same setting is swept again after an edit;
 * `scope` says whose points they are. Pass no configuration to do nothing.
 */
export function useSweep(yaml: string | null, spec: SweepSpec, baseline: string | null, scope: string): Omit<PaneData, "result" | "evaluating" | "error"> {
  const [held, setHeld] = useState<{ scope: string; param: string; res: SweepResponse } | null>(null);
  const [failure, setFailure] = useState<{ key: string; message: string } | null>(null);
  const key = yaml && spec?.values.length ? `${yaml}||${spec.param}||${spec.values.join(",")}||${baseline ?? ""}` : null;
  const answer = key ? sweepCache.get(key) ?? null : null;
  const sweepError = key && failure?.key === key ? failure.message : null;

  useEffect(() => {
    if (!key || !yaml || !spec) return;
    const { param, values } = spec;
    setFailure(null);
    const cached = sweepCache.get(key);
    if (cached) {
      setHeld({ scope, param, res: cached });
      return;
    }
    const ctl = new AbortController();
    const t = window.setTimeout(() => {
      api.sweep(yaml, param, values, baseline, ctl.signal)
        .then((res) => {
          if (ctl.signal.aborted) return;
          if (res.ok === false) { setFailure({ key, message: res.error ?? "Sweep failed" }); return; }
          putCache(sweepCache, key, res);
          setHeld({ scope, param, res });
        })
        .catch((e: Error) => { if (!ctl.signal.aborted) setFailure({ key, message: e.message }); });
    }, 180);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [key, scope]);

  return {
    sweep: answer ?? (key && held?.scope === scope && held.param === spec?.param ? held.res : null),
    sweepParam: spec?.param,
    sweepLoading: Boolean(key) && !answer && !sweepError,
    sweepError,
  };
}
