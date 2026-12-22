import { useEffect, useMemo, useRef, useState } from "react";
import * as api from "./api";
import { setPath } from "./config";
import { originsOf, type DesignDoc, type SweepSpec } from "./designDoc";
import { MAX_SWEEP } from "./parameters";
import type { EvaluateResponse, SweepPoint, SweepResponse, SweepValue } from "./types";

const CACHE_LIMIT = 64;

/** Insert as the newest entry and drop the oldest past the limit. */
export function putCache<T>(cache: Map<string, T>, key: string, value: T) {
  cache.delete(key);
  cache.set(key, value);
  if (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value!);
}

/** Results by configuration, shared by every pane: whichever pane a design is in, it is worked out once. */
export const evalCache = new Map<string, { res: EvaluateResponse; hasSensitivity: boolean }>();
/** Swept points by design and setting, then by value. */
const sweepCache = new Map<string, { label?: string; points: Map<string, SweepPoint> }>();

/** What a pane shows of its design. */
export interface PaneData {
  result: EvaluateResponse | null;
  evaluating: boolean;
  error: string | null;
  /** Every value asked for, in that order; one that is still being evaluated is `pending`. */
  sweep: SweepResponse | null;
  sweepParam: string | undefined;
  /** `sweep` is from before the last edit, shown until its own numbers arrive. */
  sweepStale: boolean;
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
 * What a sweep holds fixed: the configuration without the swept setting. No point depends on the value the design has
 * for it now, so choosing another one, or one value more, only asks for what is new.
 */
export function sweepKey(yaml: string, param: string): string {
  // Another preset brings other defaults for what a configuration leaves out.
  return `${param}\n${param === "hardware.extends" ? yaml : setPath(yaml, param, undefined)}`;
}

/** The known points of one design along one setting, while the missing ones are asked for. */
function usePoints(yaml: string | null, key: string | null, spec: SweepSpec) {
  const [failure, setFailure] = useState<{ ask: string; message: string } | null>(null);
  const [, redraw] = useState(0);
  const known = key ? sweepCache.get(key) : undefined;
  const missing = key && spec ? spec.values.filter((v) => !known?.points.has(String(v))) : [];
  const ask = missing.length ? `${key}\n${missing.join("\n")}` : null;

  useEffect(() => {
    if (!ask || !key || !yaml || !spec) return;
    const ctl = new AbortController();
    setFailure(null);
    const t = window.setTimeout(() => {
      const requests: SweepValue[][] = [];
      for (let i = 0; i < missing.length; i += MAX_SWEEP) requests.push(missing.slice(i, i + MAX_SWEEP));
      Promise.all(requests.map((values) => api.sweep(yaml, spec.param, values, ctl.signal)))
        .then((answers) => {
          if (ctl.signal.aborted) return;
          const failed = answers.find((r) => r.ok === false);
          if (failed) { setFailure({ ask, message: failed.error ?? "Sweep failed" }); return; }
          const points = new Map(sweepCache.get(key)?.points);
          for (const pt of answers.flatMap((r) => r.points)) points.set(String(pt.value), pt);
          putCache(sweepCache, key, { label: answers[0].param_label, points });
          redraw((n) => n + 1);
        })
        .catch((e: Error) => { if (!ctl.signal.aborted) setFailure({ ask, message: e.message }); });
    }, 180);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [ask]);

  return { known, loading: ask !== null && failure?.ask !== ask, error: ask !== null && failure?.ask === ask ? failure.message : null };
}

/**
 * Sweep one setting of a design, and of the baseline beside it. After an edit the last points stay up, marked stale,
 * until their own numbers arrive; `scope` says whose points they are. Pass no configuration to do nothing.
 */
export function useSweep(yaml: string | null, spec: SweepSpec, baseline: string | null, scope: string): Omit<PaneData, "result" | "evaluating" | "error"> {
  const held = useRef<{ scope: string; sweep: SweepResponse } | null>(null);
  const param = spec?.param;
  const key = useMemo(() => (yaml && param ? sweepKey(yaml, param) : null), [yaml, param]);
  const baseKey = useMemo(() => (key && baseline && param ? sweepKey(baseline, param) : null), [key, baseline, param]);
  // A baseline that differs only in the swept setting is one of these points already.
  const against = baseKey !== key ? baseKey : null;
  const own = usePoints(yaml, key, spec);
  const base = usePoints(baseline, against, spec);
  if (!key || !spec) return { sweep: null, sweepParam: param, sweepStale: false, sweepLoading: false, sweepError: null };

  /** A value's point. Until there is one, it is on its way; a request that failed says so on the values it was for. */
  const pointOf = (from: typeof own) => (value: SweepValue): SweepPoint =>
    from.known?.points.get(String(value)) ?? (from.error ? { value, feasible: false, error: from.error, infeasible_category: "unavailable" } : { value, pending: true });
  const answered = spec.values.some((v) => own.known?.points.has(String(v)));
  if (answered) {
    held.current = {
      scope,
      sweep: {
        ok: true, param: spec.param, param_label: own.known?.label,
        points: spec.values.map(pointOf(own)),
        compare_points: against ? spec.values.map(pointOf(base)) : null,
      },
    };
  }
  const stale = !answered && !own.error && held.current?.scope === scope && held.current.sweep.param === spec.param;
  return {
    sweep: answered || stale ? held.current!.sweep : own.error ? null : { ok: true, param: spec.param, points: spec.values.map((value) => ({ value, pending: true })) },
    sweepParam: spec.param,
    sweepStale: stale,
    sweepLoading: own.loading,
    sweepError: answered ? null : own.error,
  };
}
