import { useEffect, useLayoutEffect, useState } from "react";
import { flushSync } from "react-dom";
import type { Category } from "./types";

export const CATEGORY_COLOR: Record<string, string> = {
  compute: "#C2532A",      // rust orange
  memory: "#D97736",       // burnt amber
  interconnect: "#8C5A3C", // warm bronze
  dispatch: "#B5835A",     // clay ochre
  thermal: "#9E3B24",      // deep terracotta
  other: "#C6BCB0",        // warm stone
};

export function catColor(cat?: Category): string {
  return CATEGORY_COLOR[(cat ?? "other").toLowerCase()] ?? CATEGORY_COLOR.other;
}

export interface Size { width: number; height: number }

/** Content size of the element the returned ref is on, measured before paint and kept current as it is resized. */
export function useElementSize<T extends HTMLElement>(initial: Size) {
  const [el, setEl] = useState<T | null>(null);
  const [size, setSize] = useState(initial);
  useLayoutEffect(() => {
    if (!el) return;
    // A hidden element measures 0; the last real size is the better guess for when it is shown again.
    const measure = () => {
      const s = getComputedStyle(el);
      const width = Math.round(el.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight));
      const height = Math.round(el.clientHeight - parseFloat(s.paddingTop) - parseFloat(s.paddingBottom));
      if (width > 0) setSize((cur) => (cur.width === width && cur.height === height ? cur : { width, height }));
    };
    measure();
    // Drawn again before this frame is painted. A plain update would land a frame late, with the drawing at its old size.
    let again = 0;
    const ro = new ResizeObserver(() => {
      const height = el.offsetHeight;
      flushSync(measure);
      // Where the element is as tall as what is in it, drawing that again resized it. The next frame looks at it anew;
      // within this one the browser would report an endless loop.
      if (el.offsetHeight !== height) {
        ro.unobserve(el);
        again = requestAnimationFrame(() => ro.observe(el));
      }
    });
    ro.observe(el);
    return () => { cancelAnimationFrame(again); ro.disconnect(); };
  }, [el]);
  return [setEl, size] as const;
}

export function useElementWidth<T extends HTMLElement>() {
  const [ref, size] = useElementSize<T>({ width: 640, height: 0 });
  return [ref, size.width] as const;
}

export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const m = window.matchMedia(query);
    const update = () => setMatches(m.matches);
    update();
    m.addEventListener("change", update);
    return () => m.removeEventListener("change", update);
  }, [query]);
  return matches;
}

export function sanitizeSvg(raw: string): string {
  if (!raw) return "";
  return raw
    .replace(/<script[\s\S]*?<\/script>/gi, "")
    .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, "")
    .replace(/javascript:/gi, "");
}

export function pctDelta(cur?: number | null, base?: number | null): { text: string; dir: "up" | "down" | "flat" } | null {
  if (cur == null || base == null || !Number.isFinite(cur) || !Number.isFinite(base) || base === 0) return null;
  const r = cur / base;
  if (Math.abs(r - 1) < 0.005) return { text: "0%", dir: "flat" };
  if (r >= 2 || r <= 0.5) return { text: `${r.toFixed(2)}×`, dir: r > 1 ? "up" : "down" };
  const p = (r - 1) * 100;
  return { text: `${p > 0 ? "+" : ""}${p.toFixed(1)}%`, dir: p > 0 ? "up" : "down" };
}

export function copyText(text: string): Promise<boolean> {
  if (navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(text).then(() => true, () => fallbackCopy(text));
  }
  return Promise.resolve(fallbackCopy(text));
}

function fallbackCopy(text: string): boolean {
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

export function downloadText(name: string, text: string, type = "text/plain") {
  downloadBlob(name, new Blob([text], { type }));
}

export function downloadBlob(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Size a canvas in device pixels, touching it only when the size changes: assigning width or height, even to the value it
 * has, wipes the canvas (to black where it is opaque). True means it was wiped and has to be drawn again before the paint.
 */
export function fitCanvas(canvas: { width: number; height: number }, width: number, height: number): boolean {
  if (canvas.width === width && canvas.height === height) return false;
  canvas.width = width;
  canvas.height = height;
  return true;
}

/**
 * What the pointer is on, once it has stayed there. A pointer on its way across a drawing passes over gaps and slivers of
 * other parts; answering each one for a frame makes the whole drawing flicker. The first part answers at once.
 */
export function settledPointer<T>(commit: (v: T | null) => void, ms = 70) {
  let shown: T | null = null;
  let wanted: T | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  /** Forget a change that has not been made yet, so that the pointer can still ask for it. */
  const stop = () => { clearTimeout(timer); timer = undefined; wanted = shown; };
  const show = (v: T | null) => {
    const changed = v !== shown;
    shown = v;
    stop();
    if (changed) commit(v);
  };
  return {
    over(v: T | null) {
      if (v === wanted) return;
      if (shown === null || v === shown) { show(v); return; }
      stop();
      wanted = v;
      timer = setTimeout(() => show(v), ms);
    },
    /** The pointer is gone: nothing stays marked. */
    leave: () => show(null),
    /** What is marked now, when something else changed it. */
    sync(v: T | null) { if (v !== shown) { shown = v; stop(); } },
    stop,
  };
}

export function debounce<T extends unknown[]>(fn: (...a: T) => void, ms: number) {
  let id: number | undefined;
  return (...a: T) => {
    window.clearTimeout(id);
    id = window.setTimeout(() => fn(...a), ms);
  };
}

export function useLocalStorage<T>(key: string, initial: T): [T, (v: T | ((cur: T) => T)) => void] {
  const [val, setVal] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return initial;
      const stored = JSON.parse(raw) as T;
      if (typeof stored !== typeof initial || stored === null) return initial;
      return typeof initial === "object" ? { ...initial, ...stored } : stored;
    } catch {
      return initial;
    }
  });
  const set = (next: T | ((cur: T) => T)) => {
    setVal((cur) => {
      const resolved = typeof next === "function" ? (next as (c: T) => T)(cur) : next;
      try { localStorage.setItem(key, JSON.stringify(resolved)); } catch {}
      return resolved;
    });
  };
  return [val, set];
}
