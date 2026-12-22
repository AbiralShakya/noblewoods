import { useEffect, useLayoutEffect, useState } from "react";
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
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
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
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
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
