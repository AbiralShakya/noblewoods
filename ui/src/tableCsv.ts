/** Files made from what a page shows: its tables as CSV, its drawings as SVG. */
export const csvCell = (v: unknown) => {
  const s = v == null ? "" : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};
export const csvText = (rows: unknown[][]) => rows.map((r) => r.map(csvCell).join(",")).join("\n") + "\n";
export const fileName = (s: string) => s.normalize("NFKD").replace(/[^\w.-]+/g, "_").replace(/_{2,}/g, "_").replace(/^_+|_+$/g, "").slice(0, 80) || "vlsr";

/** The rows of a table on the page, header first, as read. */
export const tableRows = (table: HTMLTableElement): string[][] =>
  [...table.rows].map((r) => [...r.cells].map((c) => c.innerText.replace(/\s+/g, " ").trim()));

/** A drawing as a file of its own: the page's colors are variables, which no other program knows, so each is written out. */
export function svgFile(svg: SVGSVGElement): string {
  const copy = svg.cloneNode(true) as SVGSVGElement, root = getComputedStyle(document.documentElement);
  copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  copy.setAttribute("font-family", "Inter, Helvetica, Arial, sans-serif");
  const box = svg.viewBox.baseVal;
  if (box?.width) copy.insertAdjacentHTML("afterbegin", `<rect x="${box.x}" y="${box.y}" width="${box.width}" height="${box.height}" fill="var(--bg)"/>`);
  let text = new XMLSerializer().serializeToString(copy);
  for (let i = 0; i < 4 && text.includes("var("); i++) text = text.replace(/var\((--[\w-]+)\)/g, (_, name) => root.getPropertyValue(name).trim().replace(/"/g, "'") || "currentColor");
  return text;
}

export interface PageFile { title: string; kind: "CSV" | "SVG"; make: () => string }

/** Every figure and table inside an element, each under its own heading. */
export function filesIn(root: HTMLElement): PageFile[] {
  const seen = new Map<string, number>();
  const titled = (el: Element, kind: PageFile["kind"], make: () => string): PageFile => {
    let at: Element | null = el, title = "";
    while (at && at !== root && !title) { title = at.getAttribute("aria-label") ?? at.querySelector("h3, h4, figcaption")?.textContent?.replace(/\s+/g, " ").trim() ?? ""; at = at.parentElement; }
    const name = (title || "Figure").replace(/^Fig\. \d+\s*/, ""), key = `${kind} ${name}`, n = (seen.get(key) ?? 0) + 1;
    seen.set(key, n);
    return { title: n > 1 ? `${name} (${n})` : name, kind, make };
  };
  return [
    // Swatches and icons are drawings too, but not figures.
    ...[...root.querySelectorAll("svg")].filter((s) => { const b = s.getBoundingClientRect(); return b.width > 120 && b.height > 40; }).map((s) => titled(s, "SVG", () => svgFile(s))),
    ...[...root.querySelectorAll("table")].map((t) => titled(t, "CSV", () => csvText(tableRows(t)))),
  ];
}
