import { useState, type RefObject } from "react";
import { fileName, filesIn, type PageFile } from "../tableCsv";
import { downloadText } from "../util";
import { MenuSelect, type MenuGroup } from "./ui/primitives";

/**
 * Every drawing and table on screen as a file, and the numbers behind them. Tables come as they read, SVG drawings as
 * drawn; `data` is for unrounded numbers. The list is read from the page when the menu opens.
 */
export function Downloads({ page, name, data }: {
  page: RefObject<HTMLElement>;
  /** What the files are named after. */
  name: () => string;
  data?: { label: string; sub: string; save: () => void } | null;
}) {
  const [list, setList] = useState<PageFile[]>([]);
  const read = () => setList(page.current ? filesIn(page.current) : []);
  const save = (key: string) => {
    if (key === "data") { data?.save(); return; }
    const f = list[Number(key)];
    if (f) downloadText(`${fileName(`${name()}_${f.title}`)}.${f.kind.toLowerCase()}`, f.make(), f.kind === "CSV" ? "text/csv" : "image/svg+xml");
  };
  const groups: MenuGroup[] = [
    ...(data ? [{ label: "Numbers", options: [{ value: "data", label: data.label, sub: data.sub }] }] : []),
    { label: "On this page", options: list.map((f, i) => ({ value: String(i), label: f.title, sub: f.kind === "CSV" ? "Table, CSV" : "Drawing, SVG" })) },
  ];
  return (
    <span onPointerDownCapture={read} onKeyDownCapture={read}>
      <MenuSelect ariaLabel="Download from this page" value="" onChange={save} align="end" className="h-7 border-transparent bg-transparent text-[12px] hover:border-transparent hover:bg-hover" triggerLabel="Download" groups={groups} />
    </span>
  );
}
