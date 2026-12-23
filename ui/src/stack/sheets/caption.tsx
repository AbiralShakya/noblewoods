import type { ReactNode } from "react";

/** What is to scale, what is assumed and where a drawing's data comes from. Folded: the drawing carries the numbers. */
export const Caption = ({ children }: { children: ReactNode }) => <details className="mt-1.5 text-[11px] leading-[1.45] text-ink-3"><summary className="cursor-pointer">Scale, assumptions and sources</summary><figcaption className="mt-1">{children}</figcaption></details>;
