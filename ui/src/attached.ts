/** What a file given to Attach is, where that is plain from the file: a circuit and a model each have a place of their own, and only the rest is read as a datasheet or a kernel. */
export type Attached = "verilog" | "model" | "document";

export function attachedKind(name: string, text: string): Attached {
  if (/\.s?vh?$/i.test(name) || /^\s*(module|package|interface)\s+\w+[\s\S]*^\s*end\1\b/m.test(text)) return "verilog";
  if (text.trimStart().startsWith("{")) {
    try {
      const c = JSON.parse(text) as Record<string, unknown> | null;
      if (c && typeof c === "object" && (typeof c.model_type === "string" || Array.isArray(c.architectures))) return "model";
    } catch { /* not JSON */ }
  }
  return "document";
}
