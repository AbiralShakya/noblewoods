import { useState } from "react";
import { Button, UiDialog, cn } from "./ui/primitives";

const SAMPLE_SPEC = `# Horizon-1 AI Accelerator
- Dense BF16 Matrix Compute: 750 TFLOP/s (375 TMAC/s)
- Vector Unit: 32 TFLOP/s FP32
- On-Die SRAM: 128 MiB at 32 TB/s
- Package Memory: 144 GB HBM3e at 4.8 TB/s
- TDP: 450 W`;

interface Props {
  onClose: () => void;
  onSubmit: (args: { file: File | null; text: string; kind: string }) => void | Promise<void>;
  busy: boolean;
  error: string | null;
}

export function AttachModal({ onClose, onSubmit, busy, error }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [kind, setKind] = useState<"auto" | "hardware" | "kernel">("auto");

  return (
    <UiDialog
      open
      onOpenChange={(open) => !open && onClose()}
      title="Import Specification or Kernel"
      description="PDF datasheet, Markdown spec, Triton/CUDA/PyTorch code, or Hugging Face config.json"
    >
      <div className="flex flex-col gap-3">
        <div className="inline-flex w-fit rounded-[3px] border border-border-strong bg-canvas-subtle p-0.5">
          {(["auto", "hardware", "kernel"] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setKind(k)}
              className={cn(
                "h-6 rounded-[2px] px-2.5 text-[11px] font-medium transition-colors",
                kind === k ? "bg-surface text-rust font-semibold shadow-2xs" : "text-ink-muted hover:text-ink",
              )}
            >
              {k === "auto" ? "Auto" : k === "hardware" ? "Chip Spec" : "Kernel / Model"}
            </button>
          ))}
        </div>

        <input
          type="file"
          accept=".pdf,.md,.txt,.json,.yaml,.yml,.py,.cu,.cuh"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="block w-full rounded-[3px] border border-border-strong bg-surface-soft px-2.5 py-1.5 text-xs text-ink-muted file:mr-3 file:rounded-[2px] file:border file:border-border-strong file:bg-surface file:px-2 file:py-0.5 file:text-[11px] file:font-medium file:text-ink"
        />

        <textarea
          rows={6}
          placeholder="Or paste datasheet excerpts, kernel code, or config JSON…"
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="w-full rounded-[3px] border border-border-strong bg-surface-soft p-2.5 font-mono text-xs text-ink placeholder:text-ink-subtle outline-none focus:border-rust focus:bg-surface"
        />

        {error && (
          <div className="rounded-[3px] border border-bad/40 bg-bad-soft px-3 py-2 text-xs text-bad" role="alert">
            {error}
          </div>
        )}

        <div className="flex items-center justify-between gap-2 pt-1">
          <Button size="sm" variant="ghost" onClick={() => { setText(SAMPLE_SPEC); setKind("hardware"); }}>Load Sample Spec</Button>
          <div className="flex gap-2">
            <Button variant="ghost" onClick={onClose}>Cancel</Button>
            <Button
              variant="primary"
              disabled={busy || (!file && !text.trim())}
              onClick={() => onSubmit({ file, text, kind })}
            >
              {busy ? "Extracting…" : "Extract"}
            </Button>
          </div>
        </div>
      </div>
    </UiDialog>
  );
}
