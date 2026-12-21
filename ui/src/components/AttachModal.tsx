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
      title="Attach specification or kernel"
      description="PDF datasheet, Markdown spec, Triton/CUDA/PyTorch code, or Hugging Face config.json"
    >
      <div className="flex flex-col gap-3.5">
        <div className="inline-flex w-fit gap-0.5 rounded-xl border-[1.5px] border-ink bg-canvas-subtle p-0.5 shadow-[2px_2px_0_#E4DACB]">
          {(["auto", "hardware", "kernel"] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setKind(k)}
              className={cn(
                "h-7 rounded-lg px-3 font-mono text-[10.5px] font-semibold uppercase transition",
                kind === k ? "border border-ink bg-surface text-rust shadow-[1.5px_1.5px_0_#1F1A17]" : "border border-transparent text-ink-muted hover:text-ink",
              )}
            >
              {k === "auto" ? "Auto" : k === "hardware" ? "Chip spec" : "Kernel / Model"}
            </button>
          ))}
        </div>

        <input
          type="file"
          accept=".pdf,.md,.txt,.json,.yaml,.yml,.py,.cu,.cuh"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="block w-full rounded-lg border-[1.5px] border-ink bg-canvas px-3 py-2 font-mono text-xs text-ink-muted file:mr-3 file:rounded-md file:border file:border-ink file:bg-surface file:px-2.5 file:py-1 file:font-mono file:text-[10.5px] file:font-semibold file:uppercase file:text-rust"
        />

        <textarea
          rows={6}
          placeholder="Or paste datasheet excerpts, kernel code, or config JSON…"
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="w-full rounded-lg border-[1.5px] border-ink bg-canvas p-3 font-mono text-xs text-ink placeholder:text-ink-subtle outline-none focus:border-rust focus:bg-surface"
        />

        {error && (
          <div className="rounded-xl border-[1.5px] border-ink bg-bad-soft px-3 py-2 font-mono text-xs text-bad shadow-[2px_2px_0_#E4DACB]" role="alert">
            {error}
          </div>
        )}

        <div className="flex items-center justify-between gap-2 pt-1">
          <Button size="sm" variant="ghost" onClick={() => { setText(SAMPLE_SPEC); setKind("hardware"); }}>Load sample spec</Button>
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
