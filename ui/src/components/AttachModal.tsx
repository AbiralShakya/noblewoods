import { useState } from "react";
import { FileUp } from "lucide-react";
import { Button, Segmented, UiDialog } from "./ui/primitives";

const SAMPLE_SPEC = `# Horizon-1 AI Accelerator
- Dense BF16 Matrix Compute: 750 TFLOP/s (375 TMAC/s)
- Vector Unit: 32 TFLOP/s FP32
- On-Die SRAM: 128 MiB at 32 TB/s
- Package Memory: 144 GB HBM3e at 4.8 TB/s
- TDP: 450 W`;

interface Props {
  onClose: () => void;
  /** Where a circuit goes. */
  onCircuits: () => void;
  onSubmit: (args: { file: File | null; text: string; kind: string }) => void | Promise<void>;
  busy: boolean;
  error: string | null;
  /** The server can read PDFs. */
  pdf: boolean;
}

type Kind = "auto" | "hardware" | "kernel";

/** Attach a datasheet, kernel source, or model config for extraction. */
export function AttachModal({ onClose, onCircuits, onSubmit, busy, error, pdf }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [kind, setKind] = useState<Kind>("auto");

  return (
    <UiDialog
      open
      onOpenChange={(open) => !open && onClose()}
      title="Attach source"
      description={`A hardware datasheet (${pdf ? "PDF or Markdown" : "Markdown or text"}), kernel source (CUDA/Triton/PyTorch), or a model's config.json, which becomes the model on every page.`}
    >
      <div className="flex flex-col gap-4 text-[12px]">
        <div className="flex items-center justify-between gap-3">
          <span className="text-ink-2">Source type</span>
          <Segmented<Kind>
            ariaLabel="Source type"
            value={kind}
            onChange={setKind}
            options={[
              { value: "auto", label: "Auto-detect" },
              { value: "hardware", label: "Hardware" },
              { value: "kernel", label: "Kernel / model" },
            ]}
          />
        </div>

        <label className="flex cursor-pointer items-center gap-3 rounded-md border border-dashed border-rule-strong px-3 py-3 hover:bg-hover">
          <FileUp className="h-4 w-4 shrink-0 text-ink-3" />
          <span className="min-w-0 flex-1 truncate text-ink-2">
            {file ? <span className="text-ink">{file.name}</span> : "Choose a file…"}
          </span>
          <span className="text-[11px] text-ink-3">{pdf && ".pdf "}.md .txt .json .yaml .py .cu .v</span>
          <input
            type="file"
            accept={`${pdf ? ".pdf," : ""}.md,.txt,.json,.yaml,.yml,.py,.cu,.cuh,.v,.sv,.vh,.svh`}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="sr-only"
          />
        </label>

        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="text-ink-2">Or paste text</span>
            <button type="button" onClick={() => { setText(SAMPLE_SPEC); setKind("hardware"); }} className="hit text-[11.5px] text-accent hover:underline">
              Insert sample spec
            </button>
          </div>
          <textarea
            rows={7}
            placeholder="Paste datasheet parameters, kernel source, or JSON config…"
            value={text}
            onChange={(e) => setText(e.target.value)}
            spellCheck={false}
            className="num w-full resize-y rounded-md border border-rule-strong bg-bg p-2.5 text-[11.5px] leading-relaxed text-ink outline-none focus:border-accent focus:ring-2 focus:ring-accent/20"
          />
        </div>

        {error && (
          <div className="rounded-md bg-danger-soft px-3 py-2 text-[11.5px] text-danger" role="alert">
            {error}{error.startsWith("This is Verilog") && <Button size="sm" className="mt-2 block" onClick={onCircuits}>Open Circuits</Button>}
          </div>
        )}

        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={busy || (!file && !text.trim())} onClick={() => onSubmit({ file, text, kind })}>
            {busy ? "Extracting…" : "Extract"}
          </Button>
        </div>
      </div>
    </UiDialog>
  );
}
