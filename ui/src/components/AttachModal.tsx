import { useEffect, useRef, useState } from "react";
import { IconPaperclip, IconX } from "../icons";

export function AttachModal({
  onClose, onSubmit, busy, error,
}: {
  onClose: () => void;
  onSubmit: (args: { file: File | null; text: string; kind: string }) => void;
  busy: boolean;
  error: string | null;
}) {
  const [mode, setMode] = useState<"file" | "paste">("file");
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [kind, setKind] = useState("auto");
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && !busy && onClose();
    document.addEventListener("keydown", k);
    return () => document.removeEventListener("keydown", k);
  }, [onClose, busy]);
  const ready = mode === "file" ? !!file : text.trim().length > 0;
  return (
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && !busy && onClose()}>
      <div className="modal" role="dialog" aria-label="Attach spec or kernel">
        <div className="modal-head">
          <span>Attach spec or kernel</span>
          <button className="icon-btn" onClick={onClose} disabled={busy}><IconX /></button>
        </div>
        <div className="modal-body">
          <div className="muted" style={{ fontSize: 12.5 }}>
            Extract a hardware description from a datasheet or paper, or a workload from kernel source. Every value comes back with
            the line it was read from, and anything the document doesn't state is listed as a gap with its default.
          </div>
          <div className="tabs">
            <button className={`tab ${mode === "file" ? "active" : ""}`} onClick={() => setMode("file")}>Upload file</button>
            <button className={`tab ${mode === "paste" ? "active" : ""}`} onClick={() => setMode("paste")}>Paste text</button>
          </div>
          {mode === "file" ? (
            <div
              className={`dropzone ${over ? "over" : ""}`}
              onClick={() => input.current?.click()}
              onDragOver={(e) => { e.preventDefault(); setOver(true); }}
              onDragLeave={() => setOver(false)}
              onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) setFile(f); }}
            >
              <IconPaperclip size={18} />
              <div style={{ marginTop: 6 }}>{file ? <span className="mono">{file.name} · {(file.size / 1024).toFixed(0)} KB</span> : "Drop a PDF, Markdown, text, or source file — or click to browse"}</div>
              <input ref={input} type="file" hidden accept=".pdf,.md,.txt,.html,.htm,.py,.cu,.cuh,.c,.cc,.cpp,.h,.hpp,.json,.yaml,.yml,.v,.sv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
            </div>
          ) : (
            <textarea className="input" rows={12} placeholder="Paste a datasheet excerpt, spec table, or kernel source…" value={text} onChange={(e) => setText(e.target.value)} />
          )}
          <label className="field" style={{ maxWidth: 240 }}>
            Interpret as
            <select className="select" value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="auto">Auto-detect</option>
              <option value="hardware">Hardware spec</option>
              <option value="kernel">Kernel / workload</option>
            </select>
          </label>
          {error && <div className="banner bad"><div>{error}</div></div>}
        </div>
        <div className="modal-foot">
          <button className="btn ghost" onClick={onClose} disabled={busy}>Cancel</button>
          <button className="btn primary" disabled={!ready || busy} onClick={() => onSubmit({ file: mode === "file" ? file : null, text: mode === "paste" ? text : "", kind })}>
            {busy ? "Extracting…" : "Extract"}
          </button>
        </div>
      </div>
    </div>
  );
}
