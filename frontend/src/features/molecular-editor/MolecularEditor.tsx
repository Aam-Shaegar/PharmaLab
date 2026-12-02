import { useEffect, useRef, useState } from "react";
import { Busy } from "../../components/ui/Feedback";

export default function MolecularEditor({
  smiles,
  onChange,
}: {
  smiles: string;
  onChange: (value: string) => void;
}) {
  const iframe = useRef<HTMLIFrameElement>(null);
  const fromDrawing = useRef<string>();
  const [ready, setReady] = useState(false);
  const [status, setStatus] = useState("");
  useEffect(() => {
    function receive(event: MessageEvent) {
      if (
        event.origin !== location.origin ||
        event.source !== iframe.current?.contentWindow ||
        event.data?.source !== "pharmalab-editor"
      )
        return;
      const { type, value } = event.data;
      if (type === "ready") setReady(true);
      if (type === "applied") setStatus("Drawing synchronized");
      if (type === "error") setStatus(String(value));
      if (type === "changed" && typeof value === "string") {
        fromDrawing.current = value;
        onChange(value);
        setStatus("SMILES synchronized");
      }
    }
    window.addEventListener("message", receive);
    return () => window.removeEventListener("message", receive);
  }, [onChange]);
  useEffect(() => {
    if (!ready || smiles === fromDrawing.current) return;
    fromDrawing.current = undefined;
    const timer = setTimeout(() => {
      iframe.current?.contentWindow?.postMessage(
        { type: "set-structure", value: smiles.trim() },
        location.origin,
      );
    }, 350);
    return () => clearTimeout(timer);
  }, [smiles, ready]);
  return (
    <section className="editor-box" aria-label="Molecular editor">
      {!ready && <Busy>Loading molecular editor…</Busy>}
      <iframe
        ref={iframe}
        src="/editor.html"
        title="Ketcher molecular editor"
      />
      {status && <small role="status">{status}</small>}
    </section>
  );
}
