import { createRoot } from "react-dom/client";
import { Editor } from "ketcher-react";
import type { Ketcher } from "ketcher-core";
import { StandaloneStructServiceProvider } from "ketcher-standalone/dist/binaryWasmNoRender";
import "ketcher-react/dist/index.css";

const host = window.location.origin;
const provider = new StandaloneStructServiceProvider();
function emit(type: string, value = "") {
  window.parent.postMessage({ source: "pharmalab-editor", type, value }, host);
}

function initialize(editor: Ketcher) {
  let applying = false;
  let revision = 0;
  let writes = Promise.resolve();
  let lastRead = 0;
  window.addEventListener("message", (event) => {
    if (
      event.origin !== host ||
      event.source !== window.parent ||
      event.data?.type !== "set-structure" ||
      typeof event.data.value !== "string"
    )
      return;
    const value = event.data.value;
    const current = ++revision;
    writes = writes.then(async () => {
      if (current !== revision) return;
      applying = true;
      try {
        if (value) await editor.setMolecule(value);
        else editor.editor.clear();
        if (current === revision) emit("applied", value);
      } catch {
        if (current === revision)
          emit("error", "Ketcher could not read this structure.");
      } finally {
        applying = false;
      }
    });
  });
  editor.editor.subscribe("change", async () => {
    if (applying) return;
    const read = ++lastRead;
    const before = revision;
    try {
      const value = await editor.getSmiles();
      if (!applying && read === lastRead && before === revision)
        emit("changed", value);
    } catch {
      emit("error", "This drawing cannot be represented as SMILES.");
    }
  });
  emit("ready");
}

createRoot(document.getElementById("editor")!).render(
  <Editor
    staticResourcesUrl="/"
    structServiceProvider={provider}
    disableMacromoleculesEditor
    onInit={initialize}
    errorHandler={(value) => emit("error", String(value))}
  />,
);
