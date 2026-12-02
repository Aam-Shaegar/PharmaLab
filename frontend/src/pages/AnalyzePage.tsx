import { useEffect, useRef, useState, type FormEvent } from "react";
import { useLocation } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Atom,
  ChevronDown,
  FlaskConical,
  PencilRuler,
  Play,
} from "lucide-react";
import { post, request } from "../api/client";
import { useResource } from "../api/queries";
import type {
  Inspection,
  Page,
  PredictInput,
  Prediction,
  Project,
  Property,
} from "../api/types";
import { Busy, ErrorNotice } from "../components/ui/Feedback";
import {
  modelName,
  NoProject,
  number,
  PageHeader,
  Panel,
} from "../components/ui/WorkspaceUI";
import { useWorkspace } from "../features/projects/workspace";
import MolecularEditor from "../features/molecular-editor/MolecularEditor";
import { modelKey, useModels } from "../features/prediction/model";
import { PredictionResult } from "../features/prediction/PredictionResult";

export default function AnalyzePage() {
  const { project } = useWorkspace();
  return (
    <div className="stack">
      <PageHeader
        title="Molecular analysis"
        description="Inspect a molecular structure and predict its aqueous solubility."
      />
      {project ? (
        <Analysis key={project.id} project={project} />
      ) : (
        <NoProject />
      )}
    </div>
  );
}

function Analysis({ project }: { project: Project }) {
  const location = useLocation();
  const client = useQueryClient();
  const [smiles, setSmiles] = useState<string>(location.state?.smiles || "");
  const [checked, setChecked] = useState("");
  const structure = smiles.trim();
  const tooLong = new TextEncoder().encode(structure).length > 4096;
  const [editor, setEditor] = useState(false);
  const [chosen, setChosen] = useState("");
  const idempotency = useRef({ payload: "", key: "" });
  const models = useModels();
  const properties = useResource<Page<Property>>("/properties");
  useEffect(() => {
    const t = setTimeout(() => setChecked(tooLong ? "" : structure), 450);
    return () => clearTimeout(t);
  }, [structure, tooLong]);
  const inspection = useQuery({
    queryKey: ["inspection", checked],
    enabled: !!checked,
    queryFn: ({ signal }) =>
      request<Inspection>("/molecules/inspect", {
        method: "POST",
        body: JSON.stringify({ smiles: checked }),
        signal,
      }),
    retry: false,
  });
  const prediction = useMutation({
    mutationFn: (input: PredictInput) => {
      const payload = JSON.stringify(input);
      if (idempotency.current.payload !== payload)
        idempotency.current = { payload, key: crypto.randomUUID() };
      return post<Prediction>(
        "/projects/" + project.id + "/predictions",
        input,
        idempotency.current.key,
      );
    },
    onSuccess: () => {
      idempotency.current.payload = "";
      for (const path of [
        "/overview",
        "/projects/" + project.id + "/predictions",
        "/projects/" + project.id + "/molecules",
      ])
        void client.invalidateQueries({ queryKey: [path] });
    },
  });
  function submit(e: FormEvent) {
    e.preventDefault();
    if (!structure || tooLong) return;
    const model =
      models.data?.items.find((item) => modelKey(item.model) === chosen)
        ?.model || null;
    prediction.mutate({
      smiles: structure,
      property_id: "aqueous_solubility",
      model,
      include_similarity: true,
      include_uncertainty: true,
    });
  }
  const inspected = checked === structure ? inspection.data : undefined;
  const result =
    prediction.data &&
    prediction.variables?.smiles === structure &&
    (chosen === "" || chosen === modelKey(prediction.data.model))
      ? prediction.data
      : undefined;
  return (
    <>
      <div className="split analyze-grid">
        <Panel
          title="Structure input"
          action={
            <span className="panel-icon">
              <FlaskConical size={18} />
            </span>
          }
        >
          <form className="stack" onSubmit={submit}>
            <label>
              SMILES
              <textarea
                aria-label="SMILES"
                className="mono"
                spellCheck={false}
                rows={3}
                value={smiles}
                required
                aria-invalid={tooLong || undefined}
                aria-describedby={tooLong ? "smiles-length" : undefined}
                onChange={(e) => setSmiles(e.target.value)}
                placeholder="Enter a molecular structure, e.g. CCO"
              />
            </label>
            {tooLong && (
              <p id="smiles-length" role="alert">
                SMILES exceeds the 4096-byte limit.
              </p>
            )}
            <div className="sample-row">
              <span>Try</span>
              {[
                ["Ethanol", "CCO"],
                ["Aspirin", "CC(=O)Oc1ccccc1C(=O)O"],
                ["Caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"],
              ].map(([label, sample]) => (
                <button
                  key={sample}
                  type="button"
                  className="sample"
                  onClick={() => setSmiles(sample)}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="split even compact">
              <label>
                Property
                <select
                  value="aqueous_solubility"
                  aria-label="Property"
                  onChange={() => {}}
                >
                  <option value="aqueous_solubility">
                    {properties.data?.items.find(
                      (item) => item.id === "aqueous_solubility",
                    )?.name || "Aqueous solubility"}
                  </option>
                </select>
              </label>
              <label>
                Model
                <select
                  value={chosen}
                  onChange={(e) => setChosen(e.target.value)}
                >
                  <option value="">Active model</option>
                  {models.data?.items.map((item) => (
                    <option
                      key={modelKey(item.model)}
                      value={modelKey(item.model)}
                    >
                      {modelName(item.model.model_id)} · {item.model.version}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <ErrorNotice
              error={models.error || properties.error || prediction.error}
            />
            <div className="row-actions">
              <button
                className="btn primary"
                disabled={!structure || tooLong || prediction.isPending}
              >
                <Play size={14} />
                {prediction.isPending ? "Running…" : "Run prediction"}
              </button>
              <button
                type="button"
                className="btn"
                aria-expanded={editor}
                onClick={() => setEditor(!editor)}
              >
                <PencilRuler size={15} />
                {editor ? "Close editor" : "Open editor"}
              </button>
            </div>
          </form>
        </Panel>
        <Panel
          title="Structure preview"
          className="preview-panel"
          action={<span className="pill">2D · RDKit</span>}
        >
          <div className="structure-preview">
            {inspected?.structure_png ? (
              <img
                alt="Submitted molecular structure"
                src={"data:image/png;base64," + inspected.structure_png}
              />
            ) : !smiles.trim() ? (
              <div>
                <Atom size={28} />
                <p>Enter a SMILES to view its structure.</p>
              </div>
            ) : checked !== smiles.trim() || inspection.isPending ? (
              <Busy>Inspecting structure…</Busy>
            ) : (
              <ErrorNotice error={inspection.error} />
            )}
          </div>
          {inspected && (
            <div className="preview-meta">
              <strong className="mono">{inspected.formula}</strong>
              <span>
                {inspected.atom_count} atoms · {inspected.fragment_count}{" "}
                fragment{inspected.fragment_count === 1 ? "" : "s"}
              </span>
            </div>
          )}
        </Panel>
      </div>
      {editor && (
        <Panel title="Molecular editor">
          <MolecularEditor smiles={smiles} onChange={setSmiles} />
        </Panel>
      )}
      {result && <PredictionResult key={result.id} value={result} />}
      {inspected && (
        <details className="panel descriptors">
          <summary>
            Molecular descriptors{" "}
            <span className="pill">
              {Object.keys(inspected.descriptors).length} features
            </span>
            <ChevronDown size={16} />
          </summary>
          <dl className="descriptor-grid">
            {Object.entries(inspected.descriptors).map(([name, value]) => (
              <div key={name}>
                <dt>{name}</dt>
                <dd>{number(value, 3)}</dd>
              </div>
            ))}
          </dl>
        </details>
      )}
    </>
  );
}
