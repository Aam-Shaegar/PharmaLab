import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Layers, Save } from "lucide-react";
import { post, request } from "../../api/client";
import { useResource } from "../../api/queries";
import type {
  Explanation,
  Job,
  Molecule,
  Page,
  Prediction,
  Similarity,
} from "../../api/types";
import { Busy, Empty, ErrorNotice } from "../../components/ui/Feedback";
import {
  exportJson,
  modelName,
  number,
  Panel,
  QueryState,
} from "../../components/ui/WorkspaceUI";
import { useModels, modelKey } from "./model";

export function PredictionResult({
  value,
  allowSave = true,
}: {
  value: Prediction;
  allowSave?: boolean;
}) {
  const client = useQueryClient();
  const models = useModels();
  const current = models.data?.items.find(
    (model) => modelKey(model.model) === modelKey(value.model),
  );
  const [name, setName] = useState("");
  const [showNeighbors, setShowNeighbors] = useState(false);
  const [jobId, setJobId] = useState("");
  const base = "/predictions/" + value.id + "/explanations";
  const explanations = useResource<Page<Explanation>>(base);
  const job = useQuery({
    queryKey: ["/jobs/" + jobId],
    enabled: Boolean(jobId),
    queryFn: ({ signal }) => request<Job>("/jobs/" + jobId, { signal }),
    refetchInterval: (q) =>
      q.state.data && !["QUEUED", "RUNNING"].includes(q.state.data.status)
        ? false
        : 2000,
  });
  const completed = job.data?.status === "COMPLETED";
  const generated = useQuery({
    queryKey: [base, jobId],
    enabled: completed,
    queryFn: ({ signal }) => request<Page<Explanation>>(base, { signal }),
  });
  const explanation = generated.data?.items[0] || explanations.data?.items[0];
  const explain = useMutation({
    mutationFn: () => post<Job>(base, undefined, crypto.randomUUID()),
    onSuccess: (result) => setJobId(result.id),
  });
  const neighbors = useQuery({
    queryKey: ["neighbors", value.id],
    enabled: showNeighbors,
    queryFn: ({ signal }) =>
      request<Similarity>("/molecules/similar", {
        method: "POST",
        signal,
        body: JSON.stringify({
          smiles: value.input_smiles,
          limit: 5,
          model: value.model,
        }),
      }),
  });
  const save = useMutation({
    mutationFn: () =>
      post<Molecule>("/projects/" + value.project_id + "/molecules", {
        smiles: value.canonical_smiles,
        name: name.trim(),
      }),
    onSuccess: () => {
      void client.invalidateQueries({
        queryKey: ["/projects/" + value.project_id + "/molecules"],
      });
      void client.invalidateQueries({ queryKey: ["/overview"] });
    },
  });
  const activeJob =
    !!jobId && (!job.data || ["QUEUED", "RUNNING"].includes(job.data.status));
  return (
    <div className="stack">
      <Panel
        title="Prediction result"
        className="prediction-card"
        action={<span className="pill">Aqueous solubility</span>}
      >
        <div className="prediction-readout">
          <strong data-testid="prediction-number">
            {number(value.prediction, 3)}
          </strong>
          <span>LogS</span>
        </div>
        {value.solubility_mol_l != null && (
          <p className="muted">
            {value.solubility_mol_l.toExponential(3)} mol/L
          </p>
        )}
        <div className="result-model">
          <Layers size={15} />
          <strong>{modelName(value.model.model_id)}</strong>
          <span className="mono" data-testid="prediction-version">
            {value.model.version}
          </span>
        </div>
        {value.warnings?.map((w) => (
          <p className="notice" key={w}>
            {w}
          </p>
        ))}
      </Panel>
      <div className="split even">
        <Panel title="Prediction interval">
          {value.interval ? (
            <>
              <div className="metric-text">
                {number(value.interval.lower)} to {number(value.interval.upper)}{" "}
                <small>LogS</small>
              </div>
              <p className="muted">
                {number(value.interval.nominal_coverage * 100, 0)}% nominal
                coverage · {value.interval.method}
              </p>
              <small>
                {value.interval.guaranteed_coverage
                  ? "Guaranteed coverage under the stated assumptions."
                  : "Empirical interval; coverage may vary for new structures."}
              </small>
            </>
          ) : (
            <p className="muted">An interval is unavailable for this model.</p>
          )}
        </Panel>
        <Panel title="Applicability domain">
          {value.applicability ? (
            <>
              <div className="metric-text">
                {number(value.applicability.max_similarity, 3)}{" "}
                <small>max. Tanimoto</small>
              </div>
              <p>
                {value.applicability.category} · Top-five mean{" "}
                {number(value.applicability.mean_top5_similarity, 3)}
              </p>
            </>
          ) : (
            <p className="muted">
              Structural similarity is unavailable for this prediction.
            </p>
          )}
        </Panel>
      </div>
      <Panel
        title="Training-set neighbors"
        action={
          <button
            className="btn"
            onClick={() => setShowNeighbors(!showNeighbors)}
          >
            {showNeighbors ? "Hide neighbors" : "Find neighbors"}
          </button>
        }
      >
        {!showNeighbors ? (
          <p className="muted">
            Compare the submitted structure with measured training compounds.
          </p>
        ) : (
          <QueryState query={neighbors}>
            {neighbors.data?.neighbors.length ? (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Train row</th>
                      <th>SMILES</th>
                      <th>Tanimoto</th>
                      <th>Measured LogS</th>
                    </tr>
                  </thead>
                  <tbody>
                    {neighbors.data.neighbors.map((item) => (
                      <tr key={item.row_id}>
                        <td>{item.row_id}</td>
                        <td className="mono wrap">{item.smiles}</td>
                        <td>{number(item.similarity, 3)}</td>
                        <td>{number(item.measured_logs, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty title="No comparable training structures" />
            )}
          </QueryState>
        )}
      </Panel>
      <Panel title="Prediction explanation">
        <ErrorNotice
          error={
            explain.error || job.error || generated.error || explanations.error
          }
        />
        {explanations.isPending || (completed && generated.isPending) ? (
          <Busy />
        ) : explanation ? (
          <>
            <strong>{explanation.method}</strong>
            <p>{explanation.interpretation}</p>
            <dl className="data-list">
              {explanation.contributions?.map((item) => (
                <div style={{ display: "contents" }} key={item.feature}>
                  <dt>{item.feature}</dt>
                  <dd>{number(item.value, 4)}</dd>
                </div>
              ))}
            </dl>
          </>
        ) : current &&
          "explainability" in current.capabilities &&
          !current.capabilities.explainability ? (
          <p className="muted">
            An explanation is unavailable for this model version.
          </p>
        ) : (
          <div className="row-actions">
            <button
              className="btn"
              disabled={explain.isPending || activeJob}
              onClick={() => explain.mutate()}
            >
              {activeJob || explain.isPending
                ? "Preparing explanation…"
                : "Request explanation"}
            </button>
            {job.data && !activeJob && <span>{job.data.status}</span>}
          </div>
        )}
      </Panel>
      <Panel title="Save and export">
        <div className="row-actions">
          {allowSave && (
            <form
              className="row-actions"
              onSubmit={(event) => {
                event.preventDefault();
                save.mutate();
              }}
            >
              <label>
                Molecule name
                <input
                  value={name}
                  onChange={(event) => {
                    setName(event.target.value);
                    save.reset();
                  }}
                  placeholder="Optional name"
                />
              </label>
              <button className="btn" disabled={save.isPending}>
                <Save size={15} />
                {save.isPending ? "Saving…" : "Save to library"}
              </button>
            </form>
          )}
          <button
            className="btn"
            onClick={() =>
              exportJson(value, "prediction-" + value.id + ".json")
            }
          >
            <Download size={15} />
            Export JSON
          </button>
        </div>
        <ErrorNotice error={save.error} />
        {save.isSuccess && <p role="status">Saved to the project library.</p>}
      </Panel>
    </div>
  );
}
