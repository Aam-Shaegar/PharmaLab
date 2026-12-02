import { useState } from "react";
import { ArrowRight } from "lucide-react";
import { usePages } from "../api/queries";
import type { Prediction } from "../api/types";
import { Empty } from "../components/ui/Feedback";
import {
  date,
  LoadMore,
  modelName,
  NoProject,
  number,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import { useWorkspace } from "../features/projects/workspace";
import { PredictionResult } from "../features/prediction/PredictionResult";
import { useModels } from "../features/prediction/model";

function History({ id }: { id: string }) {
  const [model, setModel] = useState("");
  const [version, setVersion] = useState("");
  const [property, setProperty] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [selected, setSelected] = useState<Prediction>();
  const models = useModels();
  const nextDay = to
    ? new Date(to + "T00:00:00Z").getTime() + 86400000
    : undefined;
  const list = usePages<Prediction>("/projects/" + id + "/predictions", {
    model_id: model,
    version,
    property_id: property,
    from: from ? from + "T00:00:00Z" : "",
    to: nextDay ? new Date(nextDay).toISOString() : "",
  });
  const items = list.data?.pages.flatMap((page) => page.items) || [];
  return (
    <>
      <Panel>
        <div className="filters">
          <label>
            Model
            <select
              value={model}
              onChange={(e) => {
                setModel(e.target.value);
                setVersion("");
              }}
            >
              <option value="">All models</option>
              {Array.from(
                new Set(models.data?.items.map((m) => m.model.model_id)),
              ).map((m) => (
                <option key={m} value={m}>
                  {modelName(m)}
                </option>
              ))}
            </select>
          </label>
          <label>
            Version
            <input
              list="known-versions"
              value={version}
              onChange={(e) => setVersion(e.target.value)}
              placeholder="All versions"
            />
          </label>
          <datalist id="known-versions">
            {Array.from(
              new Set(
                models.data?.items
                  .filter((m) => !model || model === m.model.model_id)
                  .map((m) => m.model.version),
              ),
            ).map((v) => (
              <option key={v}>{v}</option>
            ))}
          </datalist>
          <label>
            Property
            <select
              value={property}
              onChange={(e) => setProperty(e.target.value)}
            >
              <option value="">All properties</option>
              <option value="aqueous_solubility">Aqueous solubility</option>
            </select>
          </label>
          <label>
            From (UTC)
            <input
              type="date"
              value={from}
              max={to || undefined}
              onChange={(e) => setFrom(e.target.value)}
            />
          </label>
          <label>
            Through (UTC)
            <input
              type="date"
              value={to}
              min={from || undefined}
              onChange={(e) => setTo(e.target.value)}
            />
          </label>
        </div>
        <QueryState query={list}>
          {items.length ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>SMILES</th>
                    <th>LogS</th>
                    <th>Model</th>
                    <th>Version</th>
                    <th>Created</th>
                    <th>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((item) => (
                    <tr key={item.id}>
                      <td className="mono wrap">{item.canonical_smiles}</td>
                      <td className="mono">{number(item.prediction, 3)}</td>
                      <td>{modelName(item.model.model_id)}</td>
                      <td className="mono">{item.model.version}</td>
                      <td>{date(item.created_at)}</td>
                      <td>
                        <button
                          className="icon-btn"
                          aria-label={
                            "View prediction for " + item.canonical_smiles
                          }
                          onClick={() => setSelected(item)}
                        >
                          <ArrowRight size={15} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty title="No predictions match these filters" />
          )}
          <LoadMore query={list} />
        </QueryState>
      </Panel>
      {selected && (
        <PredictionResult
          key={selected.id}
          value={selected}
          allowSave={false}
        />
      )}
    </>
  );
}
export default function HistoryPage() {
  const { project } = useWorkspace();
  return (
    <div className="stack">
      <PageHeader title="Prediction history" description={project?.name} />
      {project ? <History key={project.id} id={project.id} /> : <NoProject />}
    </div>
  );
}
