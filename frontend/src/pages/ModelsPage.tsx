import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Layers } from "lucide-react";
import { post } from "../api/client";
import { useResource } from "../api/queries";
import type { Benchmarks, Model, Overview } from "../api/types";
import { Empty, ErrorNotice } from "../components/ui/Feedback";
import {
  date,
  Modal,
  modelName,
  number,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import { modelKey, useModels } from "../features/prediction/model";
import { useSession } from "../features/auth/session";

export default function ModelsPage() {
  const models = useModels();
  const session = useSession();
  const overview = useResource<Overview>("/overview");
  const bench = useResource<Benchmarks>("/research/benchmarks");
  const [chosen, setChosen] = useState<Model>();
  const client = useQueryClient();
  const activation = useMutation({
    mutationFn: () =>
      post(
        "/admin/models/" +
          encodeURIComponent(chosen!.model.model_id) +
          "/versions/" +
          encodeURIComponent(chosen!.model.version) +
          "/activate",
      ),
    onSuccess: async () => {
      await Promise.all([
        client.invalidateQueries({ queryKey: ["/models"] }),
        client.invalidateQueries({ queryKey: ["/overview"] }),
      ]);
      setChosen(undefined);
    },
  });
  return (
    <div className="stack">
      <PageHeader
        title="Model registry"
        description="Available model versions, evaluation metrics and supported operations."
      />
      <QueryState query={models}>
        {models.data?.items.length ? (
          <div className="model-grid">
            {models.data.items.map((model) => {
              const ref = model.model;
              const active =
                overview.data?.active_model &&
                modelKey(ref) === modelKey(overview.data.active_model);
              const metrics = bench.data?.models.find(
                (item) => item.model_id === ref.model_id,
              );
              return (
                <Panel key={modelKey(ref)} className="model-card">
                  <div className="inline">
                    <span className="tile-icon">
                      <Layers size={18} />
                    </span>
                    <span className="pill">
                      {active ? "Active" : model.state}
                    </span>
                  </div>
                  <h2>{modelName(ref.model_id)}</h2>
                  <p className="mono muted">{ref.version}</p>
                  <dl className="data-list">
                    {[
                      ["Algorithm", model.algorithm],
                      ["Representation", model.representation],
                      ["Runtime", model.runtime],
                      ["Feature schema", model.feature_schema_version],
                      [
                        "Artifact size",
                        number(model.artifact_size_bytes / 1048576, 2) + " MiB",
                      ],
                      [
                        "Trained",
                        model.trained_at
                          ? date(model.trained_at)
                          : "Unavailable",
                      ],
                    ].map(([label, value]) => (
                      <div style={{ display: "contents" }} key={label}>
                        <dt>{label}</dt>
                        <dd>{value || "Unavailable"}</dd>
                      </div>
                    ))}
                  </dl>
                  {metrics && (
                    <div className="model-metrics">
                      {[
                        ["CV MAE", metrics.cv_mae],
                        ["Validation MAE", metrics.validation_mae],
                        ["Test MAE", metrics.test_mae],
                      ].map(([label, val]) => (
                        <div key={label}>
                          <small>{label}</small>
                          <strong>{number(Number(val), 3)}</strong>
                        </div>
                      ))}
                    </div>
                  )}
                  <details>
                    <summary>Model card and capabilities</summary>
                    <p className="model-document">
                      {model.model_card || "No model card is available."}
                    </p>
                    <dl className="data-list">
                      {Object.entries(model.capabilities || {}).map(
                        ([key, on]) => (
                          <div key={key} style={{ display: "contents" }}>
                            <dt>{key}</dt>
                            <dd>{on ? "Supported" : "Unavailable"}</dd>
                          </div>
                        ),
                      )}
                      {Object.entries(model.evaluation || {}).map(
                        ([key, val]) => (
                          <div key={key} style={{ display: "contents" }}>
                            <dt>{key}</dt>
                            <dd>{number(val, 4)}</dd>
                          </div>
                        ),
                      )}
                    </dl>
                  </details>
                  {!active &&
                    session.data?.user.role === "admin" &&
                    ["AVAILABLE", "LOADED", "READY", "INACTIVE"].includes(
                      model.state.toUpperCase(),
                    ) && (
                      <button
                        className="btn"
                        onClick={() => {
                          activation.reset();
                          setChosen(model);
                        }}
                      >
                        Activate version
                      </button>
                    )}
                </Panel>
              );
            })}
          </div>
        ) : (
          <Empty title="No models are available" />
        )}
      </QueryState>
      <ErrorNotice error={bench.error || overview.error} />
      {chosen && (
        <Modal
          title="Activate model version?"
          onClose={() => setChosen(undefined)}
        >
          <div className="stack">
            <p>
              Use {modelName(chosen.model.model_id)} {chosen.model.version} for
              new predictions by default.
            </p>
            <ErrorNotice error={activation.error} />
            <button
              className="btn primary"
              disabled={activation.isPending}
              onClick={() => activation.mutate()}
            >
              Activate version
            </button>
          </div>
        </Modal>
      )}
    </div>
  );
}
