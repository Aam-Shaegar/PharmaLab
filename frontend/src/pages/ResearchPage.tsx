import { useState } from "react";
import type { PlotData } from "plotly.js";
import { ExternalLink } from "lucide-react";
import { useResource } from "../api/queries";
import type { Benchmarks, Datasets } from "../api/types";
import {
  number,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import ResearchChart from "../components/charts/ResearchChart";

function ResearchPlots({ data }: { data: Benchmarks }) {
  const [chart, setChart] = useState("Parity");
  let traces: Partial<PlotData>[];
  let x: string, y: string, detail: string;
  switch (chart) {
    case "Learning curves":
      x = "Epoch";
      y = "MAE (LogS)";
      detail = "GCN, five layers · CV fold 0";
      traces = [
        {
          x: data.learning_curves.map((p) => p.epoch),
          y: data.learning_curves.map((p) => p.train_online_mae),
          name: "Training",
          mode: "lines",
          type: "scatter",
        },
        {
          x: data.learning_curves.map((p) => p.epoch),
          y: data.learning_curves.map((p) => p.validation_mae),
          name: "Validation",
          mode: "lines",
          type: "scatter",
        },
      ];
      break;
    case "Chemical space":
      x = "Principal component 1";
      y = "Principal component 2";
      detail = "Validation molecules · PCA of graph embeddings";
      traces = [
        {
          x: data.embedding.map((p) => p.pc1),
          y: data.embedding.map((p) => p.pc2),
          type: "scatter",
          mode: "markers",
          marker: {
            size: 5,
            color: data.embedding.map((p) => p.log_s),
            colorscale: "Viridis",
            opacity: 0.78,
            showscale: true,
            colorbar: { title: { text: "LogS" } },
          },
        },
      ];
      break;
    case "Ablations":
      x = "Variant";
      y = "Mean MAE (LogS)";
      detail = "GINE input and architecture ablations";
      traces = [
        {
          type: "bar",
          x: data.ablations.map((p) => p.variant),
          y: data.ablations.map((p) => p.mae),
        },
      ];
      break;
    case "SHAP importance":
      x = "Mean absolute SHAP value";
      y = "Feature";
      detail = "Stage 12 XGBoost · twenty largest mean absolute contributions";
      traces = [
        {
          type: "bar",
          orientation: "h",
          x: data.importance.map((p) => p.mean_abs_shap).reverse(),
          y: data.importance.map((p) => p.feature).reverse(),
        },
      ];
      break;
    case "Similarity":
      x = "Similarity range";
      y = "MAE (LogS)";
      detail =
        "Primary model · error by structural similarity to training compounds";
      traces = [
        {
          type: "bar",
          x: data.similarity.map((p) => p.category),
          y: data.similarity.map((p) => p.mae),
          text: data.similarity.map((p) => p.count + " molecules"),
        },
      ];
      break;
    default: {
      x = "Measured LogS";
      y = "Predicted LogS";
      detail = "Primary model · independent scaffold test";
      const measured = data.parity.map((p) => p.y_true),
        predicted = data.parity.map((p) => p.y_pred);
      const ends = [
        Math.min(...measured, ...predicted),
        Math.max(...measured, ...predicted),
      ];
      traces = [
        {
          type: "scatter",
          mode: "markers",
          x: measured,
          y: predicted,
          name: "Compounds",
          marker: { size: 5, opacity: 0.48, color: "#3d8065" },
        },
        {
          type: "scatter",
          mode: "lines",
          x: ends,
          y: ends,
          name: "Identity",
          line: { dash: "dot", color: "#b67545" },
        },
      ];
    }
  }
  return (
    <Panel
      title="Experiment plots"
      detail={detail}
      action={
        <label className="chart-select">
          View
          <select value={chart} onChange={(e) => setChart(e.target.value)}>
            {[
              "Parity",
              "Learning curves",
              "Chemical space",
              "Ablations",
              "SHAP importance",
              "Similarity",
            ].map((item) => (
              <option key={item}>{item}</option>
            ))}
          </select>
        </label>
      }
    >
      <ResearchChart title={chart} data={traces} x={x} y={y} />
    </Panel>
  );
}

export default function ResearchPage() {
  const bench = useResource<Benchmarks>("/research/benchmarks");
  const datasets = useResource<Datasets>("/research/datasets");
  const b = bench.data;
  return (
    <div className="stack">
      <PageHeader
        title="Research dashboard"
        description="Published offline experiments from classical regression through graph neural networks."
      />
      <QueryState query={bench}>
        {b && (
          <>
            <Panel
              title="Model leaderboard"
              detail="Independent scaffold test · bootstrap intervals for test MAE"
            >
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      {[
                        "Model",
                        "Representation",
                        "CV MAE",
                        "Validation MAE",
                        "Test MAE",
                        "Test RMSE",
                        "Test R²",
                        "MAE interval",
                      ].map((s) => (
                        <th key={s}>{s}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {b.models.map((m) => (
                      <tr key={m.model_id}>
                        <td>
                          <strong>{m.name}</strong>
                          {m.model_id === b.primary_model && (
                            <span className="pill">Primary</span>
                          )}
                        </td>
                        <td>{m.representation}</td>
                        <td>{number(m.cv_mae, 3)}</td>
                        <td>{number(m.validation_mae, 3)}</td>
                        <td>{number(m.test_mae, 3)}</td>
                        <td>{number(m.test_rmse, 3)}</td>
                        <td>{number(m.test_r2, 3)}</td>
                        <td>
                          {number(m.interval_low, 3)}–
                          {number(m.interval_high, 3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
            <ResearchPlots data={b} />
            <div className="split">
              <Panel
                title="Paired model comparisons"
                detail="Bootstrap differences in test MAE"
              >
                <div className="table-scroll comparison-table">
                  <table>
                    <thead>
                      <tr>
                        <th>Model A</th>
                        <th>Model B</th>
                        <th>Δ MAE</th>
                        <th>Interval</th>
                      </tr>
                    </thead>
                    <tbody>
                      {b.pairs.map((row) => (
                        <tr key={row.model_a + row.model_b}>
                          <td>{row.model_a}</td>
                          <td>{row.model_b}</td>
                          <td>{number(row.delta_mae, 3)}</td>
                          <td>
                            {number(row.ci_lower, 3)}–{number(row.ci_upper, 3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
              <Panel
                title="Interval calibration"
                detail="Primary model · similarity-conditioned intervals"
              >
                <dl className="data-list">
                  {[
                    [
                      "Nominal coverage",
                      number(b.calibration.nominal * 100, 1) + "%",
                    ],
                    [
                      "Observed coverage",
                      number(b.calibration.observed * 100, 1) + "%",
                    ],
                    ["Mean width", number(b.calibration.width, 3) + " LogS"],
                    ["Molecules", number(b.calibration.count, 0)],
                  ].map(([label, v]) => (
                    <div key={label} style={{ display: "contents" }}>
                      <dt>{label}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>
              </Panel>
            </div>
          </>
        )}
      </QueryState>
      <QueryState query={datasets}>
        {datasets.data?.datasets.map((d) => (
          <Panel
            key={d.id}
            title={d.name + " v" + d.version}
            detail={d.split + " · " + d.license}
            action={
              <a
                className="small-link"
                href={d.source_url}
                target="_blank"
                rel="noreferrer"
              >
                Dataset source <ExternalLink size={14} />
              </a>
            }
          >
            <div className="job-counts">
              {[
                ["Raw", d.raw_rows],
                ["Retained", d.retained_rows],
                ["Train", d.train],
                ["Validation", d.validation],
                ["Test", d.test],
              ].map(([l, v]) => (
                <div key={l}>
                  <span>{l}</span>
                  <strong>{number(Number(v), 0)}</strong>
                </div>
              ))}
            </div>
            <ul className="limitations">
              {d.limitations.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </Panel>
        ))}
      </QueryState>
    </div>
  );
}
