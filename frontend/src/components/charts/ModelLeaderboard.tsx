import type { Benchmarks } from "../../api/types";
import { number, Panel } from "../ui/WorkspaceUI";

export function ModelLeaderboard({
  models,
  primaryModel,
}: {
  models: Benchmarks["models"];
  primaryModel: string;
}) {
  return (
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
                "SMILES P95 (ms)",
              ].map((s) => (
                <th key={s}>{s}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model_id}>
                <td>
                  <strong>{m.name}</strong>
                  {m.model_id === primaryModel && (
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
                  {number(m.interval_low, 3)}–{number(m.interval_high, 3)}
                </td>
                <td>
                  {m.smiles_p95_ms == null
                    ? "Unavailable"
                    : number(m.smiles_p95_ms, 2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
