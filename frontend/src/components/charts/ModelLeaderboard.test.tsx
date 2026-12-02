import { render, screen, within } from "@testing-library/react";
import { expect, test } from "vitest";
import { ModelLeaderboard } from "./ModelLeaderboard";

test("distinguishes measured latency from an unpublished benchmark", () => {
  const values = {
    representation: "graph",
    cv_mae: 0.8,
    validation_mae: 0.78,
    test_mae: 0.79,
    test_rmse: 1.18,
    test_r2: 0.77,
    interval_low: 0.72,
    interval_high: 0.84,
  };
  render(
    <ModelLeaderboard
      primaryModel="measured"
      models={[
        {
          ...values,
          model_id: "measured",
          name: "Measured model",
          smiles_p95_ms: 2.2248,
        },
        {
          ...values,
          model_id: "pending",
          name: "Unmeasured model",
          smiles_p95_ms: null,
        },
      ]}
    />,
  );
  const measured = screen.getByRole("row", { name: /^Measured model/ });
  expect(within(measured).getByRole("cell", { name: "2.22" })).toBeTruthy();
  const pending = screen.getByRole("row", { name: /^Unmeasured model/ });
  expect(
    within(pending).getByRole("cell", { name: "Unavailable" }),
  ).toBeTruthy();
});
