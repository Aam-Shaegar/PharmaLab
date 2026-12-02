import { expect, test } from "@playwright/test";
import type { Model } from "../../src/api/types";

test.use({ timezoneId: "America/Los_Angeles" });

test("model cards preserve a training day and localize an exact timestamp", async ({
  page,
}) => {
  const email = process.env.E2E_EMAIL;
  const password = process.env.E2E_PASSWORD;
  if (!email || !password)
    throw Error("Set E2E_EMAIL and E2E_PASSWORD for the test account");
  expect(
    (
      await page.request.post("/api/v1/auth/login", {
        data: { email, password },
      })
    ).ok(),
  ).toBe(true);
  await page.route("**/api/v1/models", async (route) => {
    const response = await route.fetch();
    expect(response.ok()).toBe(true);
    const catalog = await response.json();
    const base: Model = catalog.items[0];
    const cases = [
      { model_id: "Calendar date", trained_at: "2026-12-01" },
      { model_id: "Exact timestamp", trained_at: "2026-12-01T04:30:00Z" },
      { model_id: "Unknown date", trained_at: null },
    ];
    await route.fulfill({
      json: {
        ...catalog,
        items: cases.map(({ model_id, trained_at }) => ({
          ...base,
          model: { ...base.model, model_id },
          trained_at,
        })),
      },
    });
  });
  await page.goto("/models");
  for (const [name, expected] of [
    ["Calendar date", "Dec 1, 2026"],
    ["Exact timestamp", "Nov 30, 2026"],
    ["Unknown date", "Unavailable"],
  ]) {
    const card = page
      .locator(".model-card")
      .filter({ has: page.getByRole("heading", { name, exact: true }) });
    const training = card
      .locator("dt")
      .filter({ hasText: /^Trained$/ })
      .locator("+ dd");
    await expect(training).toHaveText(expected);
  }
});
