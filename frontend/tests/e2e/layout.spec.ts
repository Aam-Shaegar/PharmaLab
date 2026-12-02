import { expect, test } from "@playwright/test";

test("the public sign-in form fits mobile and desktop screens", async ({
  page,
}, testInfo) => {
  await page.route("**/api/v1/auth/me", (route) =>
    route.fulfill({
      status: 401,
      json: {
        error: { code: "UNAUTHENTICATED", message: "Sign in required" },
      },
    }),
  );
  for (const [width, height] of [
    [1440, 980],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    await page.goto("/login");
    await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Sign in" })).toBeEnabled();
    await page.keyboard.press("Tab");
    await expect(page.getByLabel("Email address")).toBeFocused();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    await page.getByLabel("Password", { exact: true }).fill("visible-test");
    await page.getByRole("button", { name: "Show password" }).click();
    await expect(page.getByLabel("Password", { exact: true })).toHaveAttribute(
      "type",
      "text",
    );
    await page.getByRole("button", { name: "Hide password" }).click();
    await page.getByLabel("Password", { exact: true }).fill("");
    await page.screenshot({
      path: testInfo.outputPath("login-" + width + ".png"),
    });
  }
});

test("the research dashboard renders published plots, data and accessible navigation", async ({
  page,
}, testInfo) => {
  const email = process.env.E2E_EMAIL || process.env.PHARMALAB_TEST_EMAIL;
  const password =
    process.env.E2E_PASSWORD || process.env.PHARMALAB_TEST_PASSWORD;
  if (!email || !password)
    throw Error("Set E2E_EMAIL and E2E_PASSWORD for the test account");
  const login = await page.request.post("/api/v1/auth/login", {
    data: { email, password },
  });
  expect(login.ok()).toBe(true);
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Workspace overview" }),
  ).toBeVisible();
  await page.screenshot({
    path: testInfo.outputPath("overview.png"),
    fullPage: true,
  });
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Model leaderboard" }),
  ).toBeVisible();
  await expect(
    page.getByRole("columnheader", { name: "SMILES P95 (ms)" }),
  ).toBeVisible();
  const benchmarks = await page.request.get("/api/v1/research/benchmarks");
  expect(benchmarks.ok()).toBe(true);
  const published = await benchmarks.json();
  for (const model of published.models) {
    const row = page
      .getByRole("row")
      .filter({ has: page.getByText(model.name, { exact: true }) });
    const latency =
      model.smiles_p95_ms == null
        ? "Unavailable"
        : model.smiles_p95_ms.toLocaleString("en-US", {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2,
          });
    await expect(row.getByRole("cell").last()).toHaveText(latency);
  }
  await expect(page.locator(".js-plotly-plot")).toBeVisible();
  const view = page.getByRole("combobox", { name: "View", exact: true });
  for (const name of [
    "Learning curves",
    "Chemical space",
    "Ablations",
    "SHAP importance",
    "Similarity",
    "Parity",
  ]) {
    await view.selectOption(name);
    await expect(page.getByRole("img", { name, exact: true })).toBeVisible();
  }
  await page.getByRole("button", { name: "Use dark theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.screenshot({
    path: testInfo.outputPath("research-dark.png"),
    fullPage: true,
  });
  await page.getByRole("link", { name: "Models", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Model registry" }),
  ).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Research dashboard" }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.screenshot({
    path: testInfo.outputPath("research-mobile.png"),
    fullPage: true,
  });
});
