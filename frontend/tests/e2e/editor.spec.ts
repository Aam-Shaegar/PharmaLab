import { expect, test } from "@playwright/test";

test("the standalone editor synchronizes text and drawing in both directions", async ({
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
  const headers = { "X-CSRF-Token": (await login.json()).csrf_token };
  const project = await page.request.post("/api/v1/projects", {
    data: { name: "Editor " + crypto.randomUUID().slice(0, 8) },
    headers,
  });
  expect(project.status()).toBe(201);
  const { id } = await project.json();
  try {
    await page.goto("/analyze");
    await page.getByLabel("Current project").selectOption(id);
    const input = page.getByLabel("SMILES", { exact: true });
    await input.fill("CCO");
    await page.getByRole("button", { name: "Open editor" }).click();
    const frame = page.frameLocator('iframe[title="Ketcher molecular editor"]');
    await expect(
      page.getByText("Drawing synchronized", { exact: true }),
    ).toBeVisible({ timeout: 60_000 });
    const canvas = frame.getByTestId("canvas");
    await expect(canvas).toBeVisible();
    await expect(
      canvas.locator("text").filter({ hasText: "O" }).first(),
    ).toBeVisible();
    await input.fill("");
    await expect(canvas.locator("text").filter({ hasText: "O" })).toHaveCount(
      0,
    );
    await frame
      .getByRole("button", { name: /single bond/i })
      .first()
      .click();
    await canvas.click({ position: { x: 165, y: 100 } });
    await expect(input).not.toHaveValue("");
    await expect(
      page.getByText("SMILES synchronized", { exact: true }),
    ).toBeVisible();
    await page.screenshot({
      path: testInfo.outputPath("editor.png"),
      fullPage: true,
    });
  } finally {
    await page.request.post("/api/v1/projects/" + id + "/archive", { headers });
  }
});
