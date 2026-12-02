import { expect, test } from "@playwright/test";

test("a researcher creates a project, predicts, exports a batch and signs out", async ({
  page,
}, testInfo) => {
  const email = process.env.E2E_EMAIL || process.env.PHARMALAB_TEST_EMAIL;
  const password =
    process.env.E2E_PASSWORD || process.env.PHARMALAB_TEST_PASSWORD;
  if (!email || !password)
    throw Error("Set E2E_EMAIL and E2E_PASSWORD for the test account");
  const projectName = "Browser workflow " + crypto.randomUUID().slice(0, 8);
  await page.goto("/login");
  await page.getByLabel("Email address").fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(
    page.getByRole("heading", { name: "Workspace overview" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Projects", exact: true }).click();
  await page.getByRole("button", { name: "New project" }).click();
  await page.getByLabel("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(
    page.getByRole("heading", { name: projectName, exact: true }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Analyze", exact: true }).click();
  const input = page.getByLabel("SMILES", { exact: true });
  const oversized = "C".repeat(4097);
  await input.fill(oversized);
  await expect(input).toHaveValue(oversized);
  await expect(page.getByRole("alert")).toHaveText(
    "SMILES exceeds the 4096-byte limit.",
  );
  await expect(
    page.getByRole("button", { name: "Run prediction" }),
  ).toBeDisabled();
  await input.fill("C1CC");
  await page.getByRole("button", { name: "Run prediction" }).click();
  await expect(page.getByRole("alert").first()).toBeVisible();
  await page.getByLabel("SMILES", { exact: true }).fill("CCO");
  await page.getByRole("button", { name: "Run prediction" }).click();
  await expect(
    page.getByRole("heading", { name: "Prediction result" }),
  ).toBeVisible();
  const version = await page.getByTestId("prediction-version").innerText();
  await expect(page.getByTestId("prediction-number")).toHaveText(
    /-?\d+(\.\d+)?/,
  );
  await page.screenshot({
    path: testInfo.outputPath("analysis.png"),
    fullPage: true,
  });
  await page.getByLabel("Molecule name").fill("Ethanol");
  await page.getByRole("button", { name: "Save to library" }).click();
  await expect(page.getByText("Saved to the project library.")).toBeVisible();
  await page.getByRole("link", { name: "Molecules", exact: true }).click();
  await page
    .getByRole("searchbox", { name: "Search molecules" })
    .fill("Ethanol");
  await page.getByRole("button", { name: "Open molecule Ethanol" }).click();
  const details = page.getByRole("dialog");
  await expect(details.getByText("CCO", { exact: true })).toBeVisible();
  await expect(details.getByText("MolWt", { exact: true })).toBeVisible();
  const image = details.getByRole("img", { name: "Molecule structure" });
  await expect
    .poll(() =>
      image.evaluate((node) => (node as HTMLImageElement).naturalWidth),
    )
    .toBeGreaterThan(0);
  await page.screenshot({
    path: testInfo.outputPath("library.png"),
    fullPage: true,
  });
  await details.getByRole("link", { name: "Open in analysis" }).click();
  await expect(page.getByLabel("SMILES", { exact: true })).toHaveValue("CCO");
  await page.getByRole("link", { name: "History", exact: true }).click();
  await expect(
    page.getByRole("table").getByText(version, { exact: true }).first(),
  ).toBeVisible();
  await page.getByRole("link", { name: "Batch jobs", exact: true }).click();
  await page.getByLabel("CSV file").setInputFiles({
    name: "molecules.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("id,smiles\nethanol,CCO\nincomplete,C1CC\n"),
  });
  const updates: number[] = [];
  page.on("response", (response) => {
    if (/\/api\/v1\/jobs\/[^/?]+$/.test(response.url()))
      updates.push(Date.now());
  });
  await page.getByRole("button", { name: "Start batch" }).click();
  await expect(
    page.getByText("COMPLETED", { exact: true }).first(),
  ).toBeVisible({ timeout: 100_000 });
  await expect(
    page.getByRole("table").getByText("incomplete", { exact: true }),
  ).toBeVisible();
  const before = updates.length;
  await expect(
    page.waitForResponse(
      (response) => /\/api\/v1\/jobs\/[^/?]+$/.test(response.url()),
      { timeout: 2600 },
    ),
  ).rejects.toThrow(/Timeout/i);
  expect(updates.length).toBe(before);
  for (const format of ["CSV", "JSON"]) {
    const download = page.waitForEvent("download");
    await page.getByRole("link", { name: "Export " + format }).click();
    expect((await download).suggestedFilename().toLowerCase()).toContain(
      format.toLowerCase(),
    );
  }
  await page.getByRole("button", { name: "Sign out" }).click();
  await page.goto("/history");
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
});
