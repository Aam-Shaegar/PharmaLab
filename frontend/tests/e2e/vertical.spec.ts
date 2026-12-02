import { expect, test } from "@playwright/test";

test("a real prediction is stored in the signed-in project", async ({
  request,
}) => {
  const email = process.env.E2E_EMAIL || process.env.PHARMALAB_TEST_EMAIL;
  const password =
    process.env.E2E_PASSWORD || process.env.PHARMALAB_TEST_PASSWORD;
  if (!email || !password)
    throw Error("Set E2E_EMAIL and E2E_PASSWORD for the test account");
  const login = await request.post("/api/v1/auth/login", {
    data: { email, password },
  });
  expect(login.ok(), await login.text()).toBeTruthy();
  const session = await login.json();
  const headers = { "X-CSRF-Token": session.csrf_token };
  const created = await request.post("/api/v1/projects", {
    data: {
      name: "Browser test " + crypto.randomUUID(),
      description: "Prediction persistence",
    },
    headers,
  });
  expect(created.status(), await created.text()).toBe(201);
  const { id } = await created.json();
  try {
    const prediction = await request.post(
      `/api/v1/projects/${id}/predictions`,
      {
        headers: { ...headers, "Idempotency-Key": crypto.randomUUID() },
        data: {
          smiles: "CCO",
          property_id: "aqueous_solubility",
          model: null,
          include_similarity: true,
          include_uncertainty: true,
        },
      },
    );
    expect(prediction.status(), await prediction.text()).toBe(201);
    const value = await prediction.json();
    expect(Number.isFinite(value.prediction)).toBe(true);
    expect(value.model.version).toBeTruthy();
    const stored = await request.get(`/api/v1/predictions/${value.id}`);
    expect(stored.ok()).toBe(true);
    expect(await stored.json()).toMatchObject({
      id: value.id,
      prediction: value.prediction,
      model: value.model,
    });
  } finally {
    await request.post(`/api/v1/projects/${id}/archive`, { headers });
    await request.post("/api/v1/auth/logout", { headers });
  }
});
