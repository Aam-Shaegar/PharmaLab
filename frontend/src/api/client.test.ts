import { afterEach, expect, it, vi } from "vitest";
import { ApiError, post, queryString, request, setCsrfToken } from "./client";

afterEach(() => {
  vi.unstubAllGlobals();
  setCsrfToken("");
});

it("sends the session and CSRF token for a keyed prediction", async () => {
  const fetcher = vi.fn().mockResolvedValue(Response.json({ prediction: 0 }));
  vi.stubGlobal("fetch", fetcher);
  setCsrfToken("session-token");
  expect(await post("/projects/p/predictions", { smiles: "O" }, "key")).toEqual(
    { prediction: 0 },
  );
  const [url, init] = fetcher.mock.calls[0];
  expect(url).toBe("/api/v1/projects/p/predictions");
  expect(init.credentials).toBe("same-origin");
  expect(init.headers.get("X-CSRF-Token")).toBe("session-token");
  expect(init.headers.get("Idempotency-Key")).toBe("key");
});

it("retains the request ID for a failed structure", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(
      Response.json(
        {
          error: {
            message: "Invalid molecular structure",
            code: "INVALID_SMILES",
            request_id: "r1",
          },
        },
        { status: 422 },
      ),
    ),
  );
  await expect(
    post("/molecules/inspect", { smiles: "?" }),
  ).rejects.toMatchObject({
    code: "INVALID_SMILES",
    requestId: "r1",
    status: 422,
  });
});

it("accepts empty success and gateway errors", async () => {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(new Response("Unavailable", { status: 503 })),
  );
  await expect(post("/auth/logout")).resolves.toBeUndefined();
  await expect(request("/models")).rejects.toBeInstanceOf(ApiError);
});

it("encodes search and pagination without blank filters", () => {
  expect(
    queryString({ q: "C#C", limit: 0, cursor: "", model: undefined }),
  ).toBe("?q=C%23C&limit=0");
});
