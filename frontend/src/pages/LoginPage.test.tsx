import { afterEach, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { LoginPage } from "./LoginPage";
import { setCsrfToken } from "../api/client";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setCsrfToken("");
});

function renderLogin() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/login"]}>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/" element={<h1>Overview</h1>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

it("signs in with labeled controls and the keyboard", async () => {
  const user = userEvent.setup();
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(Response.json({}, { status: 401 }))
    .mockResolvedValueOnce(
      Response.json({
        user: { id: "p", email: "r@example.org", role: "researcher" },
        csrf_token: "token",
      }),
    );
  vi.stubGlobal("fetch", fetcher);
  renderLogin();
  await user.tab();
  expect(document.activeElement).toBe(screen.getByLabelText("Email address"));
  await user.keyboard("r@example.org");
  await user.tab();
  await user.keyboard("test-only-password{Enter}");
  expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
  expect(JSON.parse(fetcher.mock.calls[1][1].body)).toEqual({
    email: "r@example.org",
    password: "test-only-password",
  });
});

it("shows the service error while preserving the entered email", async () => {
  const user = userEvent.setup();
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(Response.json({}, { status: 401 }))
      .mockResolvedValueOnce(
        Response.json(
          {
            error: {
              code: "INVALID_CREDENTIALS",
              message: "Invalid email or password",
            },
          },
          { status: 401 },
        ),
      ),
  );
  renderLogin();
  await user.type(screen.getByLabelText("Email address"), "r@example.org");
  await user.type(
    screen.getByLabelText("Password", { exact: true }),
    "invalid",
  );
  await user.click(screen.getByRole("button", { name: "Sign in" }));
  expect((await screen.findByRole("alert")).textContent).toContain(
    "Invalid email or password",
  );
  expect(screen.getByDisplayValue("r@example.org")).toBeTruthy();
});
