import { useState, type FormEvent } from "react";
import { ArrowRight, Eye, EyeOff, LockKeyhole } from "lucide-react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Navigate } from "react-router-dom";
import { post, setCsrfToken } from "../api/client";
import type { Session } from "../api/types";
import { Brand, Busy, ErrorNotice } from "../components/ui/Feedback";
import { useSession } from "../features/auth/session";

export function LoginPage() {
  const session = useSession();
  const client = useQueryClient();
  const [visible, setVisible] = useState(false);
  const login = useMutation({
    mutationFn: (credentials: { email: string; password: string }) =>
      post<Session>("/auth/login", credentials),
    onSuccess: (value) => {
      setCsrfToken(value.csrf_token);
      client.setQueryData(["session"], value);
    },
  });
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    login.mutate({
      email: String(data.get("email")).trim(),
      password: String(data.get("password")),
    });
  }
  if (session.data) return <Navigate to="/" replace />;
  return (
    <main className="login-page">
      <div className="login-identity">
        <Brand />
        <div className="login-title">
          <span className="eyebrow">Molecular research</span>
          <h2>
            Aqueous
            <br />
            solubility
            <br />
            <em>workspace.</em>
          </h2>
        </div>
        <span className="login-version">PharmaLab / v1.0</span>
      </div>
      <div className="login-form">
        <div className="login-card">
          <span className="tile-icon">
            <LockKeyhole size={22} aria-hidden="true" />
          </span>
          <h1>Sign in</h1>
          <p>Use your research account to access your projects.</p>
          <form onSubmit={submit}>
            <label>
              Email address
              <input
                name="email"
                type="email"
                autoComplete="username"
                required
                placeholder="you@organization.org"
              />
            </label>
            <label>
              Password
              <span className="password-input">
                <input
                  name="password"
                  type={visible ? "text" : "password"}
                  autoComplete="current-password"
                  required
                />
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setVisible(!visible)}
                  aria-label={visible ? "Hide password" : "Show password"}
                >
                  {visible ? <EyeOff size={17} /> : <Eye size={17} />}
                </button>
              </span>
            </label>
            <ErrorNotice
              error={login.error || session.error}
              retry={session.error ? () => session.refetch() : undefined}
            />
            <button
              className="btn primary"
              disabled={login.isPending || session.isPending}
            >
              {login.isPending ? (
                <Busy>Signing in…</Busy>
              ) : (
                <>
                  Sign in <ArrowRight size={17} />
                </>
              )}
            </button>
          </form>
        </div>
      </div>
    </main>
  );
}
