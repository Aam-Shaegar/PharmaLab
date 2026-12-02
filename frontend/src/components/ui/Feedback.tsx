import type { ReactNode } from "react";
import { AlertCircle, LoaderCircle, SearchX } from "lucide-react";
import { ApiError } from "../../api/client";

export function ErrorNotice({
  error,
  retry,
}: {
  error: unknown;
  retry?: () => void;
}) {
  if (!error) return null;
  const message =
    error instanceof Error
      ? error.message
      : "The request could not be completed.";
  return (
    <div className="notice error" role="alert">
      <AlertCircle size={17} aria-hidden="true" />
      <div>
        <strong>{message}</strong>
        {error instanceof ApiError && error.requestId && (
          <small>Request {error.requestId}</small>
        )}
      </div>
      {retry && (
        <button className="text-button" onClick={retry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Busy({ children = "Loading…" }: { children?: ReactNode }) {
  return (
    <div className="busy" role="status">
      <LoaderCircle size={17} className="spin" aria-hidden="true" />
      {children}
    </div>
  );
}

export function Empty({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <SearchX size={24} aria-hidden="true" />
      <strong>{title}</strong>
      {children && <div>{children}</div>}
    </div>
  );
}

export function Brand() {
  return (
    <span className="brand">
      <svg viewBox="0 0 36 36" width="36" height="36" aria-hidden="true">
        <rect width="36" height="36" rx="9" fill="#ccf165" />
        <g
          stroke="#192e2a"
          strokeWidth="2.6"
          fill="none"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="m9 12 9-5 9 5v10l-9 5-9-5z" />
          <path d="m9 12 9 5 9-5m-9 5v10" />
        </g>
      </svg>
      <span>
        Pharma<strong>Lab</strong>
      </span>
    </span>
  );
}
