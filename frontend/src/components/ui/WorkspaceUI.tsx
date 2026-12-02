import { useEffect, useRef, type ReactNode } from "react";
import { ArrowDown, X } from "lucide-react";
import { Link } from "react-router-dom";
import { Busy, Empty, ErrorNotice } from "./Feedback";

export function PageHeader({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {children}
    </header>
  );
}

export function Panel({
  title,
  detail,
  action,
  children,
  className = "",
}: {
  title?: string;
  detail?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={"panel " + className}>
      {title && (
        <div className="panel-title">
          <div>
            <h2>{title}</h2>
            {detail && <p>{detail}</p>}
          </div>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

export function Modal({
  title,
  children,
  onClose,
}: {
  title: string;
  children: ReactNode;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    const trigger = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    return () => {
      dialog?.close();
      trigger?.focus();
    };
  }, []);
  return (
    <dialog ref={ref} className="modal" aria-label={title} onCancel={onClose}>
      <div className="panel-title">
        <h2>{title}</h2>
        <button
          className="icon-btn"
          type="button"
          onClick={onClose}
          aria-label="Close dialog"
        >
          <X size={18} />
        </button>
      </div>
      {children}
    </dialog>
  );
}

export function QueryState({
  query,
  children,
}: {
  query: { isPending: boolean; error: unknown; refetch: () => unknown };
  children: ReactNode;
}) {
  if (query.isPending) return <Busy />;
  if (query.error)
    return <ErrorNotice error={query.error} retry={() => query.refetch()} />;
  return <>{children}</>;
}

export function LoadMore({
  query,
}: {
  query: {
    hasNextPage: boolean;
    isFetchingNextPage: boolean;
    fetchNextPage: () => unknown;
  };
}) {
  if (!query.hasNextPage) return null;
  return (
    <button
      className="btn load-more"
      disabled={query.isFetchingNextPage}
      onClick={() => query.fetchNextPage()}
    >
      <ArrowDown size={15} />
      {query.isFetchingNextPage ? "Loading…" : "Load more"}
    </button>
  );
}

export function NoProject() {
  return (
    <Panel>
      <Empty title="Choose a project to continue">
        <Link to="/projects" className="btn primary">
          Open projects
        </Link>
      </Empty>
    </Panel>
  );
}

export function number(value?: number | null, digits = 2) {
  return value == null || !Number.isFinite(value)
    ? "—"
    : value.toLocaleString("en-US", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      });
}

export function date(value: string) {
  return new Date(value).toLocaleDateString("en-US", {
    timeZone: /^\d{4}-\d{2}-\d{2}$/.test(value) ? "UTC" : undefined,
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

export function modelName(value: string) {
  const names: Record<string, string> = {
    "stage12-ensemble-weighted-mixed": "Weighted ensemble",
    "stage13-gcn-depth-5": "GCN · 5 layers",
    "stage13-hybrid-depth-5": "Hybrid GCN",
    "stage12-xgboost-combined": "Tuned XGBoost",
    "stage10-xgboost-combined": "XGBoost baseline",
    "stage11-mlp-large-descriptors": "Descriptor MLP",
    "stage10-esol-refit-esol": "ESOL refit",
    "stage10-dummy-median-dummy": "Train median",
  };
  return names[value] || value;
}

export function exportJson(value: unknown, name: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
