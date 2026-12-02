import { useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Archive, ArrowRight, FolderClosed, Pencil, Plus } from "lucide-react";
import { Link } from "react-router-dom";
import { post, request } from "../api/client";
import { usePages } from "../api/queries";
import type { Project } from "../api/types";
import { Empty, ErrorNotice } from "../components/ui/Feedback";
import {
  date,
  LoadMore,
  Modal,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import { useWorkspace } from "../features/projects/workspace";

export default function ProjectsPage() {
  const list = usePages<Project>("/projects");
  const { project, select, clear } = useWorkspace();
  const client = useQueryClient();
  const [dialog, setDialog] = useState<"new" | "edit" | "archive" | null>(null);
  const [target, setTarget] = useState<Project>();
  const mutation = useMutation({
    mutationFn: async (data: { name: string; description: string }) => {
      if (dialog === "archive")
        return post<Project>("/projects/" + target?.id + "/archive");
      if (dialog === "edit")
        return request<Project>("/projects/" + target?.id, {
          method: "PATCH",
          body: JSON.stringify(data),
        });
      return post<Project>("/projects", data);
    },
    onSuccess: async (value) => {
      if (value.archived_at) {
        if (project?.id === value.id) clear();
      } else select(value);
      await Promise.all([
        client.invalidateQueries({ queryKey: ["/projects"] }),
        client.invalidateQueries({ queryKey: ["/overview"] }),
      ]);
      setDialog(null);
    },
  });
  function open(mode: "new" | "edit" | "archive", value?: Project) {
    mutation.reset();
    setTarget(value);
    setDialog(mode);
  }
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    mutation.mutate({
      name: String(data.get("name") || "").trim(),
      description: String(data.get("description") || "").trim(),
    });
  }
  const items = list.data?.pages.flatMap((page) => page.items) || [];
  return (
    <div className="stack">
      <PageHeader
        title="Research projects"
        description="Manage molecule libraries, predictions and batch runs by project."
      >
        <button className="btn primary" onClick={() => open("new")}>
          <Plus size={16} />
          New project
        </button>
      </PageHeader>
      <QueryState query={list}>
        {items.length ? (
          <div className="project-grid">
            {items.map((item) => (
              <Panel key={item.id} className="project-card">
                <div className="inline">
                  <span className="tile-icon">
                    <FolderClosed size={20} />
                  </span>
                  {item.archived_at ? (
                    <span className="pill">Archived</span>
                  ) : (
                    project?.id === item.id && (
                      <span className="pill">Current project</span>
                    )
                  )}
                </div>
                <h2>{item.name}</h2>
                <p>{item.description || "No description"}</p>
                <small>Created {date(item.created_at)}</small>
                {!item.archived_at && (
                  <div className="project-controls">
                    <Link
                      to="/molecules"
                      onClick={() => select(item)}
                      className="small-link"
                    >
                      Open library <ArrowRight size={14} />
                    </Link>
                    <div>
                      <button
                        className="icon-btn"
                        onClick={() => open("edit", item)}
                        aria-label={"Edit " + item.name}
                      >
                        <Pencil size={15} />
                      </button>
                      <button
                        className="icon-btn"
                        onClick={() => open("archive", item)}
                        aria-label={"Archive " + item.name}
                      >
                        <Archive size={15} />
                      </button>
                    </div>
                  </div>
                )}
              </Panel>
            ))}
          </div>
        ) : (
          <Panel>
            <Empty title="No projects yet">
              Create a project to save your first molecular analysis.
            </Empty>
          </Panel>
        )}
        <LoadMore query={list} />
      </QueryState>
      {dialog && (
        <Modal
          title={
            dialog === "new"
              ? "New project"
              : dialog === "edit"
                ? "Edit project"
                : "Archive project"
          }
          onClose={() => setDialog(null)}
        >
          <form className="stack" onSubmit={submit}>
            {dialog === "archive" ? (
              <p>
                Archive <strong>{target?.name}</strong> and close it for new
                analyses?
              </p>
            ) : (
              <>
                <label>
                  Project name
                  <input
                    name="name"
                    required
                    maxLength={120}
                    defaultValue={target?.name}
                  />
                </label>
                <label>
                  Description
                  <textarea
                    name="description"
                    rows={3}
                    defaultValue={target?.description}
                  />
                </label>
              </>
            )}
            <ErrorNotice error={mutation.error} />
            <div className="row-actions">
              <button className="btn primary" disabled={mutation.isPending}>
                {mutation.isPending
                  ? "Saving…"
                  : dialog === "new"
                    ? "Create project"
                    : dialog === "edit"
                      ? "Save changes"
                      : "Archive project"}
              </button>
              <button
                className="btn"
                type="button"
                onClick={() => setDialog(null)}
              >
                Cancel
              </button>
            </div>
          </form>
        </Modal>
      )}
    </div>
  );
}
