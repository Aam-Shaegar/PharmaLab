import { useRef, useState, type FormEvent } from "react";
import {
  useMutation,
  useQueryClient,
  useInfiniteQuery,
} from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import { ArrowRight, Upload } from "lucide-react";
import { queryString, request } from "../api/client";
import type { Job, Page } from "../api/types";
import { Empty, ErrorNotice } from "../components/ui/Feedback";
import {
  date,
  LoadMore,
  modelName,
  NoProject,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import { modelKey, useModels } from "../features/prediction/model";
import { useWorkspace } from "../features/projects/workspace";

export const isActive = (job: Job) =>
  job.status === "QUEUED" || job.status === "RUNNING";

function BatchWorkspace({ id }: { id: string }) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const [file, setFile] = useState<File>();
  const [model, setModel] = useState("");
  const key = useRef("");
  const models = useModels();
  const path = "/projects/" + id + "/jobs";
  const list = useInfiniteQuery({
    queryKey: [path],
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) =>
      request<Page<Job>>(path + queryString({ cursor: pageParam, limit: 30 }), {
        signal,
      }),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    refetchInterval: (q) =>
      q.state.data?.pages.some((page) => page.items.some(isActive))
        ? 2000
        : false,
  });
  const upload = useMutation({
    mutationFn: async () => {
      if (!file || file.size === 0)
        throw Error("Choose a nonempty UTF-8 CSV file.");
      if (file.size > 10 * 1024 * 1024)
        throw Error("The CSV exceeds the 10 MiB upload limit.");
      const ref = models.data?.items.find(
        (item) => modelKey(item.model) === model,
      )?.model;
      key.current ||= crypto.randomUUID();
      return request<Job>(
        "/projects/" +
          id +
          "/batch-jobs" +
          queryString({ model_id: ref?.model_id, version: ref?.version }),
        {
          method: "POST",
          headers: {
            "Content-Type": "text/csv; charset=utf-8",
            "Idempotency-Key": key.current,
          },
          body: file,
        },
      );
    },
    onSuccess: (job) => {
      key.current = "";
      client.setQueryData(["/jobs/" + job.id], job);
      void client.invalidateQueries({ queryKey: [path] });
      void client.invalidateQueries({ queryKey: ["/overview"] });
      navigate("/jobs/" + job.id);
    },
  });
  function submit(e: FormEvent) {
    e.preventDefault();
    upload.mutate();
  }
  const items = list.data?.pages.flatMap((page) => page.items) || [];
  return (
    <>
      <Panel title="Submit a batch">
        <form className="stack" onSubmit={submit}>
          <div className="upload-field">
            <Upload size={23} />
            <label>
              CSV file
              <input
                type="file"
                accept=".csv,text/csv"
                required
                onChange={(e) => {
                  setFile(e.target.files?.[0]);
                  key.current = "";
                  upload.reset();
                }}
              />
            </label>
            <p>
              UTF-8 CSV with a <code>smiles</code> header and optional{" "}
              <code>id</code>. Up to 10,000 rows and 10 MiB.
            </p>
          </div>
          <div className="filters">
            <label>
              Model
              <select
                value={model}
                onChange={(e) => {
                  setModel(e.target.value);
                  key.current = "";
                }}
              >
                <option value="">Active model</option>
                {models.data?.items.map((item) => (
                  <option
                    key={modelKey(item.model)}
                    value={modelKey(item.model)}
                  >
                    {modelName(item.model.model_id)} · {item.model.version}
                  </option>
                ))}
              </select>
            </label>
            <button
              className="btn primary"
              disabled={!file || upload.isPending}
            >
              <Upload size={15} />
              {upload.isPending ? "Uploading…" : "Start batch"}
            </button>
          </div>
          <ErrorNotice error={upload.error || models.error} />
        </form>
      </Panel>
      <Panel title="Project jobs">
        <QueryState query={list}>
          {items.length ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Job</th>
                    <th>Status</th>
                    <th>Progress</th>
                    <th>Model</th>
                    <th>Created</th>
                    <th>Details</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((job) => (
                    <tr key={job.id}>
                      <td className="mono">{job.id.slice(0, 8)}</td>
                      <td>
                        <span className="pill">{job.status}</span>
                      </td>
                      <td>{Math.round(job.progress)}%</td>
                      <td>{modelName(job.model.model_id)}</td>
                      <td>{date(job.created_at)}</td>
                      <td>
                        <Link
                          to={"/jobs/" + job.id}
                          aria-label={"Open job " + job.id}
                        >
                          <ArrowRight size={15} />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty title="No jobs in this project" />
          )}
          <LoadMore query={list} />
        </QueryState>
      </Panel>
    </>
  );
}
export default function BatchJobsPage() {
  const { project } = useWorkspace();
  return (
    <div className="stack">
      <PageHeader title="Batch jobs" description={project?.name} />
      {project ? (
        <BatchWorkspace key={project.id} id={project.id} />
      ) : (
        <NoProject />
      )}
    </div>
  );
}
