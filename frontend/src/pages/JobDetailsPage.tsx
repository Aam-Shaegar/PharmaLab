import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Download } from "lucide-react";
import { post, request } from "../api/client";
import { usePages } from "../api/queries";
import type { Job, JobResult } from "../api/types";
import { Empty, ErrorNotice } from "../components/ui/Feedback";
import {
  LoadMore,
  Modal,
  modelName,
  number,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import { isActive } from "./BatchJobsPage";

export default function JobDetailsPage() {
  const { id } = useParams();
  const path = "/jobs/" + id;
  const client = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const job = useQuery({
    queryKey: [path],
    queryFn: ({ signal }) => request<Job>(path, { signal }),
    refetchInterval: (q) =>
      !q.state.data || isActive(q.state.data) ? 2000 : false,
  });
  const value = job.data;
  const terminal = !!value && !isActive(value);
  const results = usePages<JobResult>(
    path + "/results",
    {},
    terminal && value.kind !== "EXPLANATION",
  );
  const cancel = useMutation({
    mutationFn: () => post<Job>(path + "/cancel"),
    onSuccess: async () => {
      setConfirm(false);
      await client.invalidateQueries({ queryKey: [path] });
    },
  });
  const items = results.data?.pages.flatMap((page) => page.items) || [];
  return (
    <div className="stack">
      <PageHeader title="Job details" description={id}>
        <Link to="/jobs" className="btn">
          <ArrowLeft size={15} />
          Back to jobs
        </Link>
      </PageHeader>
      <QueryState query={job}>
        {value && (
          <>
            <Panel
              title="Processing status"
              action={<span className="pill">{value.status}</span>}
            >
              <div className="inline">
                <strong>{number(value.progress, 0)}%</strong>
                <span>
                  {modelName(value.model.model_id)} · {value.model.version}
                </span>
              </div>
              <progress
                max={100}
                value={value.progress}
                aria-label="Job progress"
              />
              <div className="job-counts">
                {[
                  ["Rows", value.total],
                  ["Succeeded", value.succeeded],
                  ["Failed", value.failed],
                  ["Cancelled", value.cancelled],
                ].map(([label, count]) => (
                  <div key={label}>
                    <span>{label}</span>
                    <strong>{count}</strong>
                  </div>
                ))}
              </div>
              {isActive(value) && (
                <button className="btn" onClick={() => setConfirm(true)}>
                  Cancel job
                </button>
              )}
            </Panel>
            {value.kind !== "EXPLANATION" && (
              <Panel
                title="Batch results"
                action={
                  terminal && (
                    <div className="row-actions">
                      {["csv", "json"].map((format) => (
                        <a
                          key={format}
                          download
                          className="btn"
                          href={"/api/v1" + path + "/export?format=" + format}
                        >
                          <Download size={14} />
                          Export {format.toUpperCase()}
                        </a>
                      ))}
                    </div>
                  )
                }
              >
                {terminal ? (
                  <QueryState query={results}>
                    {items.length ? (
                      <div className="table-scroll">
                        <table>
                          <thead>
                            <tr>
                              <th>Input ID</th>
                              <th>SMILES</th>
                              <th>Status</th>
                              <th>LogS</th>
                              <th>Error code</th>
                            </tr>
                          </thead>
                          <tbody>
                            {items.map((item, index) => (
                              <tr key={index}>
                                <td>{item.input_id}</td>
                                <td className="mono wrap">
                                  {item.input_smiles}
                                </td>
                                <td>{item.status}</td>
                                <td>{number(item.predicted_logs, 3)}</td>
                                <td className="mono">
                                  {item.error_code || "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <Empty title="No result rows" />
                    )}
                    <LoadMore query={results} />
                  </QueryState>
                ) : (
                  <p className="muted">
                    Results will appear when processing finishes.
                  </p>
                )}
              </Panel>
            )}
          </>
        )}
      </QueryState>
      {confirm && (
        <Modal title="Cancel this job?" onClose={() => setConfirm(false)}>
          <p>Completed rows will stay available.</p>
          <ErrorNotice error={cancel.error} />
          <div className="row-actions">
            <button
              className="btn primary"
              disabled={cancel.isPending}
              onClick={() => cancel.mutate()}
            >
              Cancel job
            </button>
            <button className="btn" onClick={() => setConfirm(false)}>
              Keep running
            </button>
          </div>
        </Modal>
      )}
    </div>
  );
}
