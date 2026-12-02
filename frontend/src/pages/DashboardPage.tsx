import {
  ArrowDownRight,
  ArrowRight,
  Boxes,
  FlaskConical,
  FolderClosed,
  GalleryVerticalEnd,
  TrendingUp,
} from "lucide-react";
import { Link } from "react-router-dom";
import { usePages, useResource } from "../api/queries";
import type { Overview, Prediction } from "../api/types";
import {
  date,
  modelName,
  number,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import { Empty } from "../components/ui/Feedback";
import { useWorkspace } from "../features/projects/workspace";
import aspirin from "../assets/aspirin.png";

export default function DashboardPage() {
  const overview = useResource<Overview>("/overview");
  const { project } = useWorkspace();
  const recent = usePages<Prediction>(
    "/projects/" + project?.id + "/predictions",
    { limit: 5 },
    !!project,
  );
  return (
    <div className="stack">
      <PageHeader
        title="Workspace overview"
        description="Projects, predictions and molecular analyses at a glance."
      />
      <div className="dash-hero">
        <div>
          <div className="hero-label">
            <FlaskConical size={14} /> Molecular analysis
          </div>
          <h2>
            Explore aqueous
            <br />
            solubility.
          </h2>
          <p>
            Inspect a structure and predict its LogS using a versioned model.
          </p>
          <Link
            to={project ? "/analyze" : "/projects"}
            state={{ smiles: "CC(=O)Oc1ccccc1C(=O)O" }}
            className="btn primary"
          >
            {project ? "Analyze aspirin" : "Create a project"}
            <ArrowRight size={16} />
          </Link>
        </div>
        <figure>
          <img src={aspirin} alt="Two-dimensional structure of aspirin" />
          <figcaption>
            Acetylsalicylic acid <span>C₉H₈O₄</span>
          </figcaption>
        </figure>
      </div>
      <QueryState query={overview}>
        {overview.data && (
          <>
            <div className="stat-grid">
              {[
                {
                  label: "Projects",
                  value: overview.data.projects,
                  Icon: FolderClosed,
                  to: "/projects",
                },
                {
                  label: "Saved molecules",
                  value: overview.data.molecules,
                  Icon: Boxes,
                  to: "/molecules",
                },
                {
                  label: "Predictions",
                  value: overview.data.predictions,
                  Icon: TrendingUp,
                  to: "/history",
                },
                {
                  label: "Active jobs",
                  value: overview.data.active_jobs,
                  Icon: GalleryVerticalEnd,
                  to: "/jobs",
                },
              ].map(({ label, value, Icon, to }) => (
                <Link className="stat-card" key={label} to={to}>
                  <div>
                    <Icon size={16} />
                    {label}
                  </div>
                  <strong>{number(value, 0)}</strong>
                  <ArrowDownRight className="stat-arrow" size={14} />
                </Link>
              ))}
            </div>
            <div className="split">
              <Panel
                title="Recent predictions"
                detail={project?.name}
                action={
                  <Link className="small-link" to="/history">
                    View history <ArrowRight size={13} />
                  </Link>
                }
              >
                {!project ? (
                  <Empty title="No active project" />
                ) : (
                  <QueryState query={recent}>
                    {recent.data?.pages[0]?.items.length ? (
                      <div className="table-scroll">
                        <table>
                          <thead>
                            <tr>
                              <th>Structure</th>
                              <th>LogS</th>
                              <th>Date</th>
                            </tr>
                          </thead>
                          <tbody>
                            {recent.data.pages[0].items.map((item) => (
                              <tr key={item.id}>
                                <td className="mono wrap">
                                  {item.canonical_smiles}
                                </td>
                                <td className="mono">
                                  {number(item.prediction)}
                                </td>
                                <td>{date(item.created_at)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <Empty title="No predictions in this project" />
                    )}
                  </QueryState>
                )}
              </Panel>
              <Panel title="Active model">
                <div className="model-summary">
                  <span className="tile-icon">
                    <FlaskConical size={20} />
                  </span>
                  <div>
                    <strong>
                      {overview.data.active_model
                        ? modelName(overview.data.active_model.model_id)
                        : "No active model"}
                    </strong>
                    {overview.data.active_model && (
                      <small className="mono">
                        {overview.data.active_model.version}
                      </small>
                    )}
                  </div>
                </div>
                <div className="shortcuts">
                  <Link to="/models">
                    Model registry <ArrowRight size={14} />
                  </Link>
                  <Link to="/jobs">
                    Start a batch analysis <ArrowRight size={14} />
                  </Link>
                </div>
              </Panel>
            </div>
          </>
        )}
      </QueryState>
    </div>
  );
}
