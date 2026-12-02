import { useState } from "react";
import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import { usePages, useResource } from "../api/queries";
import type { Molecule } from "../api/types";
import { Empty } from "../components/ui/Feedback";
import {
  date,
  LoadMore,
  Modal,
  modelName,
  NoProject,
  number,
  PageHeader,
  Panel,
  QueryState,
} from "../components/ui/WorkspaceUI";
import { useWorkspace } from "../features/projects/workspace";

function MoleculeCard({ id, close }: { id: string; close: () => void }) {
  const details = useResource<Molecule>("/molecules/" + id);
  const mol = details.data;
  return (
    <Modal title={mol?.name || "Molecule details"} onClose={close}>
      <QueryState query={details}>
        {mol && (
          <div className="stack">
            <img
              className="mol-detail-img"
              alt="Molecule structure"
              src={"/api/v1/molecules/" + id + "/structure.png"}
            />
            <p className="mono wrap">{mol.canonical_smiles}</p>
            <dl className="data-list">
              <dt>Added</dt>
              <dd>{date(mol.created_at)}</dd>
              <dt>Latest LogS</dt>
              <dd>{number(mol.latest_prediction?.prediction, 3)}</dd>
              <dt>Model</dt>
              <dd>
                {mol.latest_prediction
                  ? modelName(mol.latest_prediction.model.model_id)
                  : "—"}
              </dd>
            </dl>
            <dl className="descriptor-grid">
              {Object.entries(mol.descriptors || {}).map(([name, value]) => (
                <div key={name}>
                  <dt>{name}</dt>
                  <dd>{number(value, 3)}</dd>
                </div>
              ))}
            </dl>
            <Link
              className="btn primary"
              to="/analyze"
              state={{ smiles: mol.canonical_smiles }}
            >
              Open in analysis <ArrowRight size={14} />
            </Link>
          </div>
        )}
      </QueryState>
    </Modal>
  );
}

function Library({ projectId }: { projectId: string }) {
  const [q, setQ] = useState("");
  const [sort, setSort] = useState("created_at");
  const [order, setOrder] = useState("desc");
  const [selected, setSelected] = useState("");
  const list = usePages<Molecule>("/projects/" + projectId + "/molecules", {
    q: q.trim(),
    sort,
    order,
  });
  const items = list.data?.pages.flatMap((page) => page.items) || [];
  return (
    <Panel>
      <div className="filters">
        <label>
          Search molecules
          <input
            type="search"
            value={q}
            placeholder="Name or SMILES"
            onChange={(e) => setQ(e.target.value)}
          />
        </label>
        <label>
          Sort by
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            <option value="created_at">Date added</option>
            <option value="name">Name</option>
            <option value="prediction">Latest LogS</option>
          </select>
        </label>
        <label>
          Order
          <select value={order} onChange={(e) => setOrder(e.target.value)}>
            <option value="desc">Descending</option>
            <option value="asc">Ascending</option>
          </select>
        </label>
      </div>
      <QueryState query={list}>
        {items.length ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "Structure",
                    "Name",
                    "Canonical SMILES",
                    "MolWt (g/mol)",
                    "LogP",
                    "Last LogS",
                    "Model version",
                    "Added",
                  ].map((x) => (
                    <th key={x}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {items.map((item) => (
                  <tr key={item.id}>
                    <td>
                      <button
                        className="thumbnail"
                        onClick={() => setSelected(item.id)}
                        aria-label={
                          "Open molecule " +
                          (item.name || item.canonical_smiles)
                        }
                      >
                        <img
                          loading="lazy"
                          src={
                            "/api/v1/molecules/" + item.id + "/structure.png"
                          }
                          alt="Molecular structure"
                        />
                      </button>
                    </td>
                    <td>
                      <button
                        className="text-button"
                        onClick={() => setSelected(item.id)}
                      >
                        {item.name || "Unnamed molecule"}
                      </button>
                    </td>
                    <td className="mono wrap">{item.canonical_smiles}</td>
                    <td>{number(item.descriptors?.MolWt)}</td>
                    <td>{number(item.descriptors?.MolLogP)}</td>
                    <td>{number(item.latest_prediction?.prediction, 3)}</td>
                    <td className="mono">
                      {item.latest_prediction?.model.version || "—"}
                    </td>
                    <td>{date(item.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty
            title={q ? "No matching molecules" : "No molecules in this library"}
          >
            {q ? (
              "Try another name or SMILES."
            ) : (
              <Link to="/analyze" className="small-link">
                Open molecular analysis <ArrowRight size={14} />
              </Link>
            )}
          </Empty>
        )}
        <LoadMore query={list} />
      </QueryState>
      {selected && <MoleculeCard id={selected} close={() => setSelected("")} />}
    </Panel>
  );
}
export default function MoleculesPage() {
  const { project } = useWorkspace();
  return (
    <div className="stack">
      <PageHeader title="Molecular library" description={project?.name} />
      {project ? (
        <Library key={project.id} projectId={project.id} />
      ) : (
        <NoProject />
      )}
    </div>
  );
}
