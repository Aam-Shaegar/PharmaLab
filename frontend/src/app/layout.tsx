import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Navigate, NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  BookOpen,
  Boxes,
  ChevronDown,
  ChevronRight,
  Clock3,
  FlaskConical,
  FolderClosed,
  GalleryVerticalEnd,
  Grid2x2,
  Layers,
  LogOut,
  Menu,
  Moon,
  PanelLeftClose,
  Sun,
} from "lucide-react";
import { post, setCsrfToken } from "../api/client";
import { usePages } from "../api/queries";
import type { Project } from "../api/types";
import { Brand, Busy, ErrorNotice } from "../components/ui/Feedback";
import { useSession } from "../features/auth/session";
import { ProjectContext } from "../features/projects/workspace";

const navigation = [
  { path: "/", label: "Overview", Icon: Grid2x2 },
  { path: "/projects", label: "Projects", Icon: FolderClosed },
  { path: "/analyze", label: "Analyze", Icon: FlaskConical },
  { path: "/molecules", label: "Molecules", Icon: Boxes },
  { path: "/jobs", label: "Batch jobs", Icon: GalleryVerticalEnd },
  { path: "/models", label: "Models", Icon: Layers },
  { path: "/research", label: "Research", Icon: BookOpen },
  { path: "/history", label: "History", Icon: Clock3 },
];

export function Layout() {
  const session = useSession();
  const client = useQueryClient();
  const location = useLocation();
  const projectsQuery = usePages<Project>(
    "/projects",
    {},
    Boolean(session.data),
  );
  const projects =
    projectsQuery.data?.pages
      .flatMap((page) => page.items)
      .filter((project) => !project.archived_at) || [];
  const key = "pharmalab.project." + (session.data?.user.id || "");
  const [picked, setPicked] = useState<Project>();
  const stored = session.data && localStorage.getItem(key);
  const project =
    projects.find((item) => item.id === (picked?.id || stored)) ||
    (picked?.id === stored ? picked : undefined) ||
    projects[0];
  const [menu, setMenu] = useState(false);
  const [dark, setDark] = useState(
    () => localStorage.getItem("pharmalab.theme") === "dark",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("pharmalab.theme", dark ? "dark" : "light");
  }, [dark]);
  const logout = useMutation({
    mutationFn: () => post("/auth/logout"),
    onSuccess: () => {
      setCsrfToken("");
      client.clear();
      client.setQueryData(["session"], null);
    },
  });
  if (session.isPending) return <Busy>Opening workspace…</Busy>;
  if (session.isError)
    return (
      <ErrorNotice error={session.error} retry={() => session.refetch()} />
    );
  if (!session.data) return <Navigate to="/login" replace />;
  const user = session.data.user;
  function select(value: Project) {
    setPicked(value);
    localStorage.setItem(key, value.id);
  }
  function clear() {
    setPicked(undefined);
    localStorage.removeItem(key);
  }
  const active =
    navigation.find((item) =>
      item.path === "/"
        ? location.pathname === "/"
        : location.pathname.startsWith(item.path),
    )?.label || "Workspace";
  return (
    <ProjectContext.Provider value={{ project, projects, select, clear }}>
      <a className="skip-link" href="#workspace-main">
        Skip to content
      </a>
      <div className="workspace">
        {menu && (
          <button
            className="scrim"
            onClick={() => setMenu(false)}
            aria-label="Close navigation"
          />
        )}
        <aside className={"sidebar" + (menu ? " open" : "")}>
          <div className="side-brand">
            <Brand />
            <button
              className="mobile-only icon-btn"
              onClick={() => setMenu(false)}
              aria-label="Close navigation panel"
            >
              <PanelLeftClose size={18} />
            </button>
          </div>
          <div className="nav-section">Workspace</div>
          <nav aria-label="Main navigation">
            {navigation.map(({ path, label, Icon }, i) => (
              <NavLink
                key={path}
                to={path}
                end={path === "/"}
                onClick={() => setMenu(false)}
                className={({ isActive }) =>
                  "nav-link" +
                  (isActive ? " active" : "") +
                  (i === 5 ? " section-start" : "")
                }
              >
                <Icon size={18} />
                {label}
              </NavLink>
            ))}
          </nav>
          <div className="side-footer">
            <div className="user">
              <span className="avatar">
                {user.email.slice(0, 1).toUpperCase()}
              </span>
              <div>
                <strong title={user.email}>{user.email}</strong>
                <small>{user.role}</small>
              </div>
            </div>
            <button
              className="side-logout"
              onClick={() => logout.mutate()}
              disabled={logout.isPending}
              aria-label="Sign out"
            >
              <LogOut size={17} />
            </button>
          </div>
        </aside>
        <div className="main-column">
          <header className="topbar">
            <div className="crumb">
              <button
                className="mobile-only icon-btn"
                onClick={() => setMenu(true)}
                aria-label="Open navigation"
              >
                <Menu size={19} />
              </button>
              <Activity size={17} />
              <span>Workspace</span>
              <ChevronRight size={14} />
              <strong>{active}</strong>
            </div>
            <div className="top-actions">
              {projects.length > 0 && (
                <div className="project-switch">
                  <FolderClosed size={15} />
                  <select
                    aria-label="Current project"
                    value={project?.id || ""}
                    onChange={(event) => {
                      if (event.target.value === "__more") {
                        void projectsQuery.fetchNextPage();
                        return;
                      }
                      const chosen = projects.find(
                        (item) => item.id === event.target.value,
                      );
                      if (chosen) select(chosen);
                    }}
                  >
                    {projects.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.name}
                      </option>
                    ))}
                    {projectsQuery.hasNextPage && (
                      <option value="__more">Load more projects…</option>
                    )}
                  </select>
                  <ChevronDown size={13} />
                </div>
              )}
              <button
                className="icon-btn theme-toggle"
                aria-label={dark ? "Use light theme" : "Use dark theme"}
                onClick={() => setDark(!dark)}
              >
                {dark ? <Sun size={18} /> : <Moon size={18} />}
              </button>
            </div>
          </header>
          <main className="content" id="workspace-main" tabIndex={-1}>
            <ErrorNotice error={logout.error} />
            {projectsQuery.error && (
              <ErrorNotice
                error={projectsQuery.error}
                retry={() => projectsQuery.refetch()}
              />
            )}
            <Outlet key={user.id} />
          </main>
        </div>
      </div>
    </ProjectContext.Provider>
  );
}
