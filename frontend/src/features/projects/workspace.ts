import { createContext, useContext } from "react";
import type { Project } from "../../api/types";

export const ProjectContext = createContext<{
  project?: Project;
  projects: Project[];
  select: (project: Project) => void;
  clear: () => void;
}>({ projects: [], select() {}, clear() {} });

export const useWorkspace = () => useContext(ProjectContext);
