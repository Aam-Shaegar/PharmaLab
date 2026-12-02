import { lazy, Suspense } from "react";
import { Link, Route, Routes } from "react-router-dom";
import { Busy } from "../components/ui/Feedback";
import { LoginPage } from "../pages/LoginPage";
import { Layout } from "./layout";

const Dashboard = lazy(() => import("../pages/DashboardPage"));
const Projects = lazy(() => import("../pages/ProjectsPage"));
const Analyze = lazy(() => import("../pages/AnalyzePage"));
const Molecules = lazy(() => import("../pages/MoleculesPage"));
const Jobs = lazy(() => import("../pages/BatchJobsPage"));
const JobDetails = lazy(() => import("../pages/JobDetailsPage"));
const Models = lazy(() => import("../pages/ModelsPage"));
const Research = lazy(() => import("../pages/ResearchPage"));
const History = lazy(() => import("../pages/HistoryPage"));

export function AppRoutes() {
  return (
    <Suspense fallback={<Busy>Opening page…</Busy>}>
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route element={<Layout />}>
          <Route index element={<Dashboard />} />
          <Route path="/projects" element={<Projects />} />
          <Route path="/analyze" element={<Analyze />} />
          <Route path="/molecules" element={<Molecules />} />
          <Route path="/jobs" element={<Jobs />} />
          <Route path="/jobs/:id" element={<JobDetails />} />
          <Route path="/models" element={<Models />} />
          <Route path="/research" element={<Research />} />
          <Route path="/history" element={<History />} />
          <Route
            path="*"
            element={
              <>
                <h1>Page not found</h1>
                <Link to="/">Return to overview</Link>
              </>
            }
          />
        </Route>
      </Routes>
    </Suspense>
  );
}
