import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { Providers } from "./app/providers";
import { AppRoutes } from "./app/router";
import "./app/styles.css";

createRoot(document.getElementById("root")!).render(
  <Providers>
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  </Providers>,
);
