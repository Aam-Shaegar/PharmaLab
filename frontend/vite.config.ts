import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwind()],
  base: "/",
  resolve: { alias: { events: "events/events.js" } },
  build: {
    commonjsOptions: { transformMixedEsModules: true },
    rollupOptions: { input: { app: "index.html", editor: "editor.html" } },
  },
  worker: { format: "es" },
  optimizeDeps: {
    include: ["ketcher-core", "ketcher-react", "lodash"],
    exclude: ["ketcher-standalone/dist/binaryWasmNoRender"],
  },
  server: {
    port: 5173,
    proxy: {
      "/api":
        process.env.PHARMALAB_API_URL ||
        loadEnv(mode, process.cwd(), "PHARMALAB_").PHARMALAB_API_URL ||
        "http://127.0.0.1:8080",
    },
  },
}));
