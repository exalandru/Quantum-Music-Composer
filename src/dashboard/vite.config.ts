import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";

// `base` matters as much as `outDir`: the server mounts this build under `/dashboard`, so every asset URL in
// index.html has to be written relative to that prefix. The output lands *inside* the Python package, as
// `qmc/_dashboard`, because that is what it is: package data the server serves at `/dashboard`.
export default defineConfig({
  plugins: [react()],
  base: "/dashboard/",
  clearScreen: false,
  server: {
    port: 5373,
    strictPort: true,
    // `npm run dev` serves the page; the API still belongs to the server, so same-origin calls are forwarded to it.
    proxy: {
      "/admin": "http://127.0.0.1:8870",
      "/api": "http://127.0.0.1:8870",
      "/health": "http://127.0.0.1:8870",
    },
  },
  build: {
    target: ["safari17", "chrome120", "firefox120"],
    sourcemap: true,
    outDir: fileURLToPath(new URL("../server/qmc/_dashboard", import.meta.url)),
    emptyOutDir: true,
    // Two pages share this build: the dashboard (index.html, at /dashboard/) and the composer (composer.html, which the
    // server also serves at `/`). Each imports its own stylesheet, so neither inherits the other's global rules.
    rollupOptions: {
      input: {
        dashboard: fileURLToPath(new URL("index.html", import.meta.url)),
        composer: fileURLToPath(new URL("composer.html", import.meta.url)),
      },
    },
  },
});
