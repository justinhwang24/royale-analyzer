import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `vite build --mode demo` (npm run build:demo) makes the static GitHub Pages demo: relative asset paths and the
// pre-computed report from demo-public/ (written by scripts/export_demo.py). VITE_DEMO comes from .env.demo.
export default defineConfig(({ mode }) => ({
  plugins: [react()],
  base: mode === "demo" ? "./" : "/",
  publicDir: mode === "demo" ? "demo-public" : "public",
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: mode === "demo" ? "dist-demo" : "dist", emptyOutDir: true },
}));
