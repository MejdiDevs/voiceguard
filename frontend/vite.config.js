import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// L'API FastAPI tourne sur :8000 ; le proxy évite tout souci de CORS en développement.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
});
