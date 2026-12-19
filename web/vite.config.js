import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// API URL is set with VITE_API_URL (default http://localhost:8000). See src/lib/api.js
export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
});
