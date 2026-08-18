import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// PORT lets a host assign the dev-server port (preview tooling, containers);
// VITE_API_PROXY points the /api proxy at a backend other than the local default.
const port = Number(process.env.PORT) || 5176;
const apiTarget = process.env.VITE_API_PROXY ?? "http://localhost:8001";

export default defineConfig({
  plugins: [react()],
  server: {
    port,
    proxy: {
      "/api": {
        target: apiTarget,
        changeOrigin: true,
      },
    },
  },
});
