import react from "@vitejs/plugin-react";
// vitest/config rather than vite: same defineConfig, plus the `test` key below.
import { defineConfig } from "vitest/config";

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
  test: {
    // jsdom for the whole suite: the pure-function tests run fine under it, and
    // a single environment avoids per-file pragmas that are easy to forget on a
    // new component test.
    environment: "jsdom",
    setupFiles: ["./src/test-setup.ts"],
    restoreMocks: true,
  },
});
