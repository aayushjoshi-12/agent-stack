import type { NextConfig } from "next";

// `npm run build:static` exports the client-only UI to out/ for `agent-stack serve` to serve on
// the API's own port (P60); `npm run build` stays a normal build for `next start` and the visual
// tests. npm sets npm_lifecycle_event to the script's name on every platform.
const staticExport = process.env.npm_lifecycle_event === "build:static";

const config: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  ...(staticExport ? { output: "export" } : {}),
};

export default config;
