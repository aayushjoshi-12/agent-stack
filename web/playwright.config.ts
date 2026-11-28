// The visual regression suite (P58): the real API over a scripted model (tests/visual/serve.py)
// and the built web app (`next start`), screenshotted by Chromium. `npm run test:visual` builds and
// runs it; `npm run test:visual:update` rewrites the baselines. Baselines are per platform (the file name ends
// in -darwin or -linux): fonts rasterise differently, so only the committed platform is checked.
import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "visual",
  outputDir: "visual/.results",
  fullyParallel: false,
  workers: 1, // one API and one chat list: tests must not see each other's chats
  retries: 0, // a retry would hide flakiness, the thing this suite must not have
  reporter: [["list"]],
  timeout: 30_000,
  expect: {
    toHaveScreenshot: { maxDiffPixelRatio: 0.002, threshold: 0.2, animations: "disabled", caret: "hide" },
  },
  use: {
    baseURL: "http://127.0.0.1:3058",
    browserName: "chromium",
    viewport: { width: 1280, height: 820 },
    deviceScaleFactor: 1,
    locale: "en-US",
    timezoneId: "UTC",
    colorScheme: "light",
  },
  webServer: [
    {
      command: "uv run python -m tests.visual.serve",
      cwd: "..",
      url: "http://127.0.0.1:8858/health",
      reuseExistingServer: false, // always a fresh temp workspace
      timeout: 60_000,
    },
    {
      command: "npx next start -H 127.0.0.1 -p 3058",
      url: "http://127.0.0.1:3058",
      reuseExistingServer: false,
      timeout: 60_000,
    },
  ],
});
