// Screenshots of the web UI's main states (P58). The API is tests/visual/serve.py: the real app
// over a scripted model that answers by keyword (markdown, edit, approve, hold, remember).
import { expect, type Page, test } from "@playwright/test";

const API = "http://127.0.0.1:8858";
const TOKEN = "visual-suite-token-0123456789";
const auth = { Authorization: `Bearer ${TOKEN}` };

test.beforeEach(async ({ page }) => {
  const conn = JSON.stringify({ base: API, token: TOKEN });
  await page.addInitScript((c) => sessionStorage.setItem("agent-stack:conn", c), conn);
});

// Every test starts from an empty chat list and no pending memory suggestions.
test.afterEach(async ({ request }) => {
  const sessions: { id: string }[] = await (await request.get(`${API}/sessions`, { headers: auth })).json();
  for (const s of sessions) await request.delete(`${API}/sessions/${s.id}`, { headers: auth });
  const pending: { id: string }[] = await (await request.get(`${API}/memories/suggestions`, { headers: auth })).json();
  for (const m of pending) await request.post(`${API}/memories/suggestions/${m.id}/reject`, { headers: auth });
});

/** The sidebar's times come from the server's clock: masked, so they never fail a run. */
const masks = (page: Page) => [page.getByRole("navigation", { name: "Conversations" }).locator("span.code")];

async function open(page: Page) {
  await page.goto("/");
  await page.locator("#composer").waitFor();
  await page.evaluate(() => document.fonts.ready);
}

async function send(page: Page, text: string) {
  await page.locator("#composer").fill(text);
  await page.getByRole("button", { name: "Send" }).click();
}

const chip = (page: Page) => page.getByLabel(/^Conversation cost:/).filter({ visible: true });

/** Sent, the run finished, and the cost chip has caught up with the last model call. */
async function finished(page: Page, cost: string) {
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible();
  await expect(chip(page)).toHaveText(cost);
}

async function snap(page: Page, name: string) {
  await page.mouse.move(0, 0); // no hover state
  await expect(page).toHaveScreenshot(name, { mask: masks(page) });
}

test("empty chat", async ({ page }) => {
  await open(page);
  await snap(page, "empty.png");
});

test("finished conversation with markdown and code", async ({ page }) => {
  await open(page);
  await send(page, "Show me how the config loader works, in markdown");
  await finished(page, "$0.0084 · 2.6k tok");
  await snap(page, "markdown.png");
});

test("tool calls and the diff of the change", async ({ page }) => {
  await open(page);
  await send(page, "Please edit notes.md to use Python 3.12");
  await finished(page, "$0.017 · 5.1k tok");
  await page.getByRole("article", { name: "Tool call: edit_file" }).getByRole("button").first().click();
  await snap(page, "tools.png");
  await page.getByRole("button", { name: /View changes to notes\.md/ }).click();
  await expect(page.getByText("Python 3.12").last()).toBeVisible();
  await snap(page, "tools-diff.png");
});

test("approval prompt", async ({ page }) => {
  await open(page);
  await send(page, "Run the tests, I will approve it");
  await expect(page.getByRole("button", { name: /^Approve/ })).toBeVisible();
  await expect(chip(page)).toHaveText("$0.0042 · 1.3k tok");
  await snap(page, "approval.png");
  await page.getByRole("button", { name: /^Reject/ }).click();
  await finished(page, "$0.013 · 3.8k tok");
});

test("queued message with an image", async ({ page }) => {
  await open(page);
  await send(page, "hold: keep working until stopped");
  await expect(page.getByRole("button", { name: /^Stop/ })).toBeVisible();
  // the picker button is off while running; a pasted or dropped image is taken, as here
  await page.locator("input[type=file]").setInputFiles("visual/fixtures/swatch.png");
  await page.locator("#composer").fill("Also look at this picture");
  await page.getByRole("button", { name: "Queue" }).click();
  await expect(page.getByText("queued").first()).toBeVisible();
  await snap(page, "queued.png");
  await page.getByRole("button", { name: /^Stop/ }).click();
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible();
});

test("memory suggestions panel", async ({ page }) => {
  await open(page);
  await send(page, "Please remember that I use Helix and fish");
  await expect(page.getByRole("region", { name: "Memory suggestions" })).toBeVisible();
  await finished(page, "$0.0084 · 2.6k tok");
  await snap(page, "memories.png");
});

test("cost chip", async ({ page }) => {
  await open(page);
  await send(page, "Show me the config loader in markdown");
  await finished(page, "$0.0084 · 2.6k tok");
  await page.mouse.move(0, 0);
  await expect(chip(page)).toHaveScreenshot("cost-chip.png");
});

test("dark theme", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await open(page);
  await send(page, "Show me how the config loader works, in markdown");
  await finished(page, "$0.0084 · 2.6k tok");
  await snap(page, "dark.png");
});

test("phone width", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page);
  await send(page, "Show me how the config loader works, in markdown");
  await finished(page, "$0.0084 · 2.6k tok");
  await snap(page, "phone.png");
});
