import type { ApiEvent } from "./events.ts";

export type Conn = { base: string; token: string };
export type SessionSummary = { id: string; title: string; updated_at?: string | null; branch_of?: string | null };
export type HistoryRow = {
  kind: "user" | "assistant" | "tool" | "compaction" | "merge";
  text: string;
  args: Record<string, unknown> | null;
  result: string | null;
  /** A user message's images: stored names, fetched with `api.image`. */
  images?: string[];
  /** The names the user knew those images by, in the same order. */
  image_names?: string[];
  /** The run that wrote it ("" for older lines). */
  run_id?: string;
  /** A turn's own prompt: the turn it rewinds to (`TurnInfo.started_event_id`). */
  started_event_id?: string | null;
};
export type SessionDetail = { id: string; title: string | null; branch_of: string | null; history: HistoryRow[] };
export type RunInfo = {
  id: string;
  session_id: string;
  status: string;
  steps: number;
  tool_calls: number;
  error: string | null;
  parent_run_id: string | null;
};

export type UsageInfo = {
  calls: number;
  priced_calls: number;
  input_tokens: number;
  output_tokens: number;
  reasoning_tokens: number;
  /** Input tokens read from / written to the provider's prompt cache (both inside `input_tokens`). */
  cache_read_tokens: number;
  cache_write_tokens: number;
  cost_usd: number;
  budget_usd: number | null;
  by_model: Record<string, number>;
  models_summary: string;
  summary: string;
};

export type BranchTree = { text: string; mermaid: string; branches: { id: string; title: string }[] };
export type BranchSide = {
  session_id: string;
  title: string;
  turns: { user_text: string; reply: string }[];
  files: { path: string; status: string; added: number; removed: number }[];
  merges: number;
};
/** Two branches of one conversation: what they share and what each did after they split. */
export type BranchDiff = {
  ours: BranchSide;
  theirs: BranchSide;
  shared_turns: number;
  last_shared: string;
  split_at: string | null;
  both_changed: string[];
  text: string;
};

export type SlashCommand = {
  name: string;
  description: string;
  kind: "skill" | "builtin" | "mcp";
  /** A built-in that changes the conversation, so it waits until no run is going. */
  idle?: boolean;
};

export type ChangedFile = { path: string; kind: "created" | "modified"; edits: number; added: number; removed: number };
export type ChangedFileDetail = ChangedFile & {
  diff: string;
  diff_truncated: boolean;
  before: string | null;
  after: string;
};

export type TurnInfo = {
  owner_session_id: string;
  started_event_id: string;
  completed_event_id: string | null;
  timestamp: string;
  user_text: string;
  files_changed: number;
};
/** A fact the assistant suggested remembering (P53); stored only once the user keeps it. */
export type MemorySuggestion = { id: string; key: string; value: string; run_id: string };
/** A fact kept for the user across conversations. */
export type Memory = { key: string; value: string; updated_at: string };
export type FileMoves = { moved: { path: string; action: string }[]; conflicts: string[] };
export type RewindResult = { session_id: string; prompt: string; files: FileMoves };

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function call<T>(conn: Conn, path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${conn.base}${path}`, {
      ...init,
      headers: { Authorization: `Bearer ${conn.token}`, "Content-Type": "application/json", ...init.headers },
    });
  } catch {
    throw new ApiError("Cannot reach the agent-stack server. Is `agent-stack web` running?", 0);
  }
  if (response.status === 401) throw new ApiError("The token was rejected.", 401);
  if (!response.ok) {
    const detail = await response.json().then(
      (j: { detail?: unknown }) => String(j.detail ?? ""),
      () => "",
    );
    const fallback =
      response.status === 429
        ? "Too many requests: wait a moment and try again."
        : `Request failed (${response.status})`;
    throw new ApiError(detail || fallback, response.status);
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

/** The file name in a `Content-Disposition: attachment; filename="..."` header. Exported for tests. */
export function attachmentName(disposition: string | null, fallback: string): string {
  const match = /filename="?([^";]+)"?/i.exec(disposition ?? "");
  return match?.[1] ?? fallback;
}

/** Download a conversation as Markdown or JSON: the file's name and contents. */
async function exportSession(c: Conn, id: string, fmt: "md" | "json"): Promise<{ name: string; blob: Blob }> {
  const response = await fetch(`${c.base}/sessions/${encodeURIComponent(id)}/export?fmt=${fmt}`, {
    headers: { Authorization: `Bearer ${c.token}` },
  }).catch(() => {
    throw new ApiError("Cannot reach the agent-stack server. Is `agent-stack web` running?", 0);
  });
  if (!response.ok) throw new ApiError(`Export failed (${response.status})`, response.status);
  return {
    name: attachmentName(response.headers.get("Content-Disposition"), `conversation.${fmt}`),
    blob: await response.blob(),
  };
}

const json = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

export const api = {
  health: async (base: string): Promise<boolean> => {
    try {
      return (await fetch(`${base}/health`)).ok;
    } catch {
      return false;
    }
  },
  sessions: (c: Conn) => call<SessionSummary[]>(c, "/sessions?limit=100"),
  newSession: (c: Conn) => call<{ id: string }>(c, "/sessions", { method: "POST" }),
  session: (c: Conn, id: string) => call<SessionDetail>(c, `/sessions/${encodeURIComponent(id)}`),
  rename: (c: Conn, id: string, title: string) =>
    call<{ id: string }>(c, `/sessions/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify({ title }),
    }),
  remove: (c: Conn, id: string) => call<void>(c, `/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  send: (c: Conn, id: string, text: string, images: { name: string; data: string }[] = []) =>
    call<{ run_id: string }>(c, `/sessions/${encodeURIComponent(id)}/messages`, json({ text, images })),
  /** A stored image of a conversation as an object URL (the route needs the bearer token). */
  image: async (c: Conn, id: string, name: string): Promise<string> => {
    const response = await fetch(`${c.base}/sessions/${encodeURIComponent(id)}/images/${encodeURIComponent(name)}`, {
      headers: { Authorization: `Bearer ${c.token}` },
    });
    if (!response.ok) throw new ApiError(`Image failed (${response.status})`, response.status);
    return URL.createObjectURL(await response.blob());
  },
  branch: (c: Conn, id: string, eventId: string) =>
    call<{ id: string }>(c, `/sessions/${encodeURIComponent(id)}/branch`, json({ event_id: eventId })),
  commands: (c: Conn) => call<SlashCommand[]>(c, "/commands"),
  approvalMode: (c: Conn) => call<{ mode: string; modes: string[] }>(c, "/approval-mode"),
  setApprovalMode: (c: Conn, mode: string) =>
    call<{ mode: string }>(c, "/approval-mode", { method: "PUT", body: JSON.stringify({ mode }) }),
  model: (c: Conn) => call<{ model: string; auto_model: string | null }>(c, "/model"),
  decisionModels: (c: Conn) => call<string[]>(c, "/decision-models"),
  setModel: (c: Conn, model: string) =>
    call<{ model: string }>(c, "/model", { method: "PUT", body: JSON.stringify({ model }) }),
  compact: (c: Conn, id: string, focus: string) =>
    call<{ messages: number }>(c, `/sessions/${encodeURIComponent(id)}/compact`, json({ focus })),
  exportSession,
  turns: (c: Conn, id: string) => call<TurnInfo[]>(c, `/sessions/${encodeURIComponent(id)}/turns`),
  rewind: (
    c: Conn,
    id: string,
    body: { owner_session_id: string; started_event_id: string; conversation: boolean; code: boolean },
  ) => call<RewindResult>(c, `/sessions/${encodeURIComponent(id)}/rewind`, json(body)),
  tree: (c: Conn, id: string) => call<BranchTree>(c, `/sessions/${encodeURIComponent(id)}/tree`),
  diff: (c: Conn, id: string, other: string) =>
    call<BranchDiff>(c, `/sessions/${encodeURIComponent(id)}/diff?other=${encodeURIComponent(other)}`),
  merge: (c: Conn, id: string, other: string) =>
    call<{ note: string }>(c, `/sessions/${encodeURIComponent(id)}/merge`, json({ other })),
  filesStatus: (c: Conn, id: string) =>
    call<{ differs: boolean }>(c, `/sessions/${encodeURIComponent(id)}/files/status`),
  filesRestore: (c: Conn, id: string) =>
    call<FileMoves>(c, `/sessions/${encodeURIComponent(id)}/files/restore`, { method: "POST" }),
  makeReference: (c: Conn, id: string) =>
    call<{ reference: string }>(c, `/sessions/${encodeURIComponent(id)}/reference`, json({})),
  describeReference: (c: Conn, reference: string) =>
    call<{ text: string }>(c, "/references/describe", json({ reference })),
  openReference: (c: Conn, reference: string) => call<{ id: string }>(c, "/references/open", json({ reference })),
  changes: (c: Conn, id: string) =>
    call<{ files: ChangedFile[]; note: string }>(c, `/sessions/${encodeURIComponent(id)}/changes`),
  changeFile: (c: Conn, id: string, path: string) =>
    call<ChangedFileDetail>(c, `/sessions/${encodeURIComponent(id)}/changes/file?path=${encodeURIComponent(path)}`),
  usage: (c: Conn, id: string) => call<UsageInfo>(c, `/sessions/${encodeURIComponent(id)}/usage`),
  /** Pending memory suggestions; with a run id, that run's (the server waits for them). */
  memorySuggestions: (c: Conn, runId?: string) =>
    call<MemorySuggestion[]>(c, `/memories/suggestions${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`),
  keepMemory: (c: Conn, id: string, edit: { key?: string; value?: string } = {}) =>
    call<{ id: string; key: string; value: string }>(
      c,
      `/memories/suggestions/${encodeURIComponent(id)}/accept`,
      json(edit),
    ),
  rejectMemory: (c: Conn, id: string) =>
    call<void>(c, `/memories/suggestions/${encodeURIComponent(id)}/reject`, { method: "POST" }),
  memories: (c: Conn) => call<Memory[]>(c, "/memories"),
  editMemory: (c: Conn, key: string, edit: { key: string; value: string }) =>
    call<Memory>(c, `/memories/${encodeURIComponent(key)}`, { method: "PUT", body: JSON.stringify(edit) }),
  forgetMemory: (c: Conn, key: string) => call<void>(c, `/memories/${encodeURIComponent(key)}`, { method: "DELETE" }),
  run: (c: Conn, id: string) => call<RunInfo>(c, `/runs/${encodeURIComponent(id)}`),
  input: (c: Conn, id: string, text: string, images: { name: string; data: string }[] = []) =>
    call<{ accepted: boolean }>(c, `/runs/${encodeURIComponent(id)}/input`, json({ text, images })),
  withdraw: (c: Conn, id: string, text: string) =>
    call<{ withdrawn: boolean }>(c, `/runs/${encodeURIComponent(id)}/input/withdraw`, json({ text })),
  cancel: (c: Conn, id: string) =>
    call<{ runs: Record<string, string> }>(c, `/runs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  /** `answer` answers an ask_user question (with approve true). */
  decide: (c: Conn, runId: string, approvalId: string, approve: boolean, answer?: string) =>
    call<{ approved: boolean }>(
      c,
      `/runs/${encodeURIComponent(runId)}/approvals/${encodeURIComponent(approvalId)}`,
      json({ approve, answer }),
    ),
};

/** Parse a Server-Sent Events byte stream into events. Exported for tests. */
export function parseSse(buffer: string): { events: ApiEvent[]; rest: string } {
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events: ApiEvent[] = [];
  for (const block of blocks) {
    const data = block
      .split("\n")
      .filter((line) => line.startsWith("data: "))
      .map((line) => line.slice(6))
      .join("\n");
    if (!data) continue; // a keep-alive comment
    try {
      events.push(JSON.parse(data) as ApiEvent);
    } catch {
      // a malformed block is skipped rather than ending the stream
    }
  }
  return { events, rest };
}

/**
 * Stream one run's events from `after` (exclusive). Resolves when the server ends the stream
 * (the run finished) and rejects on a network error, so the caller can reconnect from the last
 * sequence it saw.
 */
export async function streamRun(
  conn: Conn,
  runId: string,
  after: number | null,
  onEvent: (event: ApiEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const headers: Record<string, string> = { Authorization: `Bearer ${conn.token}` };
  if (after !== null) headers["Last-Event-ID"] = String(after);
  const response = await fetch(`${conn.base}/runs/${encodeURIComponent(runId)}/events`, { headers, signal });
  if (!response.ok || !response.body) throw new ApiError(`Stream failed (${response.status})`, response.status);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSse(buffer);
    buffer = parsed.rest;
    parsed.events.forEach(onEvent);
  }
}
