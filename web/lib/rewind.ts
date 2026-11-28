import type { HistoryRow, TurnInfo } from "./api.ts";

// A skill's body is not chat: the server strips it from history rows (application.py), so here too.
const SKILL_BLOCK = /\n*<(skill-invocation|mcp-prompt) [\s\S]*?<\/\1>/g;
const norm = (s: string) => s.replace(SKILL_BLOCK, "").replace(/\s+/g, " ").trim();

/**
 * Which turn each user message in the chat rewinds to, by row index.
 *
 * A row its run wrote carries the turn's `started_event_id` when it is that turn's prompt, so it
 * maps exactly; a message queued into a working run has none and gets no rewind. Older lines
 * name no run: those are paired with the remaining turns by text, walking both backwards (they
 * line up from the end; compaction drops rows whose turns remain).
 */
export function rewindTargets(rows: HistoryRow[], turns: TurnInfo[]): Map<number, TurnInfo> {
  const found = new Map<number, TurnInfo>();
  const byId = new Map(turns.map((t) => [t.started_event_id, t]));
  const taken = new Set<string>();
  rows.forEach((row, i) => {
    const turn = row.kind === "user" && row.started_event_id ? byId.get(row.started_event_id) : undefined;
    if (turn) {
      found.set(i, turn);
      taken.add(turn.started_event_id);
    }
  });
  const left = turns.filter((t) => !taken.has(t.started_event_id));
  let next = left.length - 1;
  for (let i = rows.length - 1; i >= 0 && next >= 0; i -= 1) {
    const row = rows[i];
    if (row?.kind !== "user" || row.run_id) continue;
    const text = norm(row.text);
    if (!text) continue;
    for (let k = next; k >= 0; k -= 1) {
      if (norm(left[k]?.user_text ?? "") === text) {
        found.set(i, left[k] as TurnInfo);
        next = k - 1;
        break;
      }
    }
  }
  return found;
}
