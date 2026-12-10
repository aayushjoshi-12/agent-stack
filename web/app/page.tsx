"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AssistantBubble,
  FailureCard,
  MessageActions,
  ReasoningCard,
  SubagentCard,
  ToolCard,
  UserBubble,
} from "@/components/Cards";
import { ChangesPanel } from "@/components/ChangesPanel";
import { Composer } from "@/components/Composer";
import { Connect } from "@/components/Connect";
import { HistoryPanel, type HistoryTab } from "@/components/HistoryPanel";
import { Mark } from "@/components/Mark";
import { MemoriesPanel } from "@/components/MemoriesPanel";
import { MemorySuggestions } from "@/components/MemorySuggestions";
import { RewindMenu, type RewindMode } from "@/components/RewindMenu";
import { Sidebar } from "@/components/Sidebar";
import { type OpenSubagent, SubagentPanel } from "@/components/SubagentPanel";
import {
  ApiError,
  api,
  type ChangedFile,
  type Conn,
  type HistoryRow,
  type MemorySuggestion,
  type RewindResult,
  type SessionSummary,
  type SlashCommand,
  type TurnInfo,
  type UsageInfo,
} from "@/lib/api";
import type { Item, RunPhase } from "@/lib/events";
import { formatCost, formatTokens } from "@/lib/format";
import type { Attachment } from "@/lib/images";
import { rewindTargets } from "@/lib/rewind";
import { useLive } from "@/lib/useLive";

type Tool = Extract<Item, { kind: "tool" }>;

const STORE = "agent-stack:conn";

function loadConn(): Conn | null {
  try {
    const raw = sessionStorage.getItem(STORE);
    return raw ? (JSON.parse(raw) as Conn) : null;
  } catch {
    return null;
  }
}
function saveConn(conn: Conn | null) {
  try {
    if (conn) sessionStorage.setItem(STORE, JSON.stringify(conn));
    else sessionStorage.removeItem(STORE);
  } catch {
    // storage can be unavailable (private windows); the app works without it
  }
}

/** The subagent a stored `delegate` call ran: its summary names the run ("(run <id>)"). */
function delegatedRun(row: HistoryRow): OpenSubagent | null {
  if (row.text !== "delegate") return null;
  const runId = /\(run ([0-9a-f]{32})\)/.exec(row.result ?? "")?.[1];
  if (!runId) return null;
  const agent = typeof row.args?.agent_name === "string" ? row.args.agent_name : "subagent";
  return { runId, agent, task: typeof row.args?.task === "string" ? row.args.task : "" };
}

/** A stored tool call as a finished card. */
function historyTool(row: HistoryRow, index: number): Tool {
  return {
    kind: "tool",
    key: `h${index}`,
    runId: "",
    depth: 0,
    callId: `h${index}`,
    tool: row.text,
    args: row.args ?? {},
    output: row.result ?? "",
    truncated: false,
    // Stored rows carry no success flag; tools report failure as "Error: ..." text.
    status: row.result?.startsWith("Error") ? "failed" : "ok",
    error: null,
    approval: null,
    auto: null,
  };
}

export default function Page() {
  const [conn, setConn] = useState<Conn | null>(null);
  const [ready, setReady] = useState(false);
  const [connectError, setConnectError] = useState("");
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>([]);
  const [pendingUser, setPendingUser] = useState<{ text: string; images: string[]; names: string[] } | null>(null);
  // Messages queued into the working run (with their images' previews and names).
  const [queued, setQueued] = useState<{ text: string; images: string[]; names: string[] }[]>([]);
  const [error, setError] = useState("");
  const [stopping, setStopping] = useState(false);
  const [usage, setUsage] = useState<UsageInfo | null>(null);
  const [changes, setChanges] = useState<{ files: ChangedFile[]; note: string }>({ files: [], note: "" });
  const [panelOpen, setPanelOpen] = useState(false);
  const [subagent, setSubagent] = useState<OpenSubagent | null>(null);
  const [focusPath, setFocusPath] = useState<string | null>(null);
  const [drawer, setDrawer] = useState(false);
  const [forkable, setForkable] = useState<{ sessionId: string; eventId: string } | null>(null);
  const [historyTab, setHistoryTab] = useState<HistoryTab | null>(null);
  const [memoriesOpen, setMemoriesOpen] = useState(false);
  const [draft, setDraft] = useState<{ text: string; n: number } | null>(null);
  const [filesDiffer, setFilesDiffer] = useState(false);
  const [skills, setSkills] = useState<SlashCommand[]>([]);
  const [mode, setMode] = useState<string>("ask");
  // Auto mode's decision model and the ones it can switch to (decision:<provider>:<id> names).
  const [decider, setDecider] = useState<string | null>(null);
  const [deciders, setDeciders] = useState<string[]>([]);
  const [notice, setNotice] = useState("");
  const [memories, setMemories] = useState<MemorySuggestion[]>([]);
  /** The turns behind the chat (across forks), and the message whose rewind choices are open. */
  const [turns, setTurns] = useState<TurnInfo[]>([]);
  const [picking, setPicking] = useState<number | null>(null);
  const [rewinding, setRewinding] = useState(false);
  const draftCount = useRef(0);
  /** Put text in the composer (each call is a new draft, even with the same text). */
  const putDraft = (text: string) => {
    draftCount.current += 1;
    setDraft({ text, n: draftCount.current });
  };
  const lastEscape = useRef(0);
  const runBySession = useRef<Map<string, string>>(new Map());
  const activeRef = useRef<string | null>(null);
  activeRef.current = activeId;
  const scroller = useRef<HTMLDivElement>(null);

  const wanted = useRef<string | null>(null);
  useEffect(() => {
    wanted.current = new URLSearchParams(window.location.search).get("s"); // read before any sync
    setConn(loadConn());
    setReady(true);
  }, []);

  // The open conversation lives in the URL (?s=<id>), so a reload or a shared tab returns to it.
  useEffect(() => {
    if (!conn) return; // before connecting, leave the address alone
    const url = new URL(window.location.href);
    if (activeId) url.searchParams.set("s", activeId);
    else url.searchParams.delete("s");
    window.history.replaceState(null, "", url);
  }, [conn, activeId]);

  const fail = useCallback((e: unknown) => {
    if (e instanceof ApiError && e.status === 401) {
      saveConn(null);
      setConn(null);
      setConnectError("The token was rejected. Connect again.");
      return;
    }
    setError(e instanceof Error ? e.message : "Something went wrong.");
  }, []);

  const refreshSessions = useCallback(async () => {
    if (conn) setSessions(await api.sessions(conn));
  }, [conn]);

  const loadHistory = useCallback(
    async (id: string, live?: string) => {
      if (!conn) return;
      const detail = await api.session(conn, id);
      // A running run's lines are already written (P54) and its replayed events show them again,
      // all but the message that started it (no event carries that one), so keep only that row.
      const first = live ? detail.history.findIndex((row) => row.run_id === live) : -1;
      const rows = live
        ? detail.history.filter((row, i) => row.run_id !== live || (i === first && row.kind === "user"))
        : detail.history;
      if (activeRef.current === id) setHistory(rows);
    },
    [conn],
  );

  // The history's images (P44), fetched once each with the token and kept as object URLs.
  const [stored, setStored] = useState<Record<string, string>>({});
  const requested = useRef(new Set<string>());
  useEffect(() => {
    if (!conn || !activeId) return;
    for (const name of history.flatMap((row) => row.images ?? [])) {
      if (requested.current.has(name)) continue;
      requested.current.add(name);
      void api
        .image(conn, activeId, name)
        .then((url) => setStored((now) => ({ ...now, [name]: url })))
        .catch(() => requested.current.delete(name));
    }
  }, [conn, activeId, history]);

  const live = useLive(
    conn,
    (phase: RunPhase, completedEventId: string | null) => {
      const id = activeRef.current;
      setStopping(false);
      setPendingUser(null);
      if (unreadRef.current.length) {
        // A stopped run never read them: hand them back to edit or resend.
        putDraft(unreadRef.current.map((q) => q.text).join("\n\n"));
      }
      setQueued([]);
      const finishedRun = id ? runBySession.current.get(id) : undefined;
      if (finishedRun && phase === "completed") offerMemories(finishedRun);
      if (id) runBySession.current.delete(id);
      if (id && phase === "completed" && completedEventId) setForkable({ sessionId: id, eventId: completedEventId });
      void (async () => {
        try {
          if (id) await loadHistory(id);
          await refreshSessions();
        } catch (e) {
          fail(e);
        } finally {
          live.detach();
        }
      })();
    },
    fail,
  );
  const running = live.state.phase === "running";

  // The cost follows the conversation: refetched when it is opened, whenever a model call lands,
  // and when a run ends. The server sums the durable log, so subagent spend is included.
  const usageTick = live.state.usageTick;
  useEffect(() => {
    if (!conn || !activeId) {
      setUsage(null);
      return;
    }
    let current = true;
    api
      .usage(conn, activeId)
      .then((u) => current && setUsage(u))
      .catch(() => current && setUsage(null)); // cost is informational: never block the chat
    return () => {
      current = false;
    };
  }, [conn, activeId, usageTick, running]);

  // The files the agent changed: refetched when a conversation opens, whenever a write/edit
  // tool finishes, and when a run ends.
  const changeTick = live.state.changeTick;
  useEffect(() => {
    if (!conn || !activeId) {
      setChanges({ files: [], note: "" });
      return;
    }
    let current = true;
    api
      .changes(conn, activeId)
      .then((r) => current && setChanges(r))
      .catch(() => current && setChanges({ files: [], note: "" })); // informational: never block the chat
    return () => {
      current = false;
    };
  }, [conn, activeId, changeTick, running]);

  // Which chat messages can be rewound to: refetched whenever the history reloads at rest.
  useEffect(() => {
    setPicking(null);
    if (!conn || !activeId || running) {
      setTurns([]);
      return;
    }
    let current = true;
    api
      .turns(conn, activeId)
      .then((t) => current && setTurns(t.filter((x) => x.user_text)))
      .catch(() => current && setTurns([])); // the History panel still offers rewind
    return () => {
      current = false;
    };
  }, [conn, activeId, running, history]);
  const targets = useMemo(() => rewindTargets(history, turns), [history, turns]);
  const rewindRows = useMemo(() => [...targets.keys()].sort((a, b) => a - b), [targets]);

  // Esc Esc: clear what is typed, or open the rewind picker (the terminal UI's habit).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || historyTab || running || !activeRef.current) return;
      if (picking !== null) {
        setPicking(null);
        return;
      }
      const now = Date.now();
      const double = now - lastEscape.current < 800;
      lastEscape.current = double ? 0 : now;
      if (!double) return;
      const box = document.getElementById("composer") as HTMLTextAreaElement | null;
      if (box?.value.trim()) {
        putDraft("");
      } else if (rewindRows.length) {
        setPicking(rewindRows[rewindRows.length - 1] ?? null); // at the latest turn, as in the terminal
      } else {
        setHistoryTab("rewind");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [historyTab, running, picking, rewindRows]);

  // The folder may hold another conversation's files (after a rewind or switching chats).
  useEffect(() => {
    if (!conn || !activeId || running) {
      setFilesDiffer(false);
      return;
    }
    let current = true;
    api
      .filesStatus(conn, activeId)
      .then((r) => current && setFilesDiffer(r.differs))
      .catch(() => current && setFilesDiffer(false)); // informational
    return () => {
      current = false;
    };
  }, [conn, activeId, running, changeTick]);

  // The skills a user can type as /name, and the approval mode (ask you, or auto).
  useEffect(() => {
    if (!conn) return;
    api
      .commands(conn)
      .then(setSkills)
      .catch(() => setSkills([]));
    api
      .approvalMode(conn)
      .then((r) => setMode(r.mode))
      .catch(() => undefined);
    api
      .model(conn)
      .then((r) => setDecider(r.auto_model))
      .catch(() => undefined);
    api
      .decisionModels(conn)
      .then(setDeciders)
      .catch(() => setDeciders([]));
    api
      .memorySuggestions(conn)
      .then(setMemories)
      .catch(() => setMemories([]));
  }, [conn]);

  // Memory suggestions (P53): a finished run's arrive a moment after it ends; merged by id.
  const offerMemories = useCallback(
    (runId: string) => {
      if (!conn) return;
      void api
        .memorySuggestions(conn, runId)
        .then((rows) => setMemories((now) => [...now, ...rows.filter((r) => !now.some((m) => m.id === r.id))]))
        .catch(() => undefined); // a nicety: never block the chat
    },
    [conn],
  );
  const keepMemory = async (item: MemorySuggestion, edit?: { key: string; value: string }) => {
    if (!conn) return;
    try {
      const kept = await api.keepMemory(conn, item.id, edit);
      setMemories((now) => now.filter((m) => m.id !== item.id));
      setNotice(`Remembered: ${kept.key}: ${kept.value}`);
    } catch (e) {
      fail(e);
    }
  };
  const rejectMemory = async (item: MemorySuggestion) => {
    if (!conn) return;
    try {
      await api.rejectMemory(conn, item.id);
      setMemories((now) => now.filter((m) => m.id !== item.id));
    } catch (e) {
      fail(e);
    }
  };

  const toggleMode = useCallback(async () => {
    if (!conn) return;
    try {
      const next = await api.setApprovalMode(conn, mode === "auto" ? "ask" : "auto");
      setMode(next.mode);
      setNotice(
        next.mode === "auto"
          ? "Auto mode: a classifier decides what is safe; you are asked only when it is unsure."
          : "Ask mode: you approve every gated action.",
      );
    } catch (e) {
      fail(e);
    }
  }, [conn, mode, fail]);

  const builtins: SlashCommand[] = useMemo(
    () => [
      { name: "new", description: "start a new conversation", kind: "builtin" },
      { name: "rewind", description: "go back to an earlier message", kind: "builtin", idle: true },
      { name: "branches", description: "draw this conversation's branches", kind: "builtin" },
      { name: "share", description: "name this point so another chat can open it", kind: "builtin" },
      { name: "mode", description: "approval mode: /mode auto or /mode ask", kind: "builtin" },
      {
        name: "model",
        description: "show or switch the model: /model provider:name, or auto mode's: /model decision:openrouter:name",
        kind: "builtin",
      },
      {
        name: "compact",
        description: "summarise the conversation to free context: /compact [focus]",
        kind: "builtin",
        idle: true,
      },
      { name: "export", description: "download this conversation: /export [md|json]", kind: "builtin" },
    ],
    [],
  );

  const restored = useRef(false);
  useEffect(() => {
    if (!conn) return;
    void refreshSessions().catch(fail);
    if (restored.current) return;
    restored.current = true;
    if (wanted.current) void openSession(wanted.current);
  }, [conn]);

  const openSession = useCallback(
    async (id: string) => {
      if (!conn) return;
      setDrawer(false);
      setError("");
      live.detach();
      setSubagent(null);
      setPendingUser(null);
      setStopping(false);
      setActiveId(id);
      activeRef.current = id;
      try {
        const run = runBySession.current.get(id);
        await loadHistory(id, run);
        if (run) live.follow(run); // a run that kept going while we looked elsewhere
      } catch (e) {
        fail(e);
      }
    },
    [conn, live, loadHistory, fail],
  );

  const newConversation = useCallback(() => {
    live.detach();
    setSubagent(null);
    setActiveId(null);
    activeRef.current = null;
    setHistory([]);
    setPendingUser(null);
    setForkable(null);
    setDrawer(false);
  }, [live]);

  const send = useCallback(
    async (text: string, images: Attachment[] = []) => {
      if (!conn) return;
      setError("");
      const working = activeRef.current ? runBySession.current.get(activeRef.current) : undefined;
      if (running && working) {
        try {
          const { accepted } = await api.input(
            conn,
            working,
            text,
            images.map(({ name, data }) => ({ name, data })),
          );
          const shown = { text, images: images.map((i) => i.url), names: images.map((i) => i.name) };
          if (accepted) setQueued((q) => [...q, shown]);
          else {
            putDraft(text);
            setNotice("The run had just finished; your message is back in the box to send.");
          }
        } catch (e) {
          fail(e);
        }
        return;
      }
      try {
        let id = activeRef.current;
        if (!id) {
          id = (await api.newSession(conn)).id;
          setActiveId(id);
          activeRef.current = id;
          setHistory([]);
        }
        setForkable(null);
        setPendingUser({ text, images: images.map((i) => i.url), names: images.map((i) => i.name) });
        const { run_id } = await api.send(
          conn,
          id,
          text,
          images.map(({ name, data }) => ({ name, data })),
        );
        runBySession.current.set(id, run_id);
        live.follow(run_id);
        void refreshSessions().catch(() => undefined);
      } catch (e) {
        setPendingUser(null);
        fail(e);
      }
    },
    [conn, live, running, refreshSessions, fail],
  );

  // Queued messages the model has read now show in the timeline; the rest stay "queued".
  const unread = useMemo(() => {
    const left = queued.slice();
    for (const item of live.state.items) {
      const at = item.kind === "user" ? left.findIndex((q) => q.text === item.text) : -1;
      if (at >= 0) left.splice(at, 1);
    }
    return left;
  }, [queued, live.state.items]);
  const unreadRef = useRef(unread);

  // Take a queued message back before the model reads it: into the composer to edit, or gone.
  const withdraw = useCallback(
    async (text: string, edit: boolean) => {
      const working = activeRef.current ? runBySession.current.get(activeRef.current) : undefined;
      if (!conn || !working) return;
      try {
        const { withdrawn } = await api.withdraw(conn, working, text);
        if (!withdrawn) {
          setNotice("The agent has already read that message.");
          return;
        }
        setQueued((q) => {
          const at = q.map((m) => m.text).lastIndexOf(text);
          return at < 0 ? q : [...q.slice(0, at), ...q.slice(at + 1)];
        });
        if (edit) {
          putDraft(text);
        }
      } catch (e) {
        fail(e);
      }
    },
    [conn, fail],
  );
  useEffect(() => {
    unreadRef.current = unread;
  }, [unread]);

  const onRewound = useCallback(
    (result: RewindResult) => {
      setHistoryTab(null);
      const moved = result.files.moved.length;
      const left = result.files.conflicts;
      setNotice(
        `Rewound.${moved ? ` ${moved} file${moved === 1 ? "" : "s"} restored.` : ""}` +
          (left.length ? ` Left alone (changed since): ${left.join(", ")}.` : ""),
      );
      void (async () => {
        try {
          await refreshSessions();
          if (result.session_id !== activeRef.current) await openSession(result.session_id);
          else await loadHistory(result.session_id);
          putDraft(result.prompt); // the message, to edit and resend
        } catch (e) {
          fail(e);
        }
      })();
    },
    [refreshSessions, loadHistory, fail],
  );

  const rewindTo = useCallback(
    async (turn: TurnInfo, mode: RewindMode) => {
      if (!conn || !activeId) return;
      setRewinding(true);
      try {
        const result = await api.rewind(conn, activeId, {
          owner_session_id: turn.owner_session_id,
          started_event_id: turn.started_event_id,
          conversation: mode.conversation,
          code: mode.code,
        });
        setPicking(null);
        onRewound(result);
      } catch (e) {
        fail(e);
      } finally {
        setRewinding(false);
      }
    },
    [conn, activeId, onRewound, fail],
  );

  const stop = useCallback(async () => {
    const run = live.rootRun.current;
    if (!conn || !run || stopping) return;
    setStopping(true);
    try {
      await api.cancel(conn, run);
    } catch (e) {
      setStopping(false);
      fail(e);
    }
  }, [conn, live.rootRun, stopping, fail]);

  const decide = useCallback(
    async (tool: Tool, approve: boolean, answer?: string) => {
      if (!conn || !tool.approval) return;
      try {
        await api.decide(conn, tool.runId, tool.approval.id, approve, answer);
      } catch (e) {
        fail(e);
      }
    },
    [conn, fail],
  );

  const pendingApproval = useMemo(
    () => live.state.items.find((i): i is Tool => i.kind === "tool" && i.approval?.state === "pending") ?? null,
    [live.state.items],
  );

  // A subagent's call waiting for approval is in its panel, so open that panel.
  const waitingChild = pendingApproval && pendingApproval.depth > 0 ? pendingApproval.runId : null;
  useEffect(() => {
    if (!waitingChild) return;
    const card = live.state.items.find((i) => i.kind === "subagent" && i.runId === waitingChild);
    setPanelOpen(false);
    setSubagent((now) =>
      now?.runId === waitingChild
        ? now
        : {
            runId: waitingChild,
            agent: card?.kind === "subagent" ? card.agent : "subagent",
            task: card?.kind === "subagent" ? card.task : "",
          },
    );
  }, [waitingChild]);

  useEffect(() => {
    if (!pendingApproval) return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "TEXTAREA" || target.tagName === "INPUT")) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (pendingApproval.tool === "ask_user") {
        // a question: its option numbers answer it (y and n are not answers)
        const options = Array.isArray(pendingApproval.args.options) ? pendingApproval.args.options : [];
        const n = Number(e.key);
        if (n >= 1 && n <= Math.min(9, options.length)) void decide(pendingApproval, true, String(options[n - 1]));
        return;
      }
      if (e.key === "y") void decide(pendingApproval, true);
      if (e.key === "n") void decide(pendingApproval, false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pendingApproval, decide]);

  // Keep the newest content in view, unless the reader scrolled up to look at something.
  // Whether they did is read on scroll, before new content lands: measured after it, one big
  // chunk (a whole reply on a phone) looks like scrolling up and the view stays put.
  const atBottom = useRef(true);
  useEffect(() => {
    const el = scroller.current;
    if (atBottom.current && el) el.scrollTo({ top: el.scrollHeight });
  }, [live.state.items, history, pendingUser]);

  if (!ready) return null;
  if (!conn) {
    return (
      <Connect
        initialError={connectError}
        onConnected={(c) => {
          saveConn(c);
          setConnectError("");
          setConn(c);
        }}
      />
    );
  }

  const openFile = (path: string) => {
    setFocusPath(path);
    setSubagent(null);
    setPanelOpen(true);
  };
  const openSubagent = (next: OpenSubagent) => {
    setPanelOpen(false);
    setSubagent(next);
  };
  const sidePanel = (panelOpen && activeId !== null) || subagent !== null;

  const activeTitle = sessions.find((s) => s.id === activeId)?.title ?? "New conversation";
  const lastAssistant = (() => {
    for (let i = history.length - 1; i >= 0; i -= 1) if (history[i]?.kind === "assistant") return i;
    return -1;
  })();

  return (
    <div
      className={`grid h-full grid-cols-1 ${sidePanel ? "md:grid-cols-[300px_minmax(0,1fr)_minmax(380px,520px)]" : "md:grid-cols-[300px_minmax(0,1fr)]"}`}
    >
      <div
        className={`${drawer ? "fixed inset-0 z-20 w-[300px] max-w-[85vw]" : "hidden"} min-h-0 md:static md:block md:w-auto`}
      >
        <Sidebar
          sessions={sessions}
          activeId={activeId}
          busyIds={new Set(runBySession.current.keys())}
          onSelect={(id) => void openSession(id)}
          onNew={newConversation}
          onRename={(id, title) => void api.rename(conn, id, title).then(refreshSessions).catch(fail)}
          onDelete={(id) =>
            void api
              .remove(conn, id)
              .then(() => {
                if (id === activeId) newConversation();
                return refreshSessions();
              })
              .catch(fail)
          }
          onMemories={() => setMemoriesOpen(true)}
          onDisconnect={() => {
            live.detach();
            saveConn(null);
            setConn(null);
          }}
        />
      </div>
      {drawer && (
        <button
          type="button"
          className="fixed inset-0 z-10 bg-ink/40 md:hidden"
          aria-label="Close menu"
          onClick={() => setDrawer(false)}
        />
      )}

      <main id="conversation" tabIndex={-1} className="flex h-full min-h-0 min-w-0 flex-col outline-none">
        <header className="flex items-center gap-3 border-b-2 border-line bg-surface px-4 py-3">
          <button
            type="button"
            className="btn md:hidden"
            onClick={() => setDrawer(true)}
            aria-label="Open conversations"
          >
            ☰
          </button>
          <Mark kind={running ? "running" : live.state.phase === "failed" ? "failed" : "idle"} />
          <h2 className="min-w-0 flex-1 truncate text-lg font-bold">{activeTitle}</h2>
          {changes.files.length > 0 && (
            <button
              type="button"
              className={`btn ${panelOpen ? "btn-yellow" : ""}`}
              onClick={() => setPanelOpen((v) => !v)}
              aria-pressed={panelOpen}
              aria-label={`Files changed: ${changes.files.length}`}
            >
              Files <span className="code tabular-nums">{changes.files.length}</span>
            </button>
          )}
          <button
            type="button"
            className={`btn ${mode === "auto" ? "btn-yellow" : ""}`}
            onClick={() => void toggleMode()}
            aria-pressed={mode === "auto"}
            title="Who approves tool calls: you (ask), or a classifier that asks you when unsure (auto)"
          >
            {mode === "auto" ? "Auto mode" : "Ask mode"}
          </button>
          {mode === "auto" && decider?.startsWith("decision:") && (
            <select
              className="btn hidden max-w-48 truncate md:block"
              value={decider}
              aria-label="Auto mode's decision model"
              title="The decision model auto mode asks when the rules cannot settle a call"
              onChange={(e) => {
                if (!conn) return;
                void api
                  .setModel(conn, e.target.value)
                  .then((r) => {
                    setDecider(r.model);
                    setNotice(`Auto mode decides with ${r.model}.`);
                  })
                  .catch(fail);
              }}
            >
              {(deciders.includes(decider) ? deciders : [decider, ...deciders]).map((d) => (
                <option key={d} value={d}>
                  {d.replace(/^decision:openrouter:/, "")}
                </option>
              ))}
            </select>
          )}
          {activeId && !running && (
            <button
              type="button"
              className="btn"
              onClick={() => setHistoryTab("rewind")}
              aria-label="History: rewind, branches, share"
            >
              History
            </button>
          )}
          {usage && usage.calls > 0 && <CostChip usage={usage} />}
          <span className="code text-soft" aria-live="polite">
            {stopping
              ? "stopping…"
              : running
                ? pendingApproval
                  ? "waiting for you"
                  : "running"
                : live.state.phase === "cancelled"
                  ? "stopped"
                  : ""}
          </span>
          <ThemeToggle />
        </header>

        {usage && usage.calls > 0 && (
          <div className="border-b-2 border-line bg-sunk px-4 py-1 sm:hidden">
            <CostChip usage={usage} always />
          </div>
        )}

        {filesDiffer && activeId && (
          <div
            role="status"
            className="flex items-center gap-3 border-b-2 border-line bg-yellow px-4 py-2 font-bold text-on-yellow"
          >
            <span className="flex-1">The files in the folder match another conversation.</span>
            <button
              type="button"
              className="btn"
              onClick={() =>
                void api
                  .filesRestore(conn, activeId)
                  .then((r) => {
                    setNotice(
                      `${r.moved.length} file${r.moved.length === 1 ? "" : "s"} restored.${r.conflicts.length ? ` Left alone (changed since): ${r.conflicts.join(", ")}.` : ""}`,
                    );
                    setFilesDiffer(r.conflicts.length > 0);
                  })
                  .catch(fail)
              }
            >
              Put this conversation&apos;s files in the folder
            </button>
          </div>
        )}

        {notice && (
          <div role="status" className="flex items-center gap-3 border-b-2 border-line bg-sunk px-4 py-2">
            <span className="flex-1">{notice}</span>
            <button type="button" className="underline" onClick={() => setNotice("")}>
              dismiss
            </button>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="flex items-center gap-3 border-b-2 border-line bg-red px-4 py-2 font-bold text-on-accent"
          >
            <span className="flex-1">{error}</span>
            <button type="button" className="underline" onClick={() => setError("")}>
              dismiss
            </button>
          </div>
        )}

        <div
          ref={scroller}
          onScroll={(e) => {
            const el = e.currentTarget;
            atBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 160;
          }}
          className="contain min-h-0 flex-1 overflow-y-auto px-4 py-6"
          role="log"
          aria-label="Conversation"
        >
          <div className="mx-auto max-w-3xl space-y-4">
            {history.length === 0 && !pendingUser && live.state.items.length === 0 && <EmptyState />}
            {history.map((row, i) => {
              const turn = running ? undefined : targets.get(i);
              const shown = (row.images ?? [])
                .map((name, k) => ({ src: stored[name] ?? "", name: row.image_names?.[k] ?? name }))
                .filter((image) => image.src);
              return row.kind === "user" ? (
                <div key={`h${i}`}>
                  <UserBubble
                    text={row.text}
                    images={shown.map((image) => image.src)}
                    names={shown.map((image) => image.name)}
                    onRewind={turn && (() => setPicking(picking === i ? null : i))}
                    rewinding={picking === i}
                  />
                  {turn && picking === i && (
                    <RewindMenu
                      turn={turn}
                      busy={rewinding}
                      onPick={(m) => void rewindTo(turn, m)}
                      onMove={(step) => {
                        const at = rewindRows.indexOf(i) + step;
                        if (at >= 0 && at < rewindRows.length) setPicking(rewindRows[at] ?? null);
                      }}
                      onClose={() => {
                        setPicking(null);
                        document.getElementById("composer")?.focus();
                      }}
                    />
                  )}
                </div>
              ) : row.kind === "compaction" ? (
                <details key={`h${i}`} className="code text-soft">
                  <summary>↺ context compacted: earlier messages were summarised</summary>
                  <p className="whitespace-pre-wrap">{row.text}</p>
                </details>
              ) : row.kind === "merge" ? (
                <details key={`h${i}`} className="code text-soft">
                  <summary>⑂ merged another branch's work as a note</summary>
                  <p className="whitespace-pre-wrap">{row.text}</p>
                </details>
              ) : row.kind === "assistant" ? (
                <div key={`h${i}`} className="space-y-2">
                  <AssistantBubble text={row.text} />
                  <MessageActions
                    text={row.text}
                    onFork={
                      i === lastAssistant && forkable?.sessionId === activeId
                        ? () =>
                            void api
                              .branch(conn, forkable.sessionId, forkable.eventId)
                              .then(async ({ id }) => {
                                await refreshSessions();
                                await openSession(id);
                              })
                              .catch(fail)
                        : undefined
                    }
                  />
                </div>
              ) : (
                <div key={`h${i}`} className="space-y-2">
                  <ToolCard tool={historyTool(row, i)} onOpenFile={openFile} />
                  {delegatedRun(row) && (
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => {
                        const run = delegatedRun(row);
                        if (run) openSubagent(run);
                      }}
                    >
                      Open what the subagent did
                    </button>
                  )}
                </div>
              );
            })}
            {pendingUser && (
              <UserBubble text={pendingUser.text} images={pendingUser.images} names={pendingUser.names} />
            )}
            {live.state.items.map((item) => {
              // a subagent's own work shows in its panel, not in the conversation
              if (item.depth > 0) return null;
              switch (item.kind) {
                case "tool":
                  return (
                    <ToolCard
                      key={item.key}
                      tool={item}
                      onDecide={(t, a, answer) => void decide(t, a, answer)}
                      onOpenFile={openFile}
                    />
                  );
                case "assistant":
                  return (
                    <AssistantBubble key={item.key} text={item.text} depth={item.depth} streaming={item.streaming} />
                  );
                case "reasoning":
                  return <ReasoningCard key={item.key} item={item} />;
                case "subagent":
                  return (
                    <SubagentCard
                      key={item.key}
                      item={item}
                      onOpen={() => openSubagent({ runId: item.runId, agent: item.agent, task: item.task })}
                    />
                  );
                case "failure":
                  return <FailureCard key={item.key} text={item.text} />;
                case "notice":
                  return (
                    <p key={item.key} className="code text-soft">
                      ↺ {item.text}
                    </p>
                  );
                case "user":
                  return (
                    <UserBubble
                      key={item.key}
                      text={[item.text, ...(item.images ?? []).map((n) => `[image: ${n}]`)].filter(Boolean).join("\n")}
                    />
                  );
                default:
                  return null;
              }
            })}
            {unread.map(({ text, images, names }, i) => (
              <UserBubble
                key={`q${i}`}
                text={text}
                images={images}
                names={names}
                queued
                onEdit={() => void withdraw(text, true)}
                onCancel={() => void withdraw(text, false)}
              />
            ))}
            {live.state.phase === "cancelled" && (
              <p className="code text-soft">■ stopped. Nothing is running and no further calls will be made.</p>
            )}
          </div>
        </div>

        <div className="border-t-2 border-line bg-paper px-4 pt-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
          <div className="mx-auto max-w-3xl">
            <MemorySuggestions items={memories} onKeep={keepMemory} onReject={rejectMemory} />
            <Composer
              running={running}
              stopping={stopping}
              draft={draft}
              commands={[...builtins, ...skills.filter((s) => !builtins.some((b) => b.name === s.name))]}
              onCommand={(name, argument) => {
                if (name === "new") newConversation();
                else if (name === "rewind" && activeId) setHistoryTab("rewind");
                else if (name === "branches" && activeId) setHistoryTab("branches");
                else if (name === "share" && activeId) setHistoryTab("share");
                else if (name === "mode") {
                  if (argument === "auto" || argument === "ask") {
                    void api
                      .setApprovalMode(conn, argument)
                      .then((r) => setMode(r.mode))
                      .catch(fail);
                  } else void toggleMode();
                } else if (name === "model") {
                  if (argument) {
                    void api
                      .setModel(conn, argument)
                      .then((r) => {
                        if (r.model.startsWith("decision:")) {
                          setDecider(r.model);
                          setNotice(`Auto mode decides with ${r.model}.`);
                        } else setNotice(`Model: ${r.model} (from the next message on).`);
                      })
                      .catch(fail);
                  } else {
                    void api
                      .model(conn)
                      .then((r) =>
                        setNotice(
                          `Model: ${r.model}. Auto mode: ${r.auto_model ?? "rules only"}. ` +
                            "Switch: /model provider:name or /model decision:openrouter:name",
                        ),
                      )
                      .catch(fail);
                  }
                } else if (name === "compact" && activeId) {
                  setNotice("Compacting the conversation…");
                  void api
                    .compact(conn, activeId, argument)
                    .then((r) =>
                      setNotice(
                        r.messages
                          ? `Compacted ${r.messages} messages into a summary; the next message starts from it.`
                          : "Nothing new to compact.",
                      ),
                    )
                    .catch(fail);
                } else if (name === "export" && activeId) {
                  void api
                    .exportSession(conn, activeId, argument.trim().toLowerCase() === "json" ? "json" : "md")
                    .then(({ name: file, blob }) => {
                      const link = document.createElement("a");
                      link.href = URL.createObjectURL(blob);
                      link.download = file;
                      link.click();
                      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
                      setNotice(`Downloaded ${file}`);
                    })
                    .catch(fail);
                } else setNotice("Open a conversation first.");
              }}
              onSend={(t, attached) => void send(t, attached)}
              onNotice={setNotice}
              onStop={() => void stop()}
            />
          </div>
        </div>
      </main>

      {historyTab && activeId && (
        <HistoryPanel
          conn={conn}
          sessionId={activeId}
          initialTab={historyTab}
          onClose={() => setHistoryTab(null)}
          onRewound={onRewound}
          onOpened={(id) => {
            setHistoryTab(null);
            setNotice(
              "Opened a new conversation from that point. If its files are not in the folder yet, use the banner above.",
            );
            void refreshSessions()
              .then(() => openSession(id))
              .catch(fail);
          }}
          onMerged={(other) => {
            setHistoryTab(null);
            setNotice(`Merged the work of ${other} as a note. Its files were not moved.`);
            void openSession(activeId).catch(fail);
          }}
          onError={fail}
        />
      )}

      {memoriesOpen && <MemoriesPanel conn={conn} onClose={() => setMemoriesOpen(false)} onError={fail} />}

      {subagent && (
        <div className="fixed inset-0 z-30 min-h-0 md:static md:z-auto">
          <SubagentPanel
            conn={conn}
            open={subagent}
            onOpen={setSubagent}
            onDecide={(t, a, answer) => void decide(t, a, answer)}
            onClose={() => setSubagent(null)}
            onError={fail}
          />
        </div>
      )}

      {panelOpen && activeId && !subagent && (
        <div className="fixed inset-0 z-30 min-h-0 md:static md:z-auto">
          <ChangesPanel
            conn={conn}
            sessionId={activeId}
            files={changes.files}
            note={changes.note}
            focusPath={focusPath}
            refreshKey={changeTick + (running ? 0 : 1)}
            onClose={() => setPanelOpen(false)}
          />
        </div>
      )}
    </div>
  );
}

function CostChip({ usage, always = false }: { usage: UsageInfo; always?: boolean }) {
  const unpriced = usage.calls - usage.priced_calls;
  const cost = usage.priced_calls > 0 ? formatCost(usage.cost_usd) : "cost n/a";
  const over = usage.budget_usd !== null && usage.cost_usd >= usage.budget_usd;
  const detail =
    `${usage.calls} model calls · ${usage.input_tokens.toLocaleString()} tokens in` +
    (usage.cache_read_tokens ? ` (${usage.cache_read_tokens.toLocaleString()} cached)` : "") +
    (usage.cache_write_tokens ? ` (${usage.cache_write_tokens.toLocaleString()} written to cache)` : "") +
    ` · ${usage.output_tokens.toLocaleString()} out` +
    (usage.reasoning_tokens ? ` (${usage.reasoning_tokens.toLocaleString()} reasoning)` : "") +
    (unpriced > 0 ? ` · ${unpriced} unpriced` : "") +
    (usage.models_summary ? ` · ${usage.models_summary}` : "") +
    (usage.budget_usd !== null ? ` · budget ${formatCost(usage.budget_usd)}` : "");
  return (
    <span
      className={`code border-2 border-line px-2 py-0.5 tabular-nums ${always ? "inline-block" : "hidden sm:inline"} ${over ? "bg-red text-on-accent" : "bg-sunk"}`}
      title={detail}
      role="img"
      aria-label={`Conversation cost: ${detail}`}
    >
      {cost}
      {unpriced > 0 && usage.priced_calls > 0 ? "+" : ""} · {formatTokens(usage.input_tokens + usage.output_tokens)} tok
      {usage.cache_read_tokens ? ` (${formatTokens(usage.cache_read_tokens)} cached)` : ""}
      {usage.budget_usd !== null ? ` / ${formatCost(usage.budget_usd)}` : ""}
    </span>
  );
}

function EmptyState() {
  return (
    <div className="box mx-auto mt-10 max-w-md space-y-3 p-6">
      <h3 className="text-balance text-2xl font-bold tracking-tight">What should it do?</h3>
      <p className="text-soft">
        Every tool call shows up here as it happens. Risky ones (shell commands, file writes) wait for you to approve.
        The red <b>Stop</b> button cancels the run and any subagent it started, so nothing keeps spending.
      </p>
    </div>
  );
}

function ThemeToggle() {
  const [theme, setTheme] = useState<"system" | "light" | "dark">("system");
  useEffect(() => {
    try {
      const saved = localStorage.getItem("agent-stack:theme");
      if (saved === "light" || saved === "dark") setTheme(saved);
    } catch {
      // ignore: the system theme is used
    }
  }, []);
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    try {
      if (theme === "system") localStorage.removeItem("agent-stack:theme");
      else localStorage.setItem("agent-stack:theme", theme);
    } catch {
      // ignore
    }
  }, [theme]);
  const next = theme === "system" ? "light" : theme === "light" ? "dark" : "system";
  return (
    <button
      type="button"
      className="btn btn-ghost"
      onClick={() => setTheme(next)}
      aria-label={`Theme: ${theme}. Switch to ${next}.`}
    >
      {theme === "dark" ? "☾" : theme === "light" ? "☀" : "◐"}
    </button>
  );
}
