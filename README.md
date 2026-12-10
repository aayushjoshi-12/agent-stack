# agent-stack

A personal agent that runs on your own machine: it reads and edits files, runs commands, searches
the web, remembers things across conversations and hands work to subagents. One runtime serves a
terminal UI, a web app and a Telegram bot, and a conversation started in one continues in the
others.

It is built from first principles on LangChain primitives (`init_chat_model`, `BaseChatModel`,
`BaseTool`, LangChain messages), small enough to read end to end: one explicit model/tool loop,
one composition root (`app/bootstrap.py`), and files on disk for every conversation.

![Every moving part, as wired in app/bootstrap.py](docs/diagrams/01-moving-parts.svg)

## Quick start

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), and an
[OpenRouter](https://openrouter.ai/) key. Node 20+ is only needed for the web UI.

```bash
git clone https://github.com/aayushjoshi-12/agent-stack && cd agent-stack
make install                  # uv sync, and npm ci in web/
cp .env.example .env          # then set OPENROUTER_API_KEY
make install-tool             # puts `agent-stack` on your PATH
cd ~/some/project && agent-stack
```

The default model is the free `openrouter:nvidia/nemotron-3-ultra-550b-a55b:free`, for side work
(titles, summaries) too, so nothing is charged unless you choose a paid model with
`AGENT_STACK_MODEL` (any `provider:model` that `init_chat_model` accepts). Free models are
rate-limited, and their providers may log prompts. `.env.example` lists every setting.

## Where you can use it

- **Terminal UI** (`agent-stack`): tabs, live tool cards, approvals, diffs of every change,
  rewind, themes (`ctrl+t`). It works in the folder you start it in.
- **Web** and **Telegram** (`agent-stack serve`): one process runs the web app (API and UI on one
  port) and the bot. They work in `~/.agent-stack/workspace` unless `AGENT_STACK_WORKSPACE` names
  a folder. `make service` starts it at login or boot (systemd, launchd, Termux; Windows through
  `agent-stack service install`). [docs/DEPLOY.md](docs/DEPLOY.md) covers hosts and Tailscale.
- **Line REPL and headless** (`agent-stack chat`, `agent-stack run <prompt>`).

Conversations live in `~/.agent-stack` (`AGENT_STACK_HOME`), shared by every folder and gateway.
A chat started in the TUI shows up in the web app and in Telegram; when it continues in another
folder, the agent is told where its earlier files are.

## Safety

The agent runs commands on your machine. Read this before you give it a folder you care about.

- Writes, edits, shell commands, fetches and monitors ask for approval
  (`AGENT_STACK_APPROVAL_TOOLS`). In **auto mode** (the default) rules settle the clear cases,
  then a decision model judges the rest from your request and the call alone (Jev by default;
  any of OpenRouter's, switched with `/model decision:openrouter:<id>` or the web's picker); an
  allow runs when it is over 50% sure, a deny when 70% sure, and everything else asks you.
- Anything outside the workspace folder asks first (`AGENT_STACK_EXTERNAL_ACCESS`).
- Text from files, web pages and tools is treated as data; the system prompt says so, and the
  classifier never sees it.
- This is a guard against accidents and prompt injection, **not a sandbox**. `agent-stack run
  --yes` approves everything: use it only in a container. On a server, run it under an account
  that holds nothing you would not hand the agent.
- The web app needs `AGENT_STACK_WEB_TOKEN`; the bot answers only `AGENT_STACK_TELEGRAM_USERS`, in
  private chats.

## Commands

```bash
agent-stack                  # the TUI (same as `agent-stack tui`)
agent-stack chat             # line REPL (scriptable; reads stdin)
agent-stack run [--yes] -    # one task, no UI (prompt from stdin or the argument)
agent-stack serve            # web app and Telegram bot together
agent-stack service install  # run `serve` at login/boot; `show`, `uninstall`
agent-stack resume [id]      # continue a conversation
agent-stack audit tail       # follow the JSONL audit log
agent-stack gc [--apply]     # remove stored data no conversation uses
```

`make help` lists the make targets: `install`, `install-tool`, `serve`, `service`,
`service-uninstall`, `web-static`, `check`, `fmt`, `run`, `clean`. They need `make` and a POSIX
shell (Linux, macOS, Termux); on Windows use the `agent-stack` commands.

TUI themes: `ctrl+t` (or "Choose theme…" in `ctrl+p`) picks agent-stack dark (default) or light,
Catppuccin Mocha or Latte, Carbonfox, or your terminal's own colours (`ansi-dark`, `ansi-light`).
The choice is kept in `~/.agent-stack/tui-theme`; `AGENT_STACK_THEME=<name>` overrides it.

## Ideas inbox

One place for ideas from every project: `agent-stack ideas add <project> <title> <text>`,
`agent-stack ideas list [--project P]`, `agent-stack ideas show <project> <title>`. The agent can
use the same inbox through its `add_idea`, `list_ideas` and `read_idea` tools. Files live in
`~/.agent-stack/ideas` (`AGENT_STACK_HOME`).

## Headless runs

`agent-stack run [--yes] <prompt|->` does one task without a UI. `--yes` approves every gated
tool call, so only use it in a container. `docs/BENCHMARKS.md` has small benchmark runs.

## Web, monitors, history

- **Context.** The system prompt is short and sectioned (`DEFAULT_SYSTEM_PROMPT` in
  `app/bootstrap.py`), followed by your `AGENTS.md`/`CLAUDE.md`, skill names and the memory index.
  The current time and the todo list come after the last message on every call, so they stay
  current without breaking the provider's prompt cache. The model is told which surface it is
  answering on (TUI, web, Telegram) and formats for it.
- `web_search` (DuckDuckGo, no key) and `web_fetch`. By default a free reader service (r.jina.ai)
  fetches the page, so this machine never connects to arbitrary hosts, but that service sees the
  URL; `AGENT_STACK_FETCH_MODE=direct` fetches locally instead (private addresses refused). Each
  fetch needs approval and results are labelled untrusted.
- `web_screenshot` opens a page in headless Chromium and saves a PNG artifact (path, title,
  status and console errors come back as text). `localhost` and LAN hosts are allowed, cloud
  metadata and link-local are not; each call needs approval. Optional:
  `uv sync --extra browser && uv run playwright install chromium`; without it the tool is left out.
- `monitor_start` watches a command in the background with no model calls and leaves a note only
  when the output changes, matches a pattern, or the command succeeds; notes appear at the top of
  your next message. Stops itself after an hour or ten notes.
- History, in every gateway. **TUI:** press `esc esc` (on an empty prompt) to pick an earlier
  message and restore code, conversation or both; the message comes back in the input box. `ctrl+p`
  has branches, copy a reference, and put this conversation's files in the folder; pasting an
  `asref://` line opens it. **Telegram:** `/rewind`, `/branches`, `/ref`, `/files`. **Web:** `esc esc`
  or the History button (rewind, a drawn branch graph, share a point). **CLI:**
  `agent-stack turns|tree|fork|rewind|switch|ref ...`. A rewind forks at the point and
  puts the files back; the original conversation keeps everything after it, and `switch` returns
  the folder to any branch. `agent-stack tree <session> --html tree.html` draws the branches.
  `agent-stack ref make <session> <turn>` prints an `asref://` string another chat can read with
  `read_reference` or open with `ref open`. Only `write_file`/`edit_file` changes are tracked,
  not files changed by shell commands.

## Slash commands and auto mode

- Type `/` in the TUI prompt, the web composer or Telegram for a list: built-ins (`/new`,
  `/rewind`, `/branches`, `/ref`, `/files`, `/mode`, `/model`, `/compact`) and every skill. `/skill-name your request`
  runs the skill with its instructions attached; the chat shows only what you typed. Tab or enter
  completes. `/model provider:name` switches the model for the next messages (until a restart;
  `AGENT_STACK_MODEL` stays the default); `/model` alone shows the current one.
- **Compaction.** Past 80% of the context budget (about 96k of the default 120k tokens;
  `AGENT_STACK_COMPACT_AT`, `off` to disable) the conversation's own model summarises everything
  so far from exactly the input it was about to see, and the summary is saved in its place, as
  in Claude Code and opencode. The model then sees the summary, the files it was working on (as
  they are now) and what follows; the transcript keeps every message for the UIs, rewind and
  forks, where the compaction shows as its own row. `/compact [focus]` does it on demand (TUI,
  line REPL, Telegram, web).
- **Built-in skills.** `/handoff` writes `tmp/handoff/<date>-<title>.md` so a fresh chat can carry
  on cold; `/smoke-test` runs a real smoke test with the `.env` credentials and writes a report in
  `tmp/smoke_tests/`. They ship in `src/agent_stack/skills/builtin/`; a skill of yours with the
  same name wins.
- **Auto mode** (`shift+tab` in the TUI prompt, `/mode auto`, the header button on the web): see
  Safety above. Every decision is shown with who made it (a rule or the decision model, by name) and why.
- **Outside the workspace:** by default (`AGENT_STACK_EXTERNAL_ACCESS=ask`) any tool may reach
  outside the folder, but each such call needs your approval or an auto-mode verdict.
- `agent-stack resume [id]` continues a conversation; the TUI prints the command when you quit.
  The agent can also look back itself: `find_chats` (full-text search of every chat, ranked with
  BM25 over a SQLite FTS5 index), `read_chat` (tail or summary), `ask_chat`
  (a question answered from an old chat in a separate call) and `fork_chat`.

## Development

```bash
make install   # uv sync and npm ci in web/
make check     # the gate: ruff, strict mypy, pytest, and the web's Biome, tsc and tests
make fmt       # format Python and web
```

Tests need no real model: a deterministic fake drives the runtime (`tests/`). Real-model tests
are marked `@pytest.mark.llm` and opt-in. `AGENTS.md` is the guide for contributors and coding
agents alike.

## Docs

- [docs/STATUS.md](docs/STATUS.md): where the project stands, known limits, decisions made.
- [docs/DEPLOY.md](docs/DEPLOY.md): running web and Telegram on a laptop, a Linux box or a phone.
- [docs/IMPLEMENTATION_PHASES.md](docs/IMPLEMENTATION_PHASES.md): the build history, phase by
  phase (P00-P61), each with its acceptance checks.
- [docs/decisions/](docs/decisions/): architecture decision records.
- [docs/diagrams/](docs/diagrams/): moving parts, run loop, context, approvals, storage, events.
- [docs/design/](docs/design/): prompts, storage layout, skills and instructions, TUI.

## Layout

```text
src/agent_stack/
├── core/          # Agent, AgentRuntime (the loop), Session, Run, events, context building
├── models/        # model factory, retries, prompt caching, decision models
├── tools/         # registry, executor, builtins, MCP
├── persistence/   # SQLite index, file conversation store, change store, GC
├── context/       # system prompt composer, AGENTS.md and rules, summarizer
├── skills/        # SKILL.md discovery and loading
├── memory/        # cross-session memory
├── approval/      # auto mode
├── monitor/       # background watchers
├── subagents/     # delegation
├── artifacts/     # large-output storage
├── observability/ # CLI, logs, metrics, audit
├── gateways/      # TUI, web, Telegram, CLI, serve
└── app/           # config, application service, bootstrap (composition root)
```

## License

MIT, see [LICENSE](LICENSE).
