# agent-stack documentation

| Doc | Purpose |
|---|---|
| [`STATUS.md`](STATUS.md) | **Start here.** Where the project stands, known limits, decisions already made. |
| [`IMPLEMENTATION_PHASES.md`](IMPLEMENTATION_PHASES.md) | The phased build history (P00-P61), each phase with its acceptance checks. |
| [`DEPLOY.md`](DEPLOY.md) | Running web and Telegram always on, over Tailscale. |
| [`diagrams/`](diagrams/) | Architecture diagrams (Mermaid source `.mmd` + rendered `.svg`). Render with plain SVG text, or GitHub shows a blank image: `echo '{"htmlLabels":false,"flowchart":{"htmlLabels":false}}' > /tmp/m.json && npx @mermaid-js/mermaid-cli -i X.mmd -o X.svg -c /tmp/m.json -b white` |
| [`WORKFLOW.md`](WORKFLOW.md) | How work is planned, executed, verified (smoke tests), and committed. |
| [`TEST_PLAN.md`](TEST_PLAN.md) | Test layers, the deterministic fake model, and what is covered. |
| [`BENCHMARKS.md`](BENCHMARKS.md) | Small benchmark runs on cheap models, and the safety rules for unattended runs. |
| [`RELEASE.md`](RELEASE.md) | Checklist before the repository goes public. |
| [`decisions/`](decisions/) | Architecture Decision Records (ADRs), with superseded ones marked. |
| [`design/conversation-storage.md`](design/conversation-storage.md) | File-based transcripts/artifacts; SQLite as index. |
| [`design/event-log-and-branching.md`](design/event-log-and-branching.md) | Durable event log + conversation branching (Milestone H). |
| [`design/skills-and-instructions.md`](design/skills-and-instructions.md) | `SKILL.md` + `AGENTS.md` support. |
| [`design/file-capabilities.md`](design/file-capabilities.md) | AGENTS.md, CLAUDE.md, SKILL.md, MEMORY.md conventions and how they map. |
| [`design/agent-and-tool-prompts.md`](design/agent-and-tool-prompts.md) | The prompts and the context-engineering sources behind them. |
| [`design/tui.md`](design/tui.md) | TUI layout, themes and conventions. |
| [`design/source-design-document.md`](design/source-design-document.md) | Original architecture design document (snapshot, not kept current). |
| [`ideas/`](ideas/) | Parked ideas, nothing built. |

## Working on it

`AGENTS.md` at the repo root is the guide: what is a phase and what is a fix, the gate
(`make check`), how to verify the way a user sees it, and the commit rules. `WORKFLOW.md` has the
longer version and the phase dependency table.
