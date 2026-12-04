# 023 One conversation store, in the home folder

Status: accepted (P59)

## Context
Every workspace kept its own conversations: `<workspace>/agent.db` and
`<workspace>/.agent/{sessions,changes,artifacts}`. Identity was already shared (web and Telegram
can act as `tui:local-user`), but a chat started in the TUI inside a repo could not be opened
from the web or Telegram server, which runs in another folder. Those gateways cannot pick a
folder, so a per-chat folder was considered and rejected: every tool, the change store, rewinds
and instruction loading take one folder from the process, and for one user that rework buys
little. Running the server from a parent folder that holds the repos covers the same need.

## Decision
- Conversations live in `AGENT_STACK_HOME` (`~/.agent-stack`): `agent.db`, `sessions/`,
  `changes/`, `artifacts/`, and `telegram_state.json`. `AGENT_STACK_DB` still overrides the
  index path.
- What belongs to a folder stays in it: rules, skills, file memory, logs, and
  `.agent/folder-state` (which conversation's files the folder holds).
- A conversation records the folder it was started in (`metadata.workspace`). When it continues
  in another folder, the runtime adds one human-role note to that turn (`MOVED_HEADER`): where
  its earlier files are and that a relative path from then means that folder. A system-prompt
  line was tried first, and a real model ignored it in favour of the prompt's own `Workspace:`
  line. UIs and the turn list skip the note, and it is added once per move (`metadata.ran_in`).
- Restoring code (rewind with code, switching files) is refused for a conversation from another
  folder: recorded paths are relative to the folder it started in. Rewinding the conversation
  still works.
- No migration: chats kept in the old per-workspace stores are left where they are and no longer
  listed (the owner's call).

## Consequences
- Any gateway lists and continues any conversation of its principal, wherever it started.
- Two processes (TUI and server) share one SQLite file. Runs record their owner process (P54
  follow-up), so neither marks the other's live runs failed.
- Old chats are not shown. Deleting `<workspace>/agent.db` and `<workspace>/.agent/sessions`
  removes them.
