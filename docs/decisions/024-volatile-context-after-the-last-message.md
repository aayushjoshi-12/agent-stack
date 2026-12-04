# 024 Volatile context goes after the last message, not in the system prompt

Status: accepted (P61)

## Context
The model input is one system message (base prompt, instructions, skills, memory index,
environment) followed by the conversation. Providers cache the longest unchanged prefix, so any
change inside the system message makes the whole conversation after it miss the cache. The todo
list sat second in the system message, was built once per run, and was therefore stale mid-run.
A change to it also made every later turn re-read the full conversation uncached.

## Decision
- The system message holds only what changes rarely. The environment block is last and changes
  with the date, or when the chat moves to another gateway or folder.
- Context that changes during a run is added after the last message on every model call
  (`SystemPartsProvider.tail`). It is never stored in the transcript. Today that is the todo
  list, labelled as kept by the runtime and not from the user.
- The gateway a message came through travels with it (`MessageEnvelope.surface`,
  `RunContext.surface`), and the environment block says what that surface renders.

## Consequences
- Measured with a real model (deepseek-v4-pro through OpenRouter) over two turns after the todo
  list changed: 96% of input tokens came from the cache, against 71% before. That is one run
  each, not a benchmark.
- Every call ends with a user-role note when a todo list exists. Providers in use accept a user
  message after tool results, as they already do for queued input.
- New volatile context (for example live monitor status) belongs in `tail`, not in `parts`.
