# Before making the repository public

Checked on 2026-11-24, and again on 2026-12-04, against `main`. "Done" means verified, not assumed.
History was rewritten twice since (2026-11-25: every commit authored as `aayushjoshi-12`, no AI
trailers; 2026-11-26: `.claude/skills/` removed from every commit). Neither added files, so the
history checks below still hold; re-run them before publishing anyway.

## Done

- [x] No secrets in the current tree (re-checked 2026-12-04): a scan for OpenRouter, OpenAI-style, Telegram, GitHub and
      AWS key shapes finds only the obviously fake values in tests.
- [x] No secrets in history (re-checked 2026-12-04 over every commit): the only key-shaped
      strings are the fake test values, and no commit ever added a `.env` or a database.
- [x] `.env`, `.env.*` (except `.env.example`), `agent.db`, `tmp/` and the agent workspace are
      gitignored and not tracked.
- [x] `make check` (ruff, mypy, pytest, web Biome, tsc and tests) passes.
- [x] The defaults cost nothing: main and side model are a free OpenRouter model (2026-12-04).
- [x] README written for a first-time reader: quick start, gateways, safety, commands, docs.
- [x] Safety limits are documented: the shell guard is not a sandbox, and unattended runs belong
      in a container (`docs/BENCHMARKS.md`, "Safety rules").

## Open: needs a decision from the owner

- [x] **Licence.** MIT: `LICENSE` and `license = "MIT"` in `pyproject.toml` (2026-11-28).
- [ ] **Telegram.** Revoke the bot token that was used during development (BotFather, `/revoke`)
      and issue a new one; set `/setjoingroups` to Disable if the bot should only answer you.
- [x] **Package metadata.** `description` in `pyproject.toml` is set (checked 2026-11-26).
- [x] **Personal paths and names** (scanned 2026-11-28, every tracked file): no home
      directories, chat IDs, tailnet names or real keys; the key-shaped strings are fake test
      values and one npm integrity hash. Two things stay by choice, decide before publishing:
      - [x] the author email in `pyproject.toml`: kept as is, it is public with the repo
            (owner, 2026-11-28);
      - [x] the sample city in the memory tests: replaced with "Lisbon" (2026-11-28).

## Open: needs a real terminal

- [x] Run `agent-stack tui` and approve, deny and cancel a gated tool call by hand (2026-11-25).
- [ ] Run `agent-stack telegram` (or `serve`) and do the same through the inline approval buttons.

## Last step

- [ ] Make the repository public on GitHub (Settings, General, Danger Zone).

## Stated in the README

- [x] `agent-stack run --yes` approves every gated tool call; only use it inside a container.
- [x] The approval guard is not a sandbox; free models may log prompts.
