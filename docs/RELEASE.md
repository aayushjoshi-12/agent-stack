# Before making the repository public

Checked on 2026-11-24 against commit `HEAD` of `main`. "Done" means verified, not assumed.
History was rewritten twice since (2026-11-25: every commit authored as `aayushjoshi-12`, no AI
trailers; 2026-11-26: `.claude/skills/` removed from every commit). Neither added files, so the
history checks below still hold; re-run them before publishing anyway.

## Done

- [x] No secrets in the current tree (re-checked 2026-11-28): a scan for OpenRouter, OpenAI-style, Telegram, GitHub and
      AWS key shapes finds only the obviously fake values in tests.
- [x] No secrets in history: no commit ever added an `sk-or-...` string, a `.env` or a database.
- [x] `.env`, `.env.*` (except `.env.example`), `agent.db`, `tmp/` and the agent workspace are
      gitignored and not tracked.
- [x] `make check` (ruff, mypy, pytest) passes.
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
      - [ ] the author email in `pyproject.toml` (it becomes public with the repo and on PyPI);
      - [ ] "Haridwar" as the sample city in `tests/unit/test_persistent_memory.py` and
            `tests/unit/test_hardening.py`, if it is your real city.

## Open: needs a real terminal

- [x] Run `agent-stack tui` and approve, deny and cancel a gated tool call by hand (2026-11-25).
- [ ] Run `agent-stack telegram` and do the same through the inline approval buttons.

## Worth stating in the README

- `agent-stack run --yes` approves every gated tool call; only use it inside a container.
- The benchmark numbers are small samples on a cheap model (`docs/BENCHMARKS.md`).
