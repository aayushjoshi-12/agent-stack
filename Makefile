.PHONY: install check fmt run visual visual-update

.DEFAULT_GOAL := check

UV ?= uv

install: ## install the project and dev dependencies (uv sync, npm ci in web/)
	$(UV) sync
	cd web && npm ci

# The commit gate, run concurrently: ruff (lint and format check), strict mypy, pytest, and the
# web's Biome, tsc and tests.
check: ## the commit gate
	@($(UV) run ruff check src tests && $(UV) run ruff format --check src tests) & P1=$$!; \
	 $(UV) run mypy src & P2=$$!; \
	 $(UV) run pytest -q tests & P3=$$!; \
	 (cd web && npm run --silent check) & P4=$$!; \
	 wait $$P1; R1=$$?; wait $$P2; R2=$$?; wait $$P3; R3=$$?; wait $$P4; R4=$$?; \
	 exit $$((R1 | R2 | R3 | R4))

fmt: ## sort imports and format: ruff, and Biome in web/
	$(UV) run ruff check --select I --fix src tests
	$(UV) run ruff format src tests
	cd web && npm run --silent format

run: ## start the app (python -m agent_stack)
	$(UV) run python -m agent_stack

# Visual regression (P58): the real API over a scripted model + the built web app, in Chromium,
# against the macOS baselines (`-darwin.png`). Not part of `check`. The Linux baselines CI checks
# are run and rewritten by web/visual/linux.sh (Docker).
visual: ## web screenshots against the committed baselines (builds web/ first)
	cd web && npm run --silent build >/dev/null && npx playwright test

visual-update: ## rewrite the web screenshot baselines (then look at them before committing)
	cd web && npm run --silent build >/dev/null && npx playwright test --update-snapshots
