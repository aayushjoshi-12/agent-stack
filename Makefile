.PHONY: help install install-tool web-static serve service service-uninstall check fmt run clean

.DEFAULT_GOAL := help

UV ?= uv
# The folder `serve` and the service work in (make service WORKSPACE=~/work); unset, they use
# ~/.agent-stack/workspace
WORKSPACE ?=
RUN_SERVER = $(if $(WORKSPACE),AGENT_STACK_WORKSPACE=$(WORKSPACE) )$(UV) run --project $(CURDIR) agent-stack

# A target with a trailing `## description` shows up here.
help: ## show this list
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## install the project and dev dependencies (uv sync, npm ci in web/)
	$(UV) sync
	cd web && npm ci

install-tool: ## put agent-stack on PATH (editable)
	$(UV) tool install --editable .

web-static: ## build the web UI that `serve` hands out (web/out)
	cd web && npm ci && npm run --silent build:static

serve: web-static ## run web and Telegram in the foreground (WORKSPACE, or ~/.agent-stack/workspace)
	$(RUN_SERVER) serve

service: web-static ## start `serve` at login/boot (systemd, launchd, Termux, Windows)
	$(RUN_SERVER) service install

service-uninstall: ## remove that service file (prints the command that stops it first)
	$(RUN_SERVER) service uninstall

# The commit gate, run concurrently: ruff (lint and format check), strict mypy, pytest, and the
# web's Biome, tsc and tests.
check: ## the commit gate
	@($(UV) run ruff check src tests && $(UV) run ruff format --check src tests) & P1=$$!; \
	 $(UV) run mypy src & P2=$$!; \
	 PYTHONWARNDEFAULTENCODING=1 $(UV) run pytest -q tests & P3=$$!; \
	 (cd web && npm run --silent check) & P4=$$!; \
	 wait $$P1; R1=$$?; wait $$P2; R2=$$?; wait $$P3; R3=$$?; wait $$P4; R4=$$?; \
	 exit $$((R1 | R2 | R3 | R4))

fmt: ## sort imports and format: ruff, and Biome in web/
	$(UV) run ruff check --select I --fix src tests
	$(UV) run ruff format src tests
	cd web && npm run --silent format

run: ## start the app (python -m agent_stack)
	$(UV) run python -m agent_stack

clean: ## remove caches and build output
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
