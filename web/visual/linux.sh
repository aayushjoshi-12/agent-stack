#!/bin/sh
# The visual suite against the Linux baselines (`-linux.png`), in Docker: what the CI visual job
# runs. `web/visual/linux.sh --update-snapshots` rewrites them; look at them before committing.
# node_modules, .next and the uv cache live in Docker volumes: the host's are macOS builds.
set -e
cd "$(dirname "$0")/../.."
docker build -q --platform linux/amd64 -t agent-stack-visual web/visual >/dev/null
exec docker run --rm --platform linux/amd64 --ipc=host -v "$PWD":/repo -w /repo \
  -v agent-stack-visual-node-modules:/repo/web/node_modules \
  -v agent-stack-visual-next:/repo/web/.next -v agent-stack-visual-uv:/root/.cache/uv \
  agent-stack-visual sh -c 'uv sync --frozen -q && cd web && npm ci --silent &&
    npm run --silent build >/dev/null && npx playwright test "$@"' sh "$@"
