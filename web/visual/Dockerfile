# The Linux side of the visual suite (P58): the Playwright image the npm package is pinned to,
# plus uv for the API. `web/visual/linux.sh` and the CI visual job both run in it, so the
# `-linux.png` baselines are made where they are checked. Built for linux/amd64 (GitHub's
# runners); on an arm64 Mac Docker emulates it, because fonts rasterise differently per arch.
FROM mcr.microsoft.com/playwright:v1.65.0-noble
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv
# Python lives outside the mounted repo, so the host's macOS .venv is never touched
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
