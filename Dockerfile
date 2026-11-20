# syntax=docker/dockerfile:1
# CPU-only image for a clean-clone reproduction: `make verify` and the offline CLI.
# No dense/verify extras (torch), no Tesseract, no data, no secrets. Build from a git clone:
# run records store the code sha and the secret-path guards use `git check-ignore`, so .git is kept.
FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

# uv pinned to the version used locally (0.11.16); CI uses astral-sh/setup-uv v10.2.0.
COPY --from=ghcr.io/astral-sh/uv:0.11.16@sha256:440fd6477af86a2f1b38080c539f1672cd22acb1b1a47e321dba5158ab08864d /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends make git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 crl \
    && mkdir /app && chown crl:crl /app

USER crl
WORKDIR /app
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first (cached layer): locked, dev group included (ruff, mypy, pytest for make verify).
COPY --chown=crl:crl pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-install-project

COPY --chown=crl:crl . .
RUN uv sync --locked

CMD ["crl-bench", "--help"]
