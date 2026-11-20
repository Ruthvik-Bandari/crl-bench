"""Thin read-only API over the demo (optional extra: ``uv sync --extra api``).

Replay only, like ``crl-bench demo show``: it reads the run cache and never calls a model. The
same blindness guard applies (a letter outside the dev split is a 403 before the freeze).
Bound to 127.0.0.1 by default; there is no authentication, so keep it local.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from crl_bench.demo import (
    DemoError,
    DemoNotFoundError,
    DemoRefusedError,
    DemoReport,
    DemoSettings,
    Resolver,
    assemble,
    list_letters,
)
from crl_bench.demo_render import render_html

_CSP = {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"}


def create_app(settings: DemoSettings) -> FastAPI:
    app = FastAPI(title="crl-bench demo", docs_url=None, redoc_url=None, openapi_url=None)
    resolver = Resolver(settings)  # corpus text loads once, on the first citation

    def report(letter_id: str) -> DemoReport:
        try:
            return assemble(letter_id, settings, resolver)
        except DemoRefusedError as exc:
            raise HTTPException(403, str(exc)) from exc
        except DemoNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (DemoError, OSError) as exc:
            raise HTTPException(500, str(exc)) from exc

    def health() -> dict[str, str]:
        return {"status": "ok"}

    def letters() -> list[str]:
        return list_letters(settings)

    def letter(letter_id: str) -> dict[str, Any]:
        return report(letter_id).model_dump(mode="json")

    def view(letter_id: str) -> HTMLResponse:
        return HTMLResponse(render_html(report(letter_id)), headers=_CSP)

    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/letters", letters, methods=["GET"])
    app.add_api_route("/letters/{letter_id}", letter, methods=["GET"])
    app.add_api_route(
        "/letters/{letter_id}/view", view, methods=["GET"], response_class=HTMLResponse
    )
    return app
