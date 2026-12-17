"""Local OpenAI-compatible bridge to the Claude Code CLI (`claude -p`), for CRL-Bench runs.

    python claude_cli_shim.py --model claude-sonnet-5-5 --port 18930

Serves GET /v1/models, GET /version and POST /v1/chat/completions on 127.0.0.1 only.
Each request is one fresh `claude -p` call: no tools, no MCP, no settings, no session saved,
run from an empty folder so no CLAUDE.md is loaded. The system message replaces Claude Code's
system prompt; a json_schema response_format is passed to --json-schema.
Not controllable through the CLI: temperature, seed, max_tokens (they are ignored).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--port", type=int, default=18930)
ap.add_argument("--timeout", type=int, default=1700)
args = ap.parse_args()
CWD = tempfile.mkdtemp(prefix="claude-cli-neutral-")
CLAUDE = shutil.which("claude") or "claude"  # absolute path when on PATH
# argv lists, no shell; the only inputs come from the local benchmark runner
VERSION = subprocess.run([CLAUDE, "--version"], capture_output=True, text=True).stdout.strip()  # noqa: S603


def call_claude(system: str, user: str, schema: dict | None) -> dict:
    cmd = [
        CLAUDE,
        "-p",
        "--model",
        args.model,
        "--system-prompt",
        system,
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--output-format",
        "json",
    ]
    if schema is not None:
        cmd += ["--json-schema", json.dumps(schema)]
    p = subprocess.run(  # noqa: S603
        cmd, input=user, capture_output=True, text=True, cwd=CWD, timeout=args.timeout
    )
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(
            f"claude exited {p.returncode}: {(p.stderr or p.stdout)[-300:]}"
        ) from None
    if out.get("is_error"):
        raise RuntimeError(f"claude error: {str(out.get('result'))[-300:]}")
    return out


class H(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": args.model, "object": "model"}]})
        elif self.path.rstrip("/") == "/version":
            self._send(200, {"version": f"claude-cli {VERSION}"})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._send(404, {"error": {"message": "not found"}})
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        system = "\n\n".join(m["content"] for m in req["messages"] if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in req["messages"] if m["role"] == "user")
        rf = req.get("response_format") or {}
        schema = (
            rf.get("json_schema", {}).get("schema") if rf.get("type") == "json_schema" else None
        )
        if rf.get("type") == "json_object":
            system += "\n\nRespond with a single JSON object only."
        # The CLI needs an object at the schema root; wrap a root anyOf/oneOf in {"answer": ...}
        # (keeping $defs at the root so #/$defs refs still resolve) and unwrap the reply.
        wrapped = schema is not None and schema.get("type") != "object"
        if wrapped:
            inner = {k: v for k, v in schema.items() if k != "$defs"}
            schema = {
                "type": "object",
                "properties": {"answer": inner},
                "required": ["answer"],
                "additionalProperties": False,
                "$defs": schema.get("$defs", {}),
            }
        try:
            out = call_claude(system, user, schema)
        except Exception as exc:
            return self._send(502, {"error": {"message": str(exc)}})
        so = out.get("structured_output")
        if wrapped and isinstance(so, dict) and "answer" in so:
            so = so["answer"]
        text = json.dumps(so) if so is not None else (out.get("result") or "")
        u = out.get("usage", {})
        prompt = (
            u.get("input_tokens", 0)
            + u.get("cache_creation_input_tokens", 0)
            + u.get("cache_read_input_tokens", 0)
        )
        self._send(
            200,
            {
                "id": out.get("session_id", "x"),
                "object": "chat.completion",
                "model": args.model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": u.get("output_tokens", 0),
                    "total_tokens": prompt + u.get("output_tokens", 0),
                },
                "x_cost_usd_list_price": out.get("total_cost_usd"),
            },
        )
        print(
            f"call ok: in={prompt} out={u.get('output_tokens', 0)}",
            f"list_usd={out.get('total_cost_usd')}",
            flush=True,
        )

    def log_message(self, *a: object) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
