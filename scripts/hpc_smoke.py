"""HPC smoke check for a vLLM-served model (the CMD of scripts/slurm/vllm_serve_and_run.sbatch).

Uses only the synthetic golden fixtures (no letter text). For T1, T2+T3 (RAG) and T4 (RAG) it sends
schema-constrained requests through the project's own provider, so the server compiles the exact
JSON schemas the runner sends, and checks every output against the Pydantic models. It then sends
CONCURRENCY T4 requests at once to measure aggregate output tokens per second. Prints one JSON
summary; exit 1 if the server rejects a schema or any output fails validation.

    CMD='uv run --frozen --offline python scripts/hpc_smoke.py --model vllm-qwen2.5-14b'
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from crl_bench.prompts import load_prompt, passages_block, render
from crl_bench.providers.base import ChatRequest, ProviderError
from crl_bench.providers.config import load_models
from crl_bench.providers.openai_compatible import OpenAICompatibleProvider
from crl_bench.runs.runner import requests_text
from crl_bench.schemas import ClassificationMappingOutput, ExtractionOutput, RemediationOutput

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "golden"


def _fixtures() -> tuple[str, str, list[str], list[tuple[str, str]]]:
    letter = json.loads((GOLDEN / "letters.jsonl").read_text("utf-8").splitlines()[0])
    text = letter["text"]
    quote = next(line.strip()[3:] for line in text.splitlines() if line.strip().startswith("1. "))
    chunks = [
        json.loads(x) for x in (GOLDEN / "corpus-chunks.jsonl").read_text("utf-8").splitlines()
    ]
    passages = [(c["chunk_id"], c["text"]) for c in chunks[:8]]
    return text, quote, ["Provide the validation records."], passages


def _call(
    provider: OpenAICompatibleProvider,
    system: str,
    user: str,
    model: type[BaseModel],
    max_tokens: int,
) -> dict[str, Any]:
    req = ChatRequest(
        system=system,
        user=user,
        json_schema=model.model_json_schema(),
        params={"max_tokens": max_tokens, "seed": 0},
    )
    try:
        resp = provider.complete(req)
    except ProviderError as exc:
        return {"ok": False, "error": f"provider: {exc}"}
    out: dict[str, Any] = {
        "finish_reason": resp.finish_reason,
        "output_tokens": resp.output_tokens,
        "latency_s": round(resp.latency_s, 2),
        "tok_per_s": round(resp.output_tokens / resp.latency_s, 1) if resp.latency_s else None,
    }
    try:
        model.model_validate_json(resp.text)
        out["ok"] = True
    except ValidationError as exc:
        out["ok"] = False
        out["error"] = "; ".join(f"{e['loc']}: {e['msg']}" for e in exc.errors())[:400]
        out["text"] = resp.text[:600]  # synthetic fixture only, safe to print
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="alias in configs/models.yaml")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    cfg = load_models(ROOT / "configs" / "models.yaml")[args.model]
    letter, quote, requests, passages = _fixtures()
    block = passages_block(passages)
    t1, t23, t4 = (
        load_prompt(n)
        for n in ("t1_extraction.v2", "t2t3_classify_map_rag.v1", "t4_remediation_rag.v1")
    )
    t4_user = render(
        t4, deficiency_text=quote, fda_requests_text=requests_text(requests), passages_block=block
    )
    summary: dict[str, Any] = {"model": args.model}
    with OpenAICompatibleProvider(cfg) as provider:
        summary["version"] = provider.resolve_model_version()
        summary["T1"] = _call(
            provider, t1.system, render(t1, letter_text=letter), ExtractionOutput, 4096
        )
        summary["T2"] = _call(
            provider, t23.system, render(t23, deficiency_text=quote, passages_block=block),
            ClassificationMappingOutput, 1024,
        )  # fmt: skip
        summary["T4"] = _call(provider, t4.system, t4_user, RemediationOutput, 2048)
        started = time.monotonic()
        with ThreadPoolExecutor(args.concurrency) as pool:
            batch = list(
                pool.map(
                    lambda _i: _call(provider, t4.system, t4_user, RemediationOutput, 2048),
                    range(args.concurrency),
                )
            )
        wall = time.monotonic() - started
    tokens = sum(b.get("output_tokens", 0) for b in batch)
    summary["T4_concurrent"] = {
        "requests": args.concurrency,
        "valid": sum(1 for b in batch if b.get("ok")),
        "wall_s": round(wall, 2),
        "aggregate_tok_per_s": round(tokens / wall, 1) if wall else None,
    }
    print(json.dumps(summary, indent=2))
    singles_ok = all(summary[k].get("ok") for k in ("T1", "T2", "T4"))
    return 0 if singles_ok and summary["T4_concurrent"]["valid"] == args.concurrency else 1


if __name__ == "__main__":
    sys.exit(main())
