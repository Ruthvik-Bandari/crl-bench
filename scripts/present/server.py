"""CRL-Bench presentation demo: a local page over the committed reports and the run cache.

    uv run python scripts/present/server.py            # http://127.0.0.1:8770

Replay only: it never calls a model. Every number on the page is parsed at startup from a
committed report (reports/exploratory/score-dev-*.md, reports/run-*.md) or a committed manifest,
so the page cannot drift from its sources. Letter text is read at request time from the
git-ignored data/interim (C1) and never written anywhere. Bound to 127.0.0.1 only.
"""

from __future__ import annotations

import json
import re
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from crl_bench.annotation.freeze import load_gold
from crl_bench.annotation.tasks import load_canonical
from crl_bench.evaluation.quotes import match_quote
from crl_bench.evaluation.t1 import t1_match
from crl_bench.schemas import ClassificationMappingOutput, ExtractionOutput

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "index.html"
MANIFESTS = ROOT / "data" / "manifests"
EXPORT = "2026-10-05"
PORT = 8770

# Display names. Each alias's numbers come only from its own report files.
MODELS = {
    "claude-cli-sonnet-5-5": {
        "name": "Claude Sonnet 5.5",
        "kind": "Hosted (Anthropic), via Claude Code CLI",
        "score": "reports/exploratory/score-dev-claude-cli-sonnet-5-5.md",
        "score_rag": "reports/exploratory/score-dev-claude-cli-sonnet-5-5-retrieval.md",
        "run": "reports/exploratory/run-full-dev-claude-cli-sonnet-5-5.md",
        "run_t4": "reports/exploratory/run-full-dev-t4-claude-cli-sonnet-5-5.md",
    },
    "ollama-crl-qwen2.5-14b-16k": {
        "name": "Qwen 2.5 14B (laptop, Ollama)",
        "kind": "Open weights, run locally on a Mac",
        "score": "reports/exploratory/score-dev-ollama-crl-qwen2.5-14b-16k.md",
        "score_rag": "reports/exploratory/score-dev-ollama-crl-qwen2.5-14b-16k-retrieval.md",
        "run": "reports/exploratory/run-full-dev-ollama-crl-qwen2.5-14b-16k.md",
        "run_t4": "reports/exploratory/run-full-dev-t4-ollama-crl-qwen2.5-14b-16k.md",
    },
    "vllm-qwen2.5-14b": {
        "name": "Qwen 2.5 14B (H200, vLLM)",
        "kind": "Open weights, Northeastern Explorer GPU",
        "score": "reports/exploratory/score-dev-vllm-qwen2.5-14b.md",
        "score_rag": "reports/exploratory/score-dev-vllm-qwen2.5-14b-retrieval.md",
        "run": "reports/exploratory/run-full-dev-vllm-qwen2.5-14b.md",
        "run_t4": "reports/exploratory/run-full-dev-t4-vllm-qwen2.5-14b.md",
    },
    "vllm-mistral-small-24b": {
        "name": "Mistral Small 24B (H200, vLLM)",
        "kind": "Open weights, Northeastern Explorer GPU",
        "score": "reports/exploratory/score-dev-vllm-mistral-small-24b.md",
        "score_rag": "reports/exploratory/score-dev-vllm-mistral-small-24b-retrieval.md",
        "run": "reports/exploratory/run-full-dev-vllm-mistral-small-24b.md",
        "run_t4": "reports/exploratory/run-full-dev-t4-vllm-mistral-small-24b.md",
    },
}

SMOKE = {
    a: (f"reports/run-smoke-dev-{a}.md", f"reports/run-smoke-dev-t4-{a}.md")
    for a in ("vllm-qwen2.5-14b", "vllm-mistral-small-24b")
}

NUM = r"([0-9]*\.?[0-9]+|undefined)"
CI = r"(?:; 95% CI \[([0-9.]+), ([0-9.]+)\])?"
METRICS = {  # key: line prefix in a score report
    "t1_f1": "micro F1",
    "t1_precision": "micro precision",
    "t1_recall": "micro recall",
    "t1_coverage": "D-010 request coverage",
    "t2_accuracy": "accuracy",
    "t2_macro_f1": "macro-F1",
    "t2_ece": "ECE",
    "t3_hit1": "document-level Hit@1",
    "t3_hit3": "document-level Hit@3",
    "nonexistent": "nonexistent-citation rate",
    "agreement": "run-to-run agreement",
}


def _num(s: str | None) -> float | None:
    return None if s in (None, "undefined") else float(s)


def parse_score(path: str) -> dict[str, Any] | None:
    if not (ROOT / path).exists():
        return None
    text = (ROOT / path).read_text("utf-8")
    out: dict[str, Any] = {"source": path, "metrics": {}}
    for key, label in METRICS.items():
        # the first line that starts with the label, then its first number and optional CI
        m = re.search(rf"^- {re.escape(label)}[^:\n]*: {NUM}{CI}", text, re.M)
        if m:
            out["metrics"][key] = {
                "value": _num(m.group(1)),
                "ci": [_num(m.group(2)), _num(m.group(3))] if m.group(2) else None,
            }
    c = re.search(r"^- counts: gold (\d+), predicted (\d+), matched (\d+)", text, re.M)
    if c:
        out["t1_counts"] = dict(
            zip(("gold", "predicted", "matched"), map(int, c.groups()), strict=True)
        )
    t2n = re.search(r"^## T2 classification.*?\n\n(\d+) samples", text, re.M | re.S)
    out["t2_samples"] = int(t2n.group(1)) if t2n else 0
    v = re.search(r"^- model: `([^`]+)` @ `([^`]+)`", text, re.M)
    out["version"] = v.group(2) if v else None
    for key, pat in (
        ("t1_prompt", r"^- T1 prompt: `[^`]+` \(sha256 ([0-9a-f]{64})\)"),
        ("t2_prompt", r"^- T2\+T3 prompt: `[^`]+` \(sha256 ([0-9a-f]{64})\)"),
    ):
        m = re.search(pat, text, re.M)
        out[key] = m.group(1) if m else None
    g = re.search(r"^- gold letters (\d+), families (\d+), deficiencies (\d+)", text, re.M)
    if g:
        out["gold"] = dict(
            zip(("letters", "families", "deficiencies"), map(int, g.groups()), strict=True)
        )
    return out


ROW = re.compile(
    r"^\| (T[124]) \| (\w+) \| ([^|]+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|"
    r" \d+ \| \d+ \| ([0-9.]+)% \(\d+/\d+\) \| ([0-9.]+)% \((\d+)/(\d+)\)",
    re.M,
)


def parse_run(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not (ROOT / path).exists():
        return rows
    for m in ROW.finditer((ROOT / path).read_text("utf-8")):
        rows.append(
            {
                "task": m.group(1),
                "condition": m.group(2),
                "inputs": m.group(3).strip(),
                "cells": int(m.group(4)),
                "ok": int(m.group(5)),
                "format_failure": int(m.group(6)),
                "first_pass_pct": float(m.group(9)),
                "fail_pct": float(m.group(10)),
                "source": path,
            }
        )
    return rows


@cache
def overview() -> dict[str, Any]:
    split = json.loads((MANIFESTS / f"split-{EXPORT}.json").read_text("utf-8"))["counts"]
    corpus = json.loads((MANIFESTS / "corpus-v2.meta.json").read_text("utf-8"))
    gold = json.loads((ROOT / "data/gold/v1/gold-v1.meta.json").read_text("utf-8"))
    models = []
    for alias, cfg in MODELS.items():
        rel = parse_run(cfg["run"]) + parse_run(cfg["run_t4"])
        if not rel and alias in SMOKE:  # full-dev not merged yet: the earlier H200 smoke runs
            rel = parse_run(SMOKE[alias][0]) + parse_run(SMOKE[alias][1])
        models.append(
            {
                "alias": alias,
                "name": cfg["name"],
                "kind": cfg["kind"],
                "score": parse_score(cfg["score"]),
                "score_rag": parse_score(cfg["score_rag"]),
                "reliability": rel,
            }
        )
    return {
        "dataset": {
            "letters": split["letters"],
            "families": split["families"],
            "dev_letters": split["dev_letters"],
            "test_letters": split["test_letters"],
            "gold_test_letters": gold["counts"]["test_gold_letters"],
            "gold_test_deficiencies": gold["counts"]["test_deficiencies"],
            "gold_dev_letters": gold["counts"]["dev_gold_letters"],
            "corpus_docs": corpus["doc_count"],
            "corpus_chunks": corpus["chunk_count"],
            "label_source": (
                "AI-assisted labeling (drafted with Claude Opus 5.5),"
                " under review by domain experts"
            ),
            "sources": [
                f"data/manifests/split-{EXPORT}.json",
                "data/manifests/corpus-v2.meta.json",
                "data/gold/v1/gold-v1.meta.json",
            ],
        },
        "models": models,
    }


@cache
def _gold_and_text() -> tuple[dict[str, Any], dict[str, str]]:
    golds = {
        g.letter_id: g
        for g in load_gold("v1", "dev", gold_dir=ROOT / "data/gold", manifest_dir=MANIFESTS)
    }
    letters = load_canonical(MANIFESTS, ROOT / "data/interim", EXPORT, set(golds))
    return golds, {k: v.letter.text for k, v in letters.items()}


@cache
def _records() -> dict[tuple[str, str, str, str, str, int], dict[str, Any]]:
    """(model, version, task, prompt sha, item, trial) -> cached closed-book record (any status)."""
    idx = {}
    for f in (ROOT / "runs/cache").glob("*/*.json"):
        r = json.loads(f.read_text("utf-8"))
        k = r["key"]
        if k["condition"] == "closed_book":
            idx[
                (
                    k["model"],
                    k["model_version"],
                    k["task"],
                    k["prompt_sha256"],
                    k["item_id"],
                    k["trial_id"],
                )
            ] = r
    return idx


def letter(letter_id: str, alias: str, trial: int) -> dict[str, Any]:
    golds, texts = _gold_and_text()
    gold, text = golds[letter_id], texts[letter_id]
    sc = next(m["score"] for m in overview()["models"] if m["alias"] == alias)
    rec = _records().get((alias, sc["version"], "T1", sc["t1_prompt"], letter_id, trial))
    out: dict[str, Any] = {
        "letter_id": letter_id,
        "text": text,
        "model": alias,
        "trial": trial,
        "gold": [
            {
                "start": d.span.start,
                "end": d.span.end,
                "category": d.primary_category.value,
                "requests": len(d.fda_requests),
            }
            for d in gold.deficiencies
        ],
        "preds": None,
        "t2": None,
    }
    if rec is None or rec["status"] != "ok":
        out["failed"] = rec["status"] if rec else "missing"
    else:
        preds = list(ExtractionOutput.model_validate_json(rec["raw_response"]).deficiencies)
        m = t1_match(gold.deficiencies, preds, text)
        pair_of = {p.pred_idx: p.gold_idx for p in m.matched}
        plist = []
        for i, p in enumerate(preds):
            q = match_quote(p.quote, text)
            plist.append(
                {
                    "start": q.start,
                    "end": q.end,
                    "tier": q.tier,
                    "summary": p.summary,
                    "requests": len(p.fda_requests),
                    "matched_gold": pair_of.get(i),
                }
            )
        out["preds"] = plist
        out["match"] = {
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "matched": len(m.matched),
            "gold": len(gold.deficiencies),
            "predicted": len(preds),
        }
    if sc["t2_samples"]:  # T2 runs on the key's own problems, independent of the model's T1
        t2 = []
        for gi, d in enumerate(gold.deficiencies):
            item = f"{letter_id}#g{gi + 1}"  # gold item ids are 1-based
            r2 = _records().get((alias, sc["version"], "T2", sc["t2_prompt"], item, trial))
            ok2 = r2 is not None and r2["status"] == "ok"
            o = ClassificationMappingOutput.model_validate_json(r2["raw_response"]) if ok2 else None
            t2.append(
                {
                    "gold": d.primary_category.value,
                    "pred": o.primary_category.value if o and o.primary_category else None,
                    "confidence": o.confidence if o else None,
                }
            )
        out["t2"] = t2
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline';"
            " connect-src 'self'; img-src 'self' data:",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, STATIC.read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/overview":
            return self._json(overview())
        if u.path == "/api/letters":
            golds, _ = _gold_and_text()
            walk = [m["alias"] for m in overview()["models"] if m["score"]]
            return self._json({"letters": sorted(golds), "models": walk})
        if u.path == "/api/letter":
            q = parse_qs(u.query)
            lid, alias = q.get("id", [""])[0], q.get("model", [""])[0]
            trial = q.get("trial", ["0"])[0]
            golds, _ = _gold_and_text()
            scored = {m["alias"] for m in overview()["models"] if m["score"]}
            if lid not in golds or alias not in scored or trial not in ("0", "1", "2"):
                return self._json({"error": "unknown letter, model or trial"}, 400)
            return self._json(letter(lid, alias, int(trial)))
        return self._json({"error": "not found"}, 404)

    def log_message(self, *a: object) -> None:
        pass


if __name__ == "__main__":
    overview()  # parse every source once, failing loudly before serving
    print(f"CRL-Bench demo on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
