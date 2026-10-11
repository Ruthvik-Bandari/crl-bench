# Golden T4 fixture

Synthetic like the parent fixture (same three letters, gold and corpus; nothing here is real).

| file | what it is |
|---|---|
| `responses-t4.jsonl` | 63 model responses recorded once from the local `ollama-crl-qwen2.5-14b-16k` for the matrix `golden-t4` (T1 for the `#d` inputs, T4 on `#g` and `#d`, closed-book and retrieval, 2 trials); append-only, all real (no hand-written line) |
| `verifier-scores.json` | the FakeVerifier table: a fixed hash-derived score per (cited passage, claim) pair; synthetic, not a measurement |
| `expected/` | the run report, the `verify run` counts (without the wall clock) and the T4 score report the replay must reproduce byte for byte |

`tests/unit/test_golden_t4.py` replays the recording through the real executor, then `verify run`
with the fake verifier, then the T4 scorer, and checks a second pass makes no model and no verifier
call. The gold of the three letters has no FDA requests, so `#g` items show "(none stated)" and
the request-coverage metrics are exercised on `#d` only. The recording holds natural failures
(truncated outputs, `format_failure`) and no repaired answer; the repair path is covered by the T1
and T2 golden and by unit tests. To re-record after a deliberate change (empty the file first):

    rm tests/fixtures/golden/t4/responses-t4.jsonl
    CRL_BENCH_LIVE=1 uv run python -m tests.golden_record --model ollama-crl-qwen2.5-14b-16k --t4
    uv run python -m tests.golden_record --t4-scores
    GOLDEN_UPDATE=1 pytest tests/unit/test_golden_t4.py
