# The support verifier, the dev set and the audit

The decisions are in `protocols/decisions.md` D-019 (with D-007, D-010 and D-017). This page is the operating order and the
definitions. Rater instructions: `protocols/verifier-labeling.md` (dev set) and `protocols/audit.md` (audit).

## The pin

`crl-bench verify pin` prints it with no download. Config: `configs/verifier.yaml`.

| | |
|---|---|
| model | `lytang/MiniCheck-Flan-T5-Large` (MIT), revision `96eafd01cee2d16cf81aaa2fb226b14f422a37b3` |
| weights | `pytorch_model.bin`, 3,132,786,242 bytes, sha256 `41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0` |
| input format | `minicheck-ft5-v1`: `"predict: " + chunk + eos + claim`, truncated to 2,048 tokens, fp32 |
| score | one decoder step from start id 0; support = `softmax(logits[[3, 209]])[1]` |
| version string | `<hf id>@<revision>#<weights sha12>+<splitter version>` (`rule-v1`) |

The weights are verified against the sha256 **before** anything is loaded (they are a pickle file: torch 2.6 or newer, `weights_only`).
Parity with the reference README pair (0.98059 and 0.00712) is a live test.

## The extra

```bash
uv sync --extra verify                       # torch 2.14.0 and transformers 5.17.0 (the same pins as [dense])
CRL_BENCH_LIVE=1 uv run pytest tests/unit/test_minicheck_live.py
uv sync --locked                             # back to the CI environment
```

`make verify` needs neither extra (the verifier is a protocol; every CI test uses `FakeVerifier`). A missing extra gives one line:
`uv sync --extra verify`.

## Units

- **Claim:** one sentence of `PlanAction.action` (`verification/claims.py`).
- **Premise:** one cited in-context passage on its own, `neutralize(stored text)`, exactly the body the prompt rendered.
- **Pair score:** MiniCheck's support probability, the max over the premise's chunks (sentences packed to 500 words).
- **Claim score:** the max over the action's in-context cited passages. **Step score:** the min over its claims.
- Uncited actions and out-of-context ids get no score and are unsupported.
- **Supported at τ:** cited with at least one in-context id and step score >= τ. **Citation precision:** (action, cited passage) pairs
  whose own score (min over the action's claims) is >= τ, over all cited pairs; out-of-context ids are imprecise; no joint-support credit.

Scores live in the git-ignored `runs/verifier/` (shas and numbers only) and are keyed on the verifier version, the scoring-config sha, the
premise sha and the claim sha. `crl-bench verify run --matrix <m> [--model <alias>] [--condition retrieval|oracle]` scores the matrix's
current, ok, non-abstained T4 RAG records, resumes from the cache and prints counts only (never a score). Closed-book is refused.

## Order

For a practice or reporting matrix (for example `smoke-dev-t4`):

1. T2 contexts exist (the T4 RAG cells reuse them), then the T4 run: `docs/RUNS.md`.
2. `crl-bench verify run --matrix <m>`.
3. `crl-bench score remediation --matrix <m> --model <alias> [--threshold-lock <lock>]` (dev: PROVISIONAL τ = 0.5 until a lock exists;
   a `v1-smoke` lock prints "(practice lock: v1-smoke)").

For the dev matrix whose records feed the verifier dev set, **no verifier score is computed on the dev set's own units before both
raters' labels are in**:

T4 run → `verify devset sample` → `verify devset export` → label (R1 all units, R2 the overlap) → `verify devset import` →
`verify run` → `verify threshold` → `score remediation`.

A test matrix needs C2 for `run` and `verify run`; `score remediation` and `audit sample|export|report` additionally need the release lock (`audit import` needs C2 only).

## The dev set and the threshold (D-007, C-6, C-10, C-11)

```bash
crl-bench verify devset sample --matrix <dev T4 matrix> --model <alias> --n 200     # data/manifests/verifier-devset-v1.json
crl-bench verify devset export --devset v1 --rater R1    # git-ignored packet + text-free sheet (U001, ... ids; sheet `annotation/verifier-dev-labels-<devset>-<rater>.csv`, packet `annotation/verifier/packet-<devset>-<rater>.md`)
crl-bench verify devset import --devset v1 --rater R1    # validate the sheet; commit it (ids and labels only)
crl-bench verify threshold --devset v1                   # fits tau*, writes the lock and reports/verifier-threshold-v1.md
```

- Fewer than 200 eligible units: lower `--n`; the manifest is then labelled `v1-smoke` and records the shortfall. A smoke lock never
  unlocks a test run.
- Ruthvik labels all units; Anish labels the 20% overlap, only after returning his A2 export. Both label before any dev score is shown.
- `verify threshold` refuses unless R1 is complete and every unit has a verifier score. τ\* maximises balanced accuracy over
  0.01…0.99 (ties: nearest 0.5 by the distance rounded to 10 places, then the lower; `unclear` excluded). The lock is `ThresholdLock` (`schemas.py`): τ, verifier version and
  config sha, the sha256 of the dev-set manifest and of the R1 and R2 sheets, counts, BAcc and CIs, κ.
- The id shuffle is salted with `annotation/verifier/salt-<devset>.txt` (git-ignored, made once at the draw): **back it up outside
  git**; import and threshold refuse without it.

## The audit (proposal §5.3, C-7, C-13)

Only after the real test T4 runs exist, with the frozen gold, the tag `gold-v1` and the release lock (devset `v1`, at least 200 units):

```bash
crl-bench audit sample --matrix test-t4          # key (git-ignored) + data/manifests/audit-v1.json
crl-bench audit export --rater R1                # annotation/audit/packet-R1.md (git-ignored) + two blank sheets
crl-bench audit import --rater R1                # validate (R2: exactly the double list); key sha checked
crl-bench audit report                           # runs/reports/audit-v1.md: unblinded aggregates, kappa, verifier validation
```

The audit validates τ; it never changes it. Ruthvik does not open the key until both sheets are imported.

## Who opens what

See `annotation/README.md` section 5: before the freeze tag Anish does not open `annotation/verifier/`, `annotation/audit/`,
`runs/verifier/`, `reports/score-t4-*` or `reports/verifier-threshold-*`.
