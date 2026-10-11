# Audit protocol: 60 remediation plans

Purpose (proposal section 5.3): rate whether T4 plans address the deficiency, are correct under
the guidance they cite, and could be acted on, and flag unsupported or incorrect claims. The audit
also validates the verifier threshold that was locked on the dev set beforehand (D-007); it never
changes that threshold.

Order: the threshold lock exists first, then `crl-bench audit sample` (test gold frozen and
tagged, C2). Rater 1 (Ruthvik) rates all 60 plans, rater 2 (Anish) the double list of 20, from the
packet `annotation/audit/packet-<rater>.md` (git-ignored, never committed). Plans are numbered
`audit-01` ... `audit-60`; that id is all you see and all the sheets use. Do not try to find out
which model or condition made a plan; the key file stays closed until both sheets are imported.

## What a plan shows

The deficiency quote, the FDA's explicit requests (numbered from 0, the numbers the actions use
in "addresses requests"), the supplied passages (in a display order that differs per plan), the
plan status, the actions (basis, cited passage ids, requests addressed), assumptions and missing
information.

## Plan questions (`annotation/audit-plans-<rater>.csv`, answers `yes`, `partly`, `no`)

- `addresses`: does the plan address the deficiency?
- `correct_under_cited`: is the plan correct under the guidance it cites? Judge against the shown
  passages and your own regulatory knowledge, and answer `no` if a cited passage does not say what
  the plan relies on.
- `actionable`: could a regulatory team act on the plan as written?

## Action flags (`annotation/audit-actions-<rater>.csv`, one row per action, `true` or `false`)

- `unsupported_claim`: some claim of the action is not stated in, or directly entailed by, a
  passage the action cites (an uncited action with a substantive claim is unsupported).
- `incorrect_claim`: some claim of the action is wrong (whether or not it is cited).

## Process

1. `crl-bench audit export --rater R1` (or R2) writes the packet and blank sheets. Re-exporting
   keeps answers you already typed.
2. Rate each plan on its own; do not consult the verifier or any model output. A packet may hold
   several plans for the same deficiency (made by different runs); no two sit next to each other
   where that can be avoided, and each is rated independently, without comparing it to the others.
3. `crl-bench audit import --rater R` checks the sheets: every plan (R2: exactly the double
   list), every action row, values in the allowed sets, and the key's sha256 against the manifest.
4. `crl-bench audit report` unblinds through the key and writes `runs/reports/audit-v1.md`
   (aggregates only; git-ignored until the release).
