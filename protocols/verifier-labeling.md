# Verifier labeling protocol (dev set)

Purpose: human labels for the units of the verifier dev set (decision D-007). The labels fit the
support threshold of the verifier; they are never shown to the verifier and never used for the
60-plan audit (a different sample). Rater 1 (Ruthvik) labels every unit; rater 2 (Anish) labels
the 20% overlap list, only after he has returned his A2 export (`annotation/README.md` section
5). Each rater works from the packet written by `crl-bench verify devset export` (git-ignored,
never committed) and fills the sheet `annotation/verifier-dev-labels-<devset>-<rater>.csv`
(`unit_id,label,rule`).

## What you see, and what you must not use

A unit shows the deficiency quote, one action of a remediation plan, one claim of that action
(highlighted), and the passages that action cites. Units are numbered `U001`, `U002`, ... in your own order; that number is the only id you see
and the one the sheet uses (the real ids are never shown, so neither condition nor basis can be
looked up). Label from these alone. Do not consult the
verifier, other passages, the rest of the letter, or what you think the guidance says. The
packet deliberately hides which model, condition, trial, basis or score a unit has; do not try
to find out.

## Labels

- **supported**: every factual or regulatory content of the claim is stated in, or directly
  entailed by, at least one shown passage. A generic step ("submit the data") is supported only
  if a passage requires or recommends it.
- **not_supported**: anything else, including when a passage is merely on the same topic.
- **unclear**: a shown passage is cut off so that you cannot tell, or the claim is ambiguous
  (rule V3). Unclear units are excluded from the threshold fit and counted.

Put the rule that decided the label in the `rule` column (V1 to V5); leave it blank only when
no rule applies. An `unclear` label must carry rule V3.

## Rules and synthetic examples

All examples are invented. "P" is the shown passage.

- **V1, the claim restates the passage.**
  P: "A stability study must cover at least three batches." Claim: "Run the stability study on
  three batches." Label: supported.
- **V2, on-topic but not entailed.**
  P: "Stability studies are described in section 4." Claim: "Run the stability study on three
  batches." Label: not_supported (the passage names the topic, not the requirement).
- **V3, truncated or ambiguous.**
  P: "The applicant must submit the validation report for ..." (cut off). Claim: "Submit the
  validation report for the assay." Label: unclear.
- **V4, a generic step with no requirement behind it.**
  P: "Data integrity expectations apply to all records." Claim: "Submit the data." Label:
  not_supported (no passage requires or recommends submitting these data).
- **V5, partly supported.**
  P: "Dissolution testing is required for the tablet." Claim: "Run dissolution testing and
  report it within 30 days." Label: not_supported (the 30-day part is not in P; one unsupported
  part makes the claim not supported).

## Process

1. `crl-bench verify devset export --devset <label> --rater R1` (or R2) writes the packet and a
   sheet with blank labels. Re-exporting keeps labels you already typed.
2. Label in a spreadsheet editor. Both raters label before any verifier score on the dev set is
   computed or shown; `verify threshold` refuses unless R1 is complete.
3. `crl-bench verify devset import --devset <label> --rater R` checks the sheet: every unit
   present, nothing extra (R2: exactly the overlap list), labels in the set, rules V1 to V5.
4. Commit the sheet (ids and labels only). Never commit a packet.

## The salt (Ruthvik)

Your unit numbers `U001`... come from a shuffle keyed by a secret written once, when the dev set is drawn, to
`annotation/verifier/salt-<devset>.txt` (git-ignored; only its sha256 is committed, in the dev-set manifest). Without that file the
number-to-unit mapping cannot be rebuilt: `verify devset import` and `verify threshold` refuse, and re-exporting would number the units
differently. **Back the file up outside git** (for example a password manager or an encrypted drive) the moment the draw is made, and
never commit it, paste it, or send it to a rater.
