## What changed
<!-- one or two sentences -->

## Evidence
<!-- test output, metrics, screenshots -->

## Reproduce
```bash
make verify
# plus any command that exercises this change
```

## Protocol impact
- [ ] No effect on annotation, metrics, data, or hypotheses
- [ ] Changes the evaluation protocol: amendment added to `protocols/decisions.md`

## Reviewer checklist (Anish)
- [ ] `make verify` passes on a fresh checkout
- [ ] Behavior matches the description on the repro command
- [ ] Bugs filed as issues with input ID, expected vs actual, command
