---
name: results-audit
description: Verify that every result number in the paper is produced by the pipeline, not typed by hand - regenerate all results from the cache, then flag literal numbers and undefined result macros in the LaTeX. Use before submitting, after editing the paper's text, or when asked "are all the numbers in the paper reproducible?".
---

# results-audit

## Steps

1. Regenerate every result from cached responses only (no API calls, no keys needed):
   ```
   python scripts/run_all.py --config configs/experiment.yaml --offline
   ```
   If this fails with `CacheMiss`, some result was never produced by the pipeline: report which stage and stop.
2. Check that the regenerated files did not change, which proves the committed numbers match the pipeline:
   ```
   git status --short results/ paper/numbers.tex paper/tables/ paper/figures/
   ```
   Any modified file means the paper was built from stale results: show `git diff` for it.
3. Scan the paper text for hand-typed results:
   ```
   python -m citeaudit.audit_numbers paper/main.tex
   ```
   For each flagged line, either replace the number with the matching macro from `paper/numbers.tex`, or, if it is not a result (a hyperparameter, a year, a count of topics fixed by design), tell the user and leave it.
4. Report: stages re-run, files changed (if any), and each flagged line with the suggested macro.

## Notes

- Macro names follow `<Condition><Metric>`, e.g. `\ClosedPctFabricated`, with `Lo` / `Hi` suffixes for the 95% CI.
- Never edit `paper/numbers.tex` or `paper/tables/*.tex` by hand: they are overwritten on every run.
