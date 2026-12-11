---
name: figure-regen
description: Regenerate the paper's figures, tables and number macros from the experiment results, optionally after changing a figure's style or the analysis. Use when asked to "update the figures", "redo the plots", change a chart, or after new results come in.
---

# figure-regen

## Steps

1. If the user wants a visual change (colours, labels, size, a new panel), edit `src/citeaudit/figures.py` only. Figures must read from `results/summary.json`, never from hard-coded numbers.
2. If the user wants a new number or table, add it in `src/citeaudit/analyze.py` (`write_numbers_tex` / `write_main_table`) so it lands in `paper/numbers.tex` or `paper/tables/`.
3. Regenerate from the cache (no API calls):
   ```
   python scripts/run_all.py --config configs/experiment.yaml --offline --from analyze
   ```
4. Open `paper/figures/*.png` and look at every figure: check that labels are readable, nothing overlaps, and the legend matches the bars. Fix and re-run until it does.
5. Report which files changed. If a number the paper text quotes moved, say so, so the user can re-read that sentence.
