---
name: lit-search
description: Search Semantic Scholar for papers on a topic and write verified BibTeX entries (with abstracts) for them. Use when asked to find related work, "find papers about X", or build a bibliography; every entry comes from a real database record, so nothing is invented.
---

# lit-search

## Steps

1. Turn the user's request into 1-3 short search queries (keywords, not sentences).
2. For each query, run:
   ```
   python -m citeaudit.lit_search "<query>" --limit 15 --out lit.bib
   ```
   (use a different `--out` per query, then merge, dropping duplicate titles).
3. Read the titles and abstracts it prints. Keep only papers that are actually relevant, and tell the user in one line per paper why it is relevant, based on its abstract.
4. Add the kept entries to the paper's `.bib` only if the user asks.
5. When the user writes a sentence citing one of these papers, check the claim against the abstract in the entry's `abstract` field; if the abstract does not support it, say so.

## Rules

- Never write a BibTeX entry by hand or from memory. Every entry must come from this tool or another database record.
- If a search returns nothing useful, say so instead of filling the gap.
