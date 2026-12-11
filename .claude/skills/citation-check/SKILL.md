---
name: citation-check
description: Check every citation in a LaTeX paper in two layers - does the cited paper exist with the right first author and year (Semantic Scholar, Crossref, OpenAlex), and does its abstract support the sentence that cites it. Use before submitting a paper, after AI-assisted writing of a related-work section, or when asked to "check my references / citations / bib".
---

# citation-check

Runs the same two-layer audit the paper studies, on any `.tex` + `.bib` pair.

## Steps

1. Find the paper's main `.tex` file and its `.bib` file. Ask the user if there are several.
2. From the repository root, run layer 1 (existence and metadata):
   ```
   python -m citeaudit.check_bib <paper.tex> <refs.bib> --out citation_report.md
   ```
3. If a judge model is available (Ollama running, or Claude credentials), add layer 2:
   ```
   python -m citeaudit.check_bib <paper.tex> <refs.bib> --judge-config configs/experiment.yaml --out citation_report.md
   ```
4. Read `citation_report.md` and report to the user, grouped by severity:
   - **missing from .bib**, **fabricated**: the reference could not be found at all. Never "fix" these by inventing metadata; ask the user for the source or remove the citation.
   - **unresolved**: a similar title exists; show the closest record and let the user decide.
   - **exists_metadata_error**: show the wrong field next to the database value.
   - **unsupported / topical_only**: quote the sentence and the judge's rationale; the user should re-read the paper, since the judge only sees the abstract.
5. Do not edit the `.bib` or `.tex` unless the user asks. When asked, change only the entries the report flagged.

## Notes

- All lookups are cached under `data/cache/`, so re-running is free.
- Set `S2_API_KEY` / `OPENALEX_API_KEY` for higher rate limits.
- The judge sees only abstracts: "topical_only" is a prompt to check the full text, not proof of a wrong citation.
