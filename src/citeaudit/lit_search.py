"""Literature search to BibTeX (the `lit-search` skill).

    python -m citeaudit.lit_search "citation hallucination detection" --limit 15 --out lit.bib

Every entry comes from a Semantic Scholar record, so it exists by construction;
the abstract is kept in the `abstract` field so claims can be checked before citing.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .config import repo_path
from .scholar import Scholar


def bib_key(rec: dict) -> str:
    first = (rec["authors"][0].split()[-1] if rec["authors"] else "anon")
    word = next((w for w in re.findall(r"[A-Za-z]+", rec["title"]) if len(w) > 3), "paper")
    return re.sub(r"[^A-Za-z0-9]", "", f"{first}{rec['year'] or ''}{word}").lower()


def to_bibtex(rec: dict, key: str) -> str:
    def esc(s: str) -> str:
        return (s or "").replace("{", "").replace("}", "")
    fields = [("title", "{" + esc(rec["title"]) + "}"), ("author", " and ".join(rec["authors"])),
              ("year", str(rec["year"] or "")), ("journal", esc(rec["venue"]) or "arXiv"),
              ("doi", rec.get("doi") or ""), ("abstract", esc(rec["abstract"]))]
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields if v)
    return f"@article{{{key},\n{body}\n}}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query")
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--out", default="lit.bib")
    args = ap.parse_args(argv)
    recs = Scholar(repo_path("data/cache")).s2_search(args.query, limit=args.limit)
    seen, out = set(), []
    for r in recs:
        key = bib_key(r)
        while key in seen:
            key += "x"
        seen.add(key)
        out.append(to_bibtex(r, key))
    Path(args.out).write_text("\n\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(out)} entries -> {args.out}")
    for r in recs:
        print(f"- {r['year']}  {r['title']}  ({', '.join(r['authors'][:2])})")


if __name__ == "__main__":
    main()
