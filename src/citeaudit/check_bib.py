"""Two-layer citation check for any LaTeX paper (the `citation-check` skill).

    python -m citeaudit.check_bib paper/main.tex paper/references.bib [--judge-config configs/experiment.yaml]

Layer 1 checks that every cited BibTeX entry exists (Semantic Scholar, Crossref,
OpenAlex) with the right first author and year. Layer 2 (only with
--judge-config) asks the configured judge whether the cited paper's abstract
supports each sentence that cites it. Writes a Markdown report.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .config import load_config, repo_path
from .matching import lookup
from .scholar import Scholar
from .verify_support import find_abstract, judge

_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", re.S)
_FIELD = re.compile(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", re.S)
_CITE = re.compile(r"\\(?:cite|citep|citet|citealp|citeauthor|parencite|textcite)\*?"
                   r"(?:\[[^\]]*\])*\{([^}]*)\}")


def parse_bib(text: str) -> dict[str, dict]:
    entries = {}
    for kind, key, body in _ENTRY.findall(text + "\n"):
        if kind.lower() in ("comment", "string", "preamble"):
            continue
        fields = {}
        for name, val in _FIELD.findall(body):
            val = val.strip()
            if val[:1] in "{\"":
                val = val[1:-1]
            fields[name.lower()] = re.sub(r"[{}]", "", re.sub(r"\s+", " ", val)).strip()
        authors = [a.strip() for a in re.split(r"\s+and\s+", fields.get("author", "")) if a.strip()]
        entries[key] = {"key": key, "title": fields.get("title", ""), "authors": authors,
                        "year": fields.get("year"), "venue": fields.get("journal")
                        or fields.get("booktitle", ""), "doi": fields.get("doi")}
    return entries


def cite_contexts(tex: str) -> dict[str, list[str]]:
    """Sentence(s) around every \\cite{key}."""
    body = re.sub(r"(?<!\\)%.*", "", tex)
    body = body.split("\\begin{document}", 1)[-1]
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\\])", re.sub(r"\s+", " ", body))
    ctx: dict[str, list[str]] = {}
    for s in sentences:
        for group in _CITE.findall(s):
            for key in (k.strip() for k in group.split(",")):
                if key:
                    ctx.setdefault(key, []).append(s.strip()[:600])
    return ctx


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tex")
    ap.add_argument("bib")
    ap.add_argument("--judge-config", help="config whose `judge` model runs layer 2")
    ap.add_argument("--out", default="citation_report.md")
    args = ap.parse_args(argv)

    verif = {"title_match": 0.90, "title_partial": 0.75, "year_tolerance": 1}
    cfg = load_config(args.judge_config) if args.judge_config else None
    if cfg:
        verif = cfg["verification"]
    scholar = Scholar(repo_path(cfg["paths"]["cache"] if cfg else "data/cache"))

    bib = parse_bib(Path(args.bib).read_text(encoding="utf-8"))
    ctx = cite_contexts(Path(args.tex).read_text(encoding="utf-8"))

    lines = [f"# Citation report for `{args.tex}`", "",
             "| Key | Existence | Title sim. | Metadata errors | Support |",
             "|---|---|---|---|---|"]
    details, n_bad = [], 0
    for key in sorted(ctx):
        ref = bib.get(key)
        if ref is None:
            lines.append(f"| `{key}` | **missing from .bib** | | | |")
            n_bad += 1
            continue
        res = lookup(scholar, ref, verif)
        support = "not checked"
        if cfg and res["label"].startswith("exists"):
            abstract, _ = find_abstract(scholar, res["matched"])
            if abstract:
                labels = [judge(cfg, s, res["matched"]["title"], abstract) for s in ctx[key]]
                support = ", ".join(l["label"] for l in labels)
                for s, l in zip(ctx[key], labels):
                    if l["label"] != "supported":
                        details.append(f"- `{key}` ({l['label']}): {s}\n  - judge: {l.get('rationale', '')}")
            else:
                support = "no abstract"
        bad = res["label"] != "exists_correct" or "unsupported" in support
        n_bad += bad
        lines.append(f"| `{key}` | {'**' if bad else ''}{res['label']}{'**' if bad else ''} | "
                     f"{res['title_sim']:.2f} | {', '.join(res['metadata_errors']) or '-'} | {support} |")
        if res["label"] != "exists_correct" and res.get("closest"):
            c = res["closest"]
            details.append(f"- `{key}`: closest record \"{c['title']}\" "
                           f"({', '.join(c['authors'][:3])}, {c['year']}, {c['source']})")
    unused = sorted(set(bib) - set(ctx))
    if unused:
        lines += ["", f"Entries in the .bib that are never cited: {', '.join(unused)}"]
    if details:
        lines += ["", "## Details", ""] + details
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(ctx)} cited keys, {n_bad} need attention -> {args.out}")


if __name__ == "__main__":
    main()
