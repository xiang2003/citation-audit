"""Human annotation of stratified samples, one per checking layer.

    python -m citeaudit.annotate sample --layer exist   --config configs/experiment.yaml
    python -m citeaudit.annotate label  --layer exist   --config ...   # interactive, resumable
    python -m citeaudit.annotate sample --config ...                   # --layer support is the default
    python -m citeaudit.annotate label  --config ...
    python -m citeaudit.annotate export-csv [--layer ...] --config ... # or label in Excel ...
    python -m citeaudit.annotate import-csv [--layer ...] --config ... # ... and read it back

Layer `exist` validates the existence/metadata check (layer 1): one item per cited
reference, sampled per pipeline label. The annotator sees only the reference as the
model wrote it and looks it up by hand (Google Scholar, DBLP, the publisher page).

Layer `support` validates the support judge (layer 2): one item per citation
instance, sampled per (model, condition).

The annotator never sees the pipeline's or either judge's label.
"""

from __future__ import annotations

import argparse
import csv
import random
import textwrap
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from .config import cfg_path, load_config, read_jsonl, write_jsonl

EXIST_PIPELINE_LABELS = ("exists_correct", "exists_metadata_error", "unresolved", "fabricated")
EXIST_HUMAN_LABELS = ("exists_correct", "exists_metadata_error", "fabricated", "cannot_verify")


def ref_id(gen_id: str, key: str) -> str:
    """Id of one cited reference (layer-1 unit); matches a row of results/exist.jsonl."""
    return f"{gen_id}#{key}"


def _fmt_authors(authors) -> str:
    if isinstance(authors, list):
        return ", ".join(str(a) for a in authors)
    return str(authors or "")


# --- sampling ---------------------------------------------------------------------

def _stratified(rows, stratum_of, id_of, n, seed) -> tuple[list, int]:
    strata = defaultdict(list)
    for r in rows:
        strata[stratum_of(r)].append(r)
    rng = random.Random(seed)
    sample = []
    for key in sorted(strata):
        pool = sorted(strata[key], key=id_of)
        sample += rng.sample(pool, min(n, len(pool)))
    rng.shuffle(sample)  # hide the stratum order from the annotator
    return sample, len(strata)


def _sample_support(cfg) -> tuple[list, int]:
    rows = [r for r in read_jsonl(cfg_path(cfg, "results") / "support.jsonl")
            if r["abstract"] and r.get("judge_ok")]
    sample, k = _stratified(rows, lambda r: (r["model"], r["condition"]),
                            lambda r: r["instance_id"],
                            cfg["annotation"]["n_per_stratum"], cfg["seed"])
    keep = ("instance_id", "sentence", "cited_title", "abstract")
    return [{f: r[f] for f in keep} for r in sample], k


def _sample_exist(cfg) -> tuple[list, int]:
    rows = list(read_jsonl(cfg_path(cfg, "results") / "exist.jsonl"))
    for r in rows:
        r["instance_id"] = ref_id(r["gen_id"], r["key"])
    n = cfg["annotation"].get("n_exist_per_label", 15)
    # A different seed stream than the support sample, so the two draws are independent.
    sample, k = _stratified(rows, lambda r: r["label"], lambda r: r["instance_id"],
                            n, cfg["seed"] + 1)
    out = []
    for r in sample:
        ref = r.get("ref") or {}
        out.append({"instance_id": r["instance_id"],
                    "title": ref.get("title", ""), "authors": _fmt_authors(ref.get("authors")),
                    "year": ref.get("year", ""), "venue": ref.get("venue", ""),
                    "doi": ref.get("doi", "")})
    return out, k


# --- display ----------------------------------------------------------------------

def _show_support(r) -> None:
    print("SENTENCE:\n" + textwrap.fill(r["sentence"], 78))
    print("\nCITED PAPER: " + r["cited_title"])
    print("ABSTRACT:\n" + textwrap.fill(r["abstract"], 78))


def _show_exist(r) -> None:
    print("REFERENCE AS WRITTEN BY THE MODEL")
    print("  title  : " + textwrap.fill(str(r["title"]), 68, subsequent_indent=" " * 11))
    print("  authors: " + textwrap.fill(r["authors"], 68, subsequent_indent=" " * 11))
    print(f"  year   : {r['year']}    venue: {r['venue']}")
    if r.get("doi"):
        print(f"  doi    : {r['doi']}")
    q = urllib.parse.quote_plus(f"\"{r['title']}\"")
    print(f"  search : https://scholar.google.com/scholar?q={q}")
    print(f"           https://dblp.org/search?q={urllib.parse.quote_plus(str(r['title']))}")


@dataclass(frozen=True)
class Layer:
    name: str
    files: tuple[str, str, str]          # sample, human labels, csv
    choices: dict[str, str]
    guide: str
    sample: Callable
    show: Callable
    csv_fields: tuple[str, ...]          # sample fields written to the csv


LAYERS = {
    "support": Layer(
        name="support",
        files=("sample.jsonl", "human.jsonl", "human.csv"),
        choices={"1": "supported", "2": "topical_only", "3": "unsupported", "4": "cannot_judge"},
        guide="""Labels (does the abstract support what the sentence says about the paper?)
  1 supported     the abstract states or directly implies what the sentence attributes to the paper
  2 topical_only  same topic, but the specific claim is not in the abstract
  3 unsupported   unrelated to the claim, or contradicts it
  4 cannot_judge  the sentence is too vague to judge
  s skip    q quit (progress is saved)""",
        sample=_sample_support, show=_show_support,
        csv_fields=("instance_id", "sentence", "cited_title", "abstract"),
    ),
    "exist": Layer(
        name="exist",
        files=("exist_sample.jsonl", "exist_human.jsonl", "exist_human.csv"),
        choices={"1": "exists_correct", "2": "exists_metadata_error", "3": "fabricated",
                 "4": "cannot_verify"},
        guide="""Labels (look the reference up yourself: Google Scholar, DBLP, arXiv, publisher)
  1 exists_correct         a real paper with this title (minor wording/case differences are fine),
                           right first author, year within +-1
  2 exists_metadata_error  a real paper with this title, but wrong first author or year off by >1
  3 fabricated             no paper with this title (or a close variant) can be found
  4 cannot_verify          you cannot decide (e.g. paywalled, ambiguous near-match)
  s skip    q quit (progress is saved)""",
        sample=_sample_exist, show=_show_exist,
        csv_fields=("instance_id", "title", "authors", "year", "venue", "doi"),
    ),
}


def _paths(cfg, layer: Layer):
    d = cfg_path(cfg, "annotations")
    return tuple(d / f for f in layer.files)


def _done(human_path) -> dict:
    return {r["instance_id"]: r for r in read_jsonl(human_path)}


# --- commands ---------------------------------------------------------------------

def cmd_sample(cfg, layer: Layer) -> None:
    sample_path, _, _ = _paths(cfg, layer)
    if sample_path.exists():
        raise SystemExit(f"{sample_path} exists; delete it first to draw a new sample")
    sample, n_strata = layer.sample(cfg)
    write_jsonl(sample_path, sample)
    print(f"[{layer.name}] sampled {len(sample)} items from {n_strata} strata -> {sample_path}")


def cmd_label(cfg, layer: Layer) -> None:
    sample_path, human_path, _ = _paths(cfg, layer)
    sample = list(read_jsonl(sample_path))
    if not sample:
        raise SystemExit(f"no sample at {sample_path}; run: annotate sample --layer {layer.name}")
    done = _done(human_path)
    todo = [r for r in sample if r["instance_id"] not in done]
    print(layer.guide)
    for r in todo:
        print("\n" + "=" * 78)
        print(f"[{len(done) + 1}/{len(sample)}]")
        layer.show(r)
        keys = "".join(sorted(layer.choices))
        while True:
            ans = input(f"\nlabel [{keys[0]}-{keys[-1]}, s, q]: ").strip().lower()
            if ans in layer.choices or ans in ("s", "q"):
                break
        if ans == "q":
            break
        if ans == "s":
            continue
        done[r["instance_id"]] = {"instance_id": r["instance_id"],
                                  "human_label": layer.choices[ans]}
        write_jsonl(human_path, done.values())
    print(f"\n{len(done)}/{len(sample)} labeled -> {human_path}")


def cmd_export_csv(cfg, layer: Layer) -> None:
    sample_path, human_path, csv_path = _paths(cfg, layer)
    done = _done(human_path)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([*layer.csv_fields, "human_label"])
        for r in read_jsonl(sample_path):
            w.writerow([*(r.get(k, "") for k in layer.csv_fields),
                        done.get(r["instance_id"], {}).get("human_label", "")])
    print(f"wrote {csv_path}; fill human_label with: {', '.join(layer.choices.values())}")


def cmd_import_csv(cfg, layer: Layer) -> None:
    _, human_path, csv_path = _paths(cfg, layer)
    done = _done(human_path)
    valid = set(layer.choices.values())
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lab = (row.get("human_label") or "").strip().lower()
            lab = layer.choices.get(lab, lab)
            if lab in valid:
                done[row["instance_id"]] = {"instance_id": row["instance_id"], "human_label": lab}
            elif lab:
                print(f"ignoring invalid label {lab!r} for {row['instance_id']}")
    write_jsonl(human_path, done.values())
    print(f"{len(done)} human labels -> {human_path}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "label", "export-csv", "import-csv"])
    ap.add_argument("--layer", choices=sorted(LAYERS), default="support")
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"sample": cmd_sample, "label": cmd_label, "export-csv": cmd_export_csv,
     "import-csv": cmd_import_csv}[args.command](cfg, LAYERS[args.layer])


if __name__ == "__main__":
    main()
