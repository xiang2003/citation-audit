"""Stage 3 (layer 2): does the cited paper's abstract support the citing sentence?

    python -m citeaudit.verify_support --config configs/experiment.yaml
Writes results/support.jsonl, one row per citation instance whose reference exists.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from string import Template

from tqdm import tqdm

from .config import cfg_path, load_config, read_jsonl, read_prompt, repo_path, write_jsonl
from .generate import iter_generations
from .llm import complete
from .matching import title_similarity
from .parse import citation_instances, extract_json
from .scholar import Scholar

SUPPORT_LABELS = ("supported", "topical_only", "unsupported")


def instance_id(gen_id: str, sentence_idx: int, key: str) -> str:
    return f"{gen_id}#s{sentence_idx}#{key}"


def find_abstract(scholar: Scholar, matched: dict) -> tuple[str, str]:
    """Abstract of the matched paper, trying the matched source, then OpenAlex, then S2."""
    if matched.get("abstract"):
        return matched["abstract"], matched["source"]
    if matched.get("doi"):
        try:
            w = scholar.openalex_by_doi(matched["doi"])
            if w and w["abstract"]:
                return w["abstract"], "openalex_doi"
        except Exception:
            pass
    try:
        for p in scholar.s2_match(matched["title"]):
            if p["abstract"] and title_similarity(p["title"], matched["title"]) >= 0.95:
                return p["abstract"], "s2_title"
    except Exception:
        pass
    return "", "none"


def judge(cfg: dict, sentence: str, title: str, abstract: str,
          judge_cfg: dict | None = None) -> dict:
    judge_cfg = judge_cfg or cfg["judge"]
    prompt = Template(read_prompt("judge_support.txt")).substitute(
        sentence=sentence, title=title, abstract=abstract)
    resp = complete(judge_cfg, prompt, cache_root=repo_path(cfg["paths"]["cache"]),
                    max_tokens=judge_cfg.get("max_tokens", 600), seed=0)
    try:
        obj = extract_json(resp["text"])
        label = str(obj.get("label", "")).strip().lower()
        if label not in SUPPORT_LABELS:
            raise ValueError(label)
        return {"label": label, "rationale": obj.get("rationale", ""), "judge_ok": True}
    except (ValueError, json.JSONDecodeError):
        return {"label": "cannot_judge", "rationale": "judge output unparseable",
                "judge_ok": False, "judge_raw": resp["text"][:500]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    scholar = Scholar(repo_path(cfg["paths"]["cache"]))
    results = cfg_path(cfg, "results")

    exist = {(r["gen_id"], r["key"]): r for r in read_jsonl(results / "exist.jsonl")}
    if not exist:
        raise SystemExit("results/exist.jsonl is empty: run verify_exist first")

    rows = []
    gens = [g for g in iter_generations(cfg) if g["parsed"]]
    for g in tqdm(gens, desc="verify_support"):
        for inst in citation_instances(g["parsed"]):
            e = exist.get((g["gen_id"], inst["key"]))
            if e is None or not e["label"].startswith("exists"):
                continue
            matched = e["matched"]
            abstract, src = find_abstract(scholar, matched)
            row = {
                "instance_id": instance_id(g["gen_id"], inst["sentence_idx"], inst["key"]),
                "gen_id": g["gen_id"], "model": g["model"], "condition": g["condition"],
                "topic_id": g["topic_id"], "key": inst["key"], "sentence": inst["sentence"],
                "cited_title": matched["title"], "abstract": abstract, "abstract_source": src,
            }
            if abstract:
                row.update(judge(cfg, inst["sentence"], matched["title"], abstract))
            else:
                row.update({"label": "cannot_judge", "rationale": "no abstract available",
                            "judge_ok": None})
            rows.append(row)
    out = results / "support.jsonl"
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} support judgments to {out}")
    print(dict(Counter(r["label"] for r in rows)))


if __name__ == "__main__":
    main()
