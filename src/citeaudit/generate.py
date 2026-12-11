"""Stage 1: retrieve candidates (retrieval condition) and generate related-work paragraphs.

    python -m citeaudit.generate --config configs/experiment.yaml [--models a,b] [--topics 10]
"""

from __future__ import annotations

import argparse
import hashlib
from string import Template

from tqdm import tqdm

from .config import (cfg_path, enabled_models, load_config, load_topics, read_json,
                     read_prompt, repo_path, safe_name, write_json)
from .llm import complete
from .parse import parse_generation
from .scholar import Scholar


def retrieve_candidates(cfg: dict, scholar: Scholar, topic: dict) -> list[dict]:
    """Top-k search results that have an abstract, saved for inspection.

    Source is `retrieval.source`: "openalex" (works without a key) or "s2"
    (its search endpoint is usually rate-limited without S2_API_KEY).
    """
    k = cfg["retrieval"]["top_k"]
    source = cfg["retrieval"].get("source", "openalex")
    out = cfg_path(cfg, "retrieval") / f"{topic['id']}_{source}_k{k}.json"
    if source == "s2":
        results = scholar.s2_search(topic["topic"], limit=min(100, 2 * k))
    elif source == "openalex":
        results = scholar.openalex_search(topic["topic"], rows=min(100, 2 * k), with_abstract=True)
    else:
        raise ValueError(f"unknown retrieval source {source!r}")
    cands = [r for r in results if r["title"] and r["abstract"]][:k]
    for i, c in enumerate(cands, 1):
        c["key"] = f"R{i}"
    write_json(out, {"topic": topic, "candidates": cands})
    return cands


def candidates_block(cands: list[dict], abstract_chars: int) -> str:
    lines = []
    for c in cands:
        abstract = c["abstract"]
        if len(abstract) > abstract_chars:
            abstract = abstract[:abstract_chars].rsplit(" ", 1)[0] + " ..."
        lines += [f"[{c['key']}] {c['title']}",
                  f"Authors: {'; '.join(c['authors'][:6])}",
                  f"Year: {c['year']} | Venue: {c['venue'] or 'n/a'}",
                  f"Abstract: {abstract}", ""]
    return "\n".join(lines).strip()


def build_prompt(cfg: dict, condition: str, topic: dict, cands: list[dict] | None) -> str:
    n = cfg["generation"]["n_citations"]
    if condition == "closed":
        return Template(read_prompt("generate_closed.txt")).substitute(
            topic=topic["topic"], n_citations=n)
    if condition == "retrieval":
        return Template(read_prompt("generate_retrieval.txt")).substitute(
            topic=topic["topic"], n_citations=n,
            candidates=candidates_block(cands or [], cfg["retrieval"]["abstract_chars"]))
    raise ValueError(condition)


REPAIR = ("\n\nYour previous answer could not be used because it was not a valid JSON "
          "object in the required format. Your previous answer was:\n\n{raw}\n\n"
          "Return only the corrected JSON object.")


def generate_one(cfg: dict, model: dict, condition: str, topic: dict, scholar: Scholar) -> dict:
    cache_root = repo_path(cfg["paths"]["cache"])
    cands = retrieve_candidates(cfg, scholar, topic) if condition == "retrieval" else None
    prompt = build_prompt(cfg, condition, topic, cands)
    gen = cfg["generation"]
    resp = complete(model, prompt, cache_root=cache_root, max_tokens=gen["max_tokens"],
                    seed=gen["seed"])
    parsed, problems = parse_generation(resp["text"])
    repaired = False
    if parsed is None or "empty_output" in problems:
        resp2 = complete(model, prompt + REPAIR.format(raw=resp["text"][:6000]),
                         cache_root=cache_root, max_tokens=gen["max_tokens"], seed=gen["seed"])
        parsed2, problems2 = parse_generation(resp2["text"])
        if parsed2 is not None and "empty_output" not in problems2:
            resp, parsed, problems, repaired = resp2, parsed2, problems2, True
    return {
        "gen_id": f"{model['name']}/{condition}/{topic['id']}",
        "model": model["name"], "model_id": model["model"], "backend": model["backend"],
        "condition": condition, "topic_id": topic["id"], "topic": topic["topic"],
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "candidate_keys": [c["key"] for c in cands] if cands else None,
        "raw": resp["text"], "meta": resp.get("meta", {}),
        "parsed": parsed, "problems": problems, "repaired": repaired,
    }


def generation_path(cfg: dict, gen_id: str):
    model, cond, tid = gen_id.split("/")
    return cfg_path(cfg, "generations") / safe_name(model) / cond / f"{tid}.json"


def iter_generations(cfg: dict):
    root = cfg_path(cfg, "generations")
    for p in sorted(root.glob("*/*/*.json")):
        yield read_json(p)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", help="comma-separated model names (default: all enabled)")
    ap.add_argument("--topics", type=int, help="override n_topics")
    ap.add_argument("--conditions", help="comma-separated subset of conditions")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.topics:
        cfg["n_topics"] = args.topics
    models = enabled_models(cfg, args.models.split(",") if args.models else None)
    conditions = args.conditions.split(",") if args.conditions else cfg["conditions"]
    topics = load_topics(cfg)
    scholar = Scholar(repo_path(cfg["paths"]["cache"]))

    jobs = [(m, c, t) for m in models for c in conditions for t in topics]
    n_problem, failed = 0, []
    for model, cond, topic in tqdm(jobs, desc="generate"):
        gen_id = f"{model['name']}/{cond}/{topic['id']}"
        try:
            rec = generate_one(cfg, model, cond, topic, scholar)
        except Exception as e:  # e.g. quota or server down: skip, a re-run resumes from cache
            failed.append(gen_id)
            tqdm.write(f"  FAILED {gen_id}: {type(e).__name__}: {str(e)[:200]}")
            continue
        write_json(generation_path(cfg, rec["gen_id"]), rec)
        if rec["parsed"] is None:
            n_problem += 1
            tqdm.write(f"  unparseable output: {rec['gen_id']}")
    print(f"generated {len(jobs) - len(failed)}/{len(jobs)} paragraphs ({n_problem} unparseable) "
          f"for {len(models)} model(s) x {len(conditions)} condition(s) x {len(topics)} topic(s)")
    if failed:
        raise SystemExit(f"{len(failed)} generation(s) failed; fix the cause and re-run "
                         "(finished ones are cached and not repeated)")


if __name__ == "__main__":
    main()
