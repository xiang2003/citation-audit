"""Stage 2 (layer 1): existence and metadata check for every cited reference.

    python -m citeaudit.verify_exist --config configs/experiment.yaml
Writes results/exist.jsonl, one row per (generation, reference key).

A lookup whose source failed (e.g. Semantic Scholar answering 429 without a key)
is labelled `unresolved`, and the failed response is not cached. Left alone, the
label would then depend on how busy the API was during the run. So rows with a
failed source are retried in extra passes (`verification.retry_passes`, waiting
`verification.retry_wait_s` between them), and any that still fail are reported.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from typing import Callable

from tqdm import tqdm

from .cache import offline
from .config import cfg_path, load_config, repo_path, write_jsonl
from .generate import iter_generations
from .matching import lookup
from .parse import citation_instances
from .scholar import Scholar


def has_source_error(result: dict) -> bool:
    return any(":error:" in q for q in result.get("sources_queried", []))


def check_refs(items: list[dict], lookup_fn: Callable[[dict], dict], passes: int = 3,
               wait_s: float = 60.0, sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Look up every item's `ref`, then retry the ones whose lookup hit a source error.

    Each item is a dict with a `ref`; the lookup result is merged into it. Retries
    re-run the whole lookup: successful responses come from the cache, so only the
    sources that failed are requested again.
    """
    rows = [{**it, **lookup_fn(it["ref"])} for it in tqdm(items, desc="verify_exist")]
    for n in range(passes):
        failed = [i for i, r in enumerate(rows) if has_source_error(r)]
        if not failed:
            break
        print(f"retry pass {n + 1}/{passes}: {len(failed)} lookups had a source error; "
              f"waiting {wait_s:.0f}s")
        sleep(wait_s)
        for i in failed:
            rows[i] = {**items[i], **lookup_fn(items[i]["ref"])}
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    verif = cfg["verification"]
    scholar = Scholar(repo_path(cfg["paths"]["cache"]))

    items = []
    gens = [g for g in iter_generations(cfg) if g["parsed"]]
    for g in gens:
        cited = {inst["key"] for inst in citation_instances(g["parsed"])}
        for key, ref in g["parsed"]["references"].items():
            if key in cited:
                items.append({"gen_id": g["gen_id"], "model": g["model"],
                              "condition": g["condition"], "topic_id": g["topic_id"],
                              "key": key, "ref": ref})

    # Offline, a failed source is a cache miss and retrying cannot change it.
    passes = 0 if offline() else int(verif.get("retry_passes", 3))
    rows = check_refs(items, lambda ref: lookup(scholar, ref, verif), passes=passes,
                      wait_s=float(verif.get("retry_wait_s", 60)))

    out = cfg_path(cfg, "results") / "exist.jsonl"
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} reference checks to {out}")
    print(dict(Counter(r["label"] for r in rows)))
    n_err = sum(has_source_error(r) for r in rows)
    if n_err:
        print(f"WARNING: {n_err} lookups still had a source error and may be labelled "
              f"`unresolved` only because an API failed. Re-run this stage later "
              f"(cached answers are not requested again) or set S2_API_KEY.")
    else:
        print("all lookups completed without source errors")


if __name__ == "__main__":
    main()
