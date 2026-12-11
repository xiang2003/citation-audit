"""Stage 2 (layer 1): existence and metadata check for every cited reference.

    python -m citeaudit.verify_exist --config configs/experiment.yaml
Writes results/exist.jsonl, one row per (generation, reference key).
"""

from __future__ import annotations

import argparse
from collections import Counter

from tqdm import tqdm

from .config import cfg_path, load_config, repo_path, write_jsonl
from .generate import iter_generations
from .matching import lookup
from .parse import citation_instances
from .scholar import Scholar


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    scholar = Scholar(repo_path(cfg["paths"]["cache"]))

    rows = []
    gens = [g for g in iter_generations(cfg) if g["parsed"]]
    for g in tqdm(gens, desc="verify_exist"):
        cited = {inst["key"] for inst in citation_instances(g["parsed"])}
        for key, ref in g["parsed"]["references"].items():
            if key not in cited:
                continue
            res = lookup(scholar, ref, cfg["verification"])
            rows.append({
                "gen_id": g["gen_id"], "model": g["model"], "condition": g["condition"],
                "topic_id": g["topic_id"], "key": key, "ref": ref, **res,
            })
    out = cfg_path(cfg, "results") / "exist.jsonl"
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} reference checks to {out}")
    print(dict(Counter(r["label"] for r in rows)))


if __name__ == "__main__":
    main()
