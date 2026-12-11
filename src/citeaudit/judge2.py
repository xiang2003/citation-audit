"""Stage 3b: run the second judge on the human-annotation sample only (RQ3).

    python -m citeaudit.judge2 --config configs/experiment.yaml
Writes results/support_judge2.jsonl. Does nothing until `annotate sample` has run.
"""

from __future__ import annotations

import argparse
from collections import Counter

from tqdm import tqdm

from .config import cfg_path, load_config, read_jsonl, write_jsonl
from .verify_support import judge


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    j2 = cfg.get("second_judge")
    sample = list(read_jsonl(cfg_path(cfg, "annotations") / "sample.jsonl"))
    if not j2 or not sample:
        print("skipped: no second_judge in config or no annotation sample yet")
        return
    rows = []
    for r in tqdm(sample, desc=f"judge2 ({j2['name']})"):
        res = judge(cfg, r["sentence"], r["cited_title"], r["abstract"], judge_cfg=j2)
        rows.append({"instance_id": r["instance_id"], "judge": j2["name"], **res})
    out = cfg_path(cfg, "results") / "support_judge2.jsonl"
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} second-judge labels to {out}")
    print(dict(Counter(r["label"] for r in rows)))


if __name__ == "__main__":
    main()
