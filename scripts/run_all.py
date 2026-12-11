"""Run the whole pipeline: generate -> verify_exist -> verify_support -> judge2 -> analyze -> figures.

judge2 runs the second judge on the human-annotation sample and is skipped until
`python -m citeaudit.annotate sample` has drawn that sample.

    python scripts/run_all.py --config configs/experiment.yaml            # live (calls APIs on cache miss)
    python scripts/run_all.py --config configs/experiment.yaml --offline  # cache only: regenerates every number
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from citeaudit import (analyze, figures, generate, judge2, verify_exist,  # noqa: E402
                       verify_support)

STAGES = {
    "generate": generate.main,
    "verify_exist": verify_exist.main,
    "verify_support": verify_support.main,
    "judge2": judge2.main,
    "analyze": analyze.main,
    "figures": figures.main,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--offline", action="store_true",
                    help="read only from data/cache; fail on any cache miss")
    ap.add_argument("--from", dest="start", choices=list(STAGES), default="generate",
                    help="first stage to run")
    ap.add_argument("--to", dest="stop", choices=list(STAGES), default="figures",
                    help="last stage to run")
    args = ap.parse_args()
    if args.offline:
        os.environ["CITEAUDIT_OFFLINE"] = "1"

    names = list(STAGES)
    for name in names[names.index(args.start): names.index(args.stop) + 1]:
        t = time.time()
        print(f"\n=== {name} ===")
        STAGES[name](["--config", args.config])
        print(f"--- {name} done in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
