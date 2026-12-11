"""Content-addressed disk cache for every external call (LLMs and scholarly APIs).

Each response is stored as data/cache/<namespace>/<sha256-prefix>.json together
with the request that produced it. Re-running the pipeline with
CITEAUDIT_OFFLINE=1 reads only from this cache and fails loudly on a miss, so a
reader can regenerate every number without network access or API keys.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable


class CacheMiss(RuntimeError):
    pass


def offline() -> bool:
    return os.environ.get("CITEAUDIT_OFFLINE") == "1"


def request_key(request: Any) -> str:
    blob = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


class DiskCache:
    def __init__(self, root: Path, namespace: str):
        self.dir = Path(root) / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, request: Any) -> Path:
        return self.dir / f"{request_key(request)}.json"

    def get_or_compute(self, request: Any, compute: Callable[[], Any]) -> Any:
        """Return the cached response for `request`, computing and storing it on a miss.

        `request` must not contain secrets: it is written to disk verbatim.
        Exceptions from `compute` propagate and nothing is cached.
        """
        path = self.path_for(request)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        if offline():
            raise CacheMiss(f"offline mode and no cache entry for {self.dir.name}: "
                            f"{json.dumps(request, ensure_ascii=False)[:200]}")
        response = compute()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"request": request, "response": response},
                                  ensure_ascii=False, indent=1, sort_keys=True),
                       encoding="utf-8", newline="\n")
        tmp.replace(path)
        return response
