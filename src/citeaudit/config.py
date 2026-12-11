"""Config loading and shared path helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(path)
    return cfg


def repo_path(rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def cfg_path(cfg: dict, key: str) -> Path:
    p = repo_path(cfg["paths"][key])
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_topics(cfg: dict) -> list[dict]:
    data = yaml.safe_load(repo_path(cfg["topics_file"]).read_text(encoding="utf-8"))
    topics = data["topics"]
    n = cfg.get("n_topics")
    return topics[:n] if n else topics


def enabled_models(cfg: dict, only: Iterable[str] | None = None) -> list[dict]:
    models = [m for m in cfg["models"] if m.get("enabled", True)]
    if only:
        wanted = set(only)
        models = [m for m in models if m["name"] in wanted]
    return models


def read_prompt(name: str) -> str:
    return (REPO_ROOT / "prompts" / name).read_text(encoding="utf-8")


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


# --- JSONL helpers -----------------------------------------------------------

def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
