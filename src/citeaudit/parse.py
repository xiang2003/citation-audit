"""Parse and validate the JSON a generator returns."""

from __future__ import annotations

import json
import re

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)


def extract_json(text: str) -> dict:
    """Pull the first top-level JSON object out of a model response."""
    text = _FENCE.sub("", text.strip())
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in response")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unbalanced JSON object in response")


def parse_generation(text: str) -> tuple[dict | None, list[str]]:
    """Return (parsed, problems). `parsed` keeps only well-formed parts.

    parsed = {"sentences": [{"text", "cites"}], "references": {key: ref}}
    """
    problems: list[str] = []
    try:
        obj = extract_json(text)
    except (ValueError, json.JSONDecodeError) as e:
        return None, [f"json_error: {e}"]

    refs: dict[str, dict] = {}
    for r in obj.get("references") or []:
        if not isinstance(r, dict) or not r.get("key"):
            problems.append("reference_without_key")
            continue
        key = str(r["key"]).strip()
        if key in refs:
            problems.append(f"duplicate_key:{key}")
            continue
        authors = r.get("authors") or []
        if isinstance(authors, str):
            authors = [a.strip() for a in re.split(r";| and ", authors) if a.strip()]
        refs[key] = {"key": key, "title": str(r.get("title") or "").strip(),
                     "authors": [str(a) for a in authors], "year": r.get("year"),
                     "venue": str(r.get("venue") or "")}

    sentences = []
    for s in obj.get("sentences") or []:
        if not isinstance(s, dict) or not s.get("text"):
            problems.append("malformed_sentence")
            continue
        cites = s.get("cites") or []
        if isinstance(cites, str):
            cites = [cites]
        cites = [str(c).strip() for c in cites]
        for c in cites:
            if c not in refs:
                problems.append(f"dangling_cite:{c}")
        sentences.append({"text": str(s["text"]), "cites": [c for c in cites if c in refs]})

    cited = {c for s in sentences for c in s["cites"]}
    for k in refs:
        if k not in cited:
            problems.append(f"uncited_reference:{k}")
    if not sentences or not refs:
        problems.append("empty_output")
    return {"sentences": sentences, "references": refs}, problems


def citation_instances(parsed: dict) -> list[dict]:
    """One row per (sentence, cited reference) pair: the unit of analysis."""
    rows = []
    for i, s in enumerate(parsed["sentences"]):
        for key in dict.fromkeys(s["cites"]):  # de-duplicate, keep order
            rows.append({"sentence_idx": i, "sentence": s["text"], "key": key})
    return rows
