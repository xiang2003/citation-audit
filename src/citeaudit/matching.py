"""Layer 1: does a generated reference exist, and is its metadata right?"""

from __future__ import annotations

import re
import unicodedata

try:
    from rapidfuzz import fuzz

    def _ratio(a: str, b: str) -> float:
        return fuzz.ratio(a, b) / 100.0
except ImportError:  # pragma: no cover
    from difflib import SequenceMatcher

    def _ratio(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()


EXIST_LABELS = ("exists_correct", "exists_metadata_error", "unresolved", "fabricated")


def _ascii_lower(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def normalize_title(t: str) -> str:
    t = _ascii_lower(t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def title_similarity(a: str, b: str) -> float:
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    return _ratio(na, nb)


def surname(name: str) -> str:
    """'Vaswani, A.' -> 'vaswani';  'Ashish Vaswani' -> 'vaswani'."""
    name = _ascii_lower(name).strip()
    if not name:
        return ""
    if "," in name:
        name = name.split(",")[0]
    else:
        name = name.split()[-1]
    return re.sub(r"[^a-z]", "", name)


def metadata_errors(ref: dict, cand: dict, year_tolerance: int = 1) -> list[str]:
    """Fields of `ref` that disagree with the matched record `cand`.

    Only fields the generator actually provided are checked, and only when the
    database has a value for them. Venue is not checked: names vary too much.
    """
    errors = []
    ref_authors = [a for a in (ref.get("authors") or []) if a]
    cand_authors = [a for a in (cand.get("authors") or []) if a]
    if ref_authors and cand_authors:
        if surname(ref_authors[0]) != surname(cand_authors[0]):
            errors.append("first_author")
    ry, cy = _as_int(ref.get("year")), _as_int(cand.get("year"))
    if ry is not None and cy is not None and abs(ry - cy) > year_tolerance:
        errors.append("year")
    return errors


def _as_int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def best_candidate(ref: dict, candidates: list[dict]) -> tuple[dict | None, float]:
    best, best_sim = None, 0.0
    for c in candidates:
        sim = title_similarity(ref.get("title", ""), c.get("title", ""))
        # Tie-break on metadata agreement so a correct duplicate wins.
        if sim > best_sim or (sim == best_sim and best is not None
                              and len(metadata_errors(ref, c)) < len(metadata_errors(ref, best))):
            best, best_sim = c, sim
    return best, best_sim


def classify_existence(ref: dict, candidates: list[dict], *, title_match: float = 0.90,
                       title_partial: float = 0.75, year_tolerance: int = 1,
                       lookup_failed: bool = False) -> dict:
    best, sim = best_candidate(ref, candidates)
    if best is not None and sim >= title_match:
        errs = metadata_errors(ref, best, year_tolerance)
        label = "exists_metadata_error" if errs else "exists_correct"
    elif (best is not None and sim >= title_partial) or lookup_failed:
        label, errs = "unresolved", []
    else:
        label, errs = "fabricated", []
    return {"label": label, "title_sim": round(sim, 4), "metadata_errors": errs,
            "matched": best if label.startswith("exists") else None,
            "closest": best}


def lookup(scholar, ref: dict, cfg_verif: dict) -> dict:
    """Query S2, then Crossref, then OpenAlex until a confident title match is found."""
    title = (ref.get("title") or "").strip()
    if not title:
        return {"label": "fabricated", "title_sim": 0.0, "metadata_errors": [],
                "matched": None, "closest": None, "sources_queried": [], "note": "empty title"}
    candidates: list[dict] = []
    queried, failed = [], False
    first_author = (ref.get("authors") or [""])[0] if ref.get("authors") else ""
    steps = [
        ("s2", lambda: scholar.s2_match(title)),
        ("crossref", lambda: scholar.crossref_search(f"{title} {first_author}".strip())),
        ("openalex", lambda: scholar.openalex_search(title)),
    ]
    for name, fn in steps:
        try:
            candidates += fn()
            queried.append(name)
        except Exception as e:  # network failure after retries: never call it "fabricated"
            failed = True
            queried.append(f"{name}:error:{type(e).__name__}")
        _, sim = best_candidate(ref, candidates)
        if sim >= cfg_verif["title_match"]:
            break
    result = classify_existence(ref, candidates, title_match=cfg_verif["title_match"],
                                title_partial=cfg_verif["title_partial"],
                                year_tolerance=cfg_verif["year_tolerance"],
                                lookup_failed=failed)
    result["sources_queried"] = queried
    return result
