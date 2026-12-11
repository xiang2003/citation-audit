"""Cached lookups against Semantic Scholar, Crossref and OpenAlex.

All functions return lists of normalized records:
    {"source", "id", "title", "authors": [full names], "year", "venue", "abstract", "doi"}

Optional environment variables (never written to the cache or its keys):
    S2_API_KEY        Semantic Scholar API key (without one, /paper/search is often rate-limited)
    OPENALEX_API_KEY  OpenAlex API key (without one, requests share a small free daily budget)
    CITEAUDIT_MAILTO  contact address for the Crossref "polite pool"
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from .cache import DiskCache

S2 = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,authors,year,venue,abstract,externalIds"
CROSSREF = "https://api.crossref.org/works"
OPENALEX = "https://api.openalex.org/works"
OPENALEX_SELECT = "id,doi,title,publication_year,authorships,primary_location,abstract_inverted_index"

_MIN_INTERVAL = {"api.semanticscholar.org": 1.1, "api.crossref.org": 0.2, "api.openalex.org": 0.2}
_last_call: dict[str, float] = {}


def _throttle(url: str) -> None:
    host = url.split("/")[2]
    wait = _MIN_INTERVAL.get(host, 0.0) - (time.monotonic() - _last_call.get(host, 0.0))
    if wait > 0:
        time.sleep(wait)
    _last_call[host] = time.monotonic()


def _get_json(url: str, params: dict, headers: dict | None = None,
              secret_params: dict | None = None, retries: int = 5) -> Any:
    """GET with backoff on 429/5xx. Returns None on 404."""
    mailto = os.environ.get("CITEAUDIT_MAILTO")
    ua = "citeaudit/0.1 (research script)" + (f"; mailto:{mailto}" if mailto else "")
    hdrs = {"User-Agent": ua, **(headers or {})}
    delay = 3.0
    for attempt in range(retries):
        _throttle(url)
        try:
            r = requests.get(url, params={**params, **(secret_params or {})}, headers=hdrs,
                             timeout=60)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", delay)))
            delay *= 2
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"giving up on {url} after {retries} attempts")


class Scholar:
    def __init__(self, cache_root: Path):
        self.cache = DiskCache(cache_root, "scholar")

    def _cached(self, url: str, params: dict, headers: dict | None = None,
                secret_params: dict | None = None) -> Any:
        # Only url + params form the cache key; keys and contact details stay out of it.
        request = {"url": url, "params": params}
        return self.cache.get_or_compute(
            request, lambda: _get_json(url, params, headers, secret_params))

    # -- Semantic Scholar ------------------------------------------------------
    def _s2_headers(self) -> dict:
        key = os.environ.get("S2_API_KEY")
        return {"x-api-key": key} if key else {}

    def s2_match(self, title: str) -> list[dict]:
        # Without a key the shared S2 pool often answers 429; fail fast and let
        # the lookup fall through to Crossref / OpenAlex instead of backing off for minutes.
        url, params = f"{S2}/paper/search/match", {"query": title, "fields": S2_FIELDS}
        retries = 5 if os.environ.get("S2_API_KEY") else 2
        data = self.cache.get_or_compute(
            {"url": url, "params": params},
            lambda: _get_json(url, params, self._s2_headers(), retries=retries))
        return [_norm_s2(p) for p in (data or {}).get("data", [])]

    def s2_search(self, query: str, limit: int = 20) -> list[dict]:
        data = self._cached(f"{S2}/paper/search",
                            {"query": query, "limit": limit, "fields": S2_FIELDS},
                            self._s2_headers())
        return [_norm_s2(p) for p in (data or {}).get("data", [])]

    # -- Crossref --------------------------------------------------------------
    def crossref_search(self, bibliographic: str, rows: int = 5) -> list[dict]:
        data = self._cached(CROSSREF, {"query.bibliographic": bibliographic, "rows": rows,
                                       "select": "DOI,title,author,issued,container-title,abstract"})
        items = ((data or {}).get("message") or {}).get("items", [])
        return [_norm_crossref(it) for it in items]

    # -- OpenAlex --------------------------------------------------------------
    def _openalex_secret(self) -> dict:
        key = os.environ.get("OPENALEX_API_KEY")
        return {"api_key": key} if key else {}

    def openalex_search(self, query: str, rows: int = 5, with_abstract: bool = False) -> list[dict]:
        params = {"search": query, "per-page": rows, "select": OPENALEX_SELECT}
        if with_abstract:
            params["filter"] = "has_abstract:true"
        data = self._cached(OPENALEX, params, secret_params=self._openalex_secret())
        return [_norm_openalex(w) for w in (data or {}).get("results", [])]

    def openalex_by_doi(self, doi: str) -> dict | None:
        params = {"filter": f"doi:https://doi.org/{doi.lower()}", "select": OPENALEX_SELECT}
        data = self._cached(OPENALEX, params, secret_params=self._openalex_secret())
        results = (data or {}).get("results", [])
        return _norm_openalex(results[0]) if results else None


# --- normalizers -------------------------------------------------------------

def _norm_s2(p: dict) -> dict:
    ext = p.get("externalIds") or {}
    return {
        "source": "s2",
        "id": p.get("paperId"),
        "title": p.get("title") or "",
        "authors": [a.get("name", "") for a in (p.get("authors") or [])],
        "year": p.get("year"),
        "venue": p.get("venue") or "",
        "abstract": p.get("abstract") or "",
        "doi": ext.get("DOI"),
    }


_TAG = re.compile(r"<[^>]+>")


def _norm_crossref(it: dict) -> dict:
    authors = []
    for a in it.get("author") or []:
        name = " ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name", "")
        authors.append(name)
    parts = ((it.get("issued") or {}).get("date-parts") or [[None]])[0]
    return {
        "source": "crossref",
        "id": it.get("DOI"),
        "title": (it.get("title") or [""])[0],
        "authors": authors,
        "year": parts[0] if parts else None,
        "venue": (it.get("container-title") or [""])[0],
        "abstract": _TAG.sub(" ", it.get("abstract") or "").strip(),
        "doi": it.get("DOI"),
    }


def _norm_openalex(w: dict) -> dict:
    doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
    loc = (w.get("primary_location") or {}).get("source") or {}
    return {
        "source": "openalex",
        "id": w.get("id"),
        "title": w.get("title") or "",
        "authors": [(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []],
        "year": w.get("publication_year"),
        "venue": loc.get("display_name") or "",
        "abstract": abstract_from_inverted_index(w.get("abstract_inverted_index")),
        "doi": doi,
    }


def abstract_from_inverted_index(inv: dict | None) -> str:
    if not inv:
        return ""
    positions = [(pos, word) for word, poss in inv.items() for pos in poss]
    return " ".join(word for _, word in sorted(positions))
