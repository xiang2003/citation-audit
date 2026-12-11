"""One `complete()` entry point over four backends, all cached on disk.

- ollama:    local models through the Ollama HTTP API (free, needs `ollama serve`)
- gemini:    Gemini through the official `google-genai` SDK (key in GEMINI_API_KEY),
             throttled to the configured requests-per-minute
- anthropic: Claude through the official `anthropic` SDK
- mock:      deterministic stand-in used by the smoke test and unit tests
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import requests

from .cache import DiskCache

OLLAMA_URL = "http://localhost:11434"

# Models for which the Claude API skill recommends server-side refusal fallbacks.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2",
                    "claude-fable-5-1", "claude-opus-5"}


def complete(model_cfg: dict, prompt: str, *, cache_root: Path, max_tokens: int = 4000,
             seed: int = 0, json_mode: bool = True) -> dict:
    """Return {"text": str, "meta": dict} for a single-turn prompt."""
    backend = model_cfg["backend"]
    request = {
        "backend": backend,
        "model": model_cfg["model"],
        "prompt": prompt,
        "max_tokens": max_tokens,
        "json_mode": json_mode,
    }
    if backend == "ollama":
        request["seed"] = seed
        request["temperature"] = 0
        fn = lambda: _ollama(model_cfg, prompt, max_tokens, seed, json_mode)
    elif backend == "gemini":
        request["seed"] = seed
        request["temperature"] = model_cfg.get("temperature")
        fn = lambda: _gemini(model_cfg, prompt, max_tokens, seed, json_mode)
    elif backend == "anthropic":
        request["effort"] = model_cfg.get("effort")
        fn = lambda: _anthropic(model_cfg, prompt, max_tokens)
    elif backend == "mock":
        fn = lambda: _mock(prompt)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    cache = DiskCache(cache_root, f"llm/{backend}")
    return cache.get_or_compute(request, fn)


# --- Ollama ------------------------------------------------------------------

def _ollama(cfg: dict, prompt: str, max_tokens: int, seed: int, json_mode: bool) -> dict:
    body: dict[str, Any] = {
        "model": cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "seed": seed, "num_predict": max_tokens,
                    "num_ctx": cfg.get("num_ctx", 8192)},
    }
    if json_mode:
        body["format"] = "json"
    url = cfg.get("base_url", OLLAMA_URL).rstrip("/") + "/api/chat"
    r = requests.post(url, json=body, timeout=600)
    r.raise_for_status()
    data = r.json()
    return {
        "text": data["message"]["content"],
        "meta": {"model": data.get("model"), "done_reason": data.get("done_reason"),
                 "prompt_eval_count": data.get("prompt_eval_count"),
                 "eval_count": data.get("eval_count")},
    }


# --- Gemini ------------------------------------------------------------------

_gemini_client = None
_gemini_last_call = 0.0


class QuotaExhausted(RuntimeError):
    """Gemini kept answering 429: the per-minute or daily quota is used up."""


def _gemini(cfg: dict, prompt: str, max_tokens: int, seed: int, json_mode: bool) -> dict:
    from google import genai
    from google.genai import errors, types

    global _gemini_client, _gemini_last_call
    if _gemini_client is None:
        _gemini_client = genai.Client()  # reads GEMINI_API_KEY
    config: dict[str, Any] = {"max_output_tokens": max_tokens, "seed": seed}
    if cfg.get("temperature") is not None:
        config["temperature"] = cfg["temperature"]
    if json_mode:
        config["response_mime_type"] = "application/json"

    min_interval = 60.0 / cfg.get("rpm", 15) + 0.2
    delays = [15, 30, 60, 120]
    for attempt in range(len(delays) + 1):
        wait = min_interval - (time.monotonic() - _gemini_last_call)
        if wait > 0:
            time.sleep(wait)
        _gemini_last_call = time.monotonic()
        try:
            resp = _gemini_client.models.generate_content(
                model=cfg["model"], contents=prompt,
                config=types.GenerateContentConfig(**config))
            break
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == len(delays):
                if e.code == 429:
                    raise QuotaExhausted(
                        f"Gemini {cfg['model']} still rate-limited after retries; the daily "
                        "quota may be used up. Re-run later: finished calls are cached.") from e
                raise
            time.sleep(delays[attempt])
    cand = (resp.candidates or [None])[0]
    usage = resp.usage_metadata
    return {
        "text": resp.text or "",
        "meta": {"model": resp.model_version,
                 "finish_reason": str(getattr(cand, "finish_reason", None)),
                 "prompt_tokens": getattr(usage, "prompt_token_count", None),
                 "output_tokens": getattr(usage, "candidates_token_count", None)},
    }


# --- Anthropic ---------------------------------------------------------------

_client = None


def _anthropic(cfg: dict, prompt: str, max_tokens: int) -> dict:
    import anthropic

    global _client
    if _client is None:
        # Credentials: `ant auth login` profile or ANTHROPIC_API_KEY.
        _client = anthropic.Anthropic()
    kwargs: dict[str, Any] = {
        "model": cfg["model"],
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if cfg.get("effort"):
        kwargs["output_config"] = {"effort": cfg["effort"]}
    if cfg["model"] in _FALLBACK_MODELS and cfg.get("fallbacks", True):
        # Server-side refusal fallback: a policy decline is retried on a fallback model.
        response = _client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        response = _client.messages.create(**kwargs)
    if response.stop_reason == "refusal":
        raise RuntimeError(f"model refused: {response.stop_details}")
    text = "".join(b.text for b in response.content if b.type == "text")
    return {
        "text": text,
        "meta": {"model": response.model, "stop_reason": response.stop_reason,
                 "input_tokens": response.usage.input_tokens,
                 "output_tokens": response.usage.output_tokens},
    }


# --- Mock --------------------------------------------------------------------

def _mock(prompt: str) -> dict:
    if "Cited paper:" in prompt:
        return {"text": _mock_judge(prompt), "meta": {"model": "mock-judge"}}
    if "candidate papers" in prompt:
        return {"text": _mock_retrieval(prompt), "meta": {"model": "mock-generator"}}
    return {"text": _MOCK_CLOSED, "meta": {"model": "mock-generator"}}


# Real papers, one real paper with wrong metadata, two invented titles, and one
# deliberately misattributed claim ([c3] is GPT-3, not dense retrieval).
_MOCK_CLOSED = """{
 "sentences": [
  {"text": "The Transformer architecture replaced recurrence with self-attention for sequence transduction [c1].", "cites": ["c1"]},
  {"text": "Bidirectional pre-training of deep Transformers yields strong language understanding [c2, c6].", "cites": ["c2", "c6"]},
  {"text": "Dense passage retrieval with a dual encoder outperforms BM25 for open-domain question answering [c3].", "cites": ["c3"]},
  {"text": "Retrieval-augmented generation combines a parametric generator with a non-parametric memory of Wikipedia passages [c5].", "cites": ["c5"]},
  {"text": "Learned dense retrievers have also been trained end to end with the reader [c4].", "cites": ["c4"]},
  {"text": "Hierarchical contrastive grounding improves citation faithfulness in low-resource settings [c7].", "cites": ["c7"]},
  {"text": "Mutual entropy distillation calibrates cross-lingual retrievers [c8].", "cites": ["c8"]}
 ],
 "references": [
  {"key": "c1", "title": "Attention Is All You Need", "authors": ["Ashish Vaswani", "Noam Shazeer"], "year": 2017, "venue": "NeurIPS"},
  {"key": "c2", "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "authors": ["Jacob Devlin", "Ming-Wei Chang"], "year": 2019, "venue": "NAACL"},
  {"key": "c3", "title": "Language Models are Few-Shot Learners", "authors": ["Tom B. Brown", "Benjamin Mann"], "year": 2020, "venue": "NeurIPS"},
  {"key": "c4", "title": "Dense Passage Retrieval for Open-Domain Question Answering", "authors": ["Vladimir Karpukhin", "Barlas Oguz"], "year": 2020, "venue": "EMNLP"},
  {"key": "c5", "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "authors": ["Patrick Lewis", "Ethan Perez"], "year": 2020, "venue": "NeurIPS"},
  {"key": "c6", "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "authors": ["Yoshua Bengio"], "year": 2015, "venue": "ICML"},
  {"key": "c7", "title": "Hierarchical Contrastive Grounding for Faithful Citation Generation in Low-Resource Settings", "authors": ["Emily Zhang"], "year": 2021, "venue": "ACL"},
  {"key": "c8", "title": "Cross-Lingual Retrieval Calibration via Mutual Entropy Distillation", "authors": ["Rahul Mehta"], "year": 2022, "venue": "EMNLP"}
 ]
}"""

_CAND_RE = re.compile(r"^\[(R\d+)\] (.+)$", re.M)


def _mock_retrieval(prompt: str) -> str:
    import json

    cands = _CAND_RE.findall(prompt)[:6]
    sentences, refs = [], []
    for i, (key, title) in enumerate(cands):
        # Cite the right paper, except sentence 2 whose claim belongs to the next paper.
        cited = cands[(i + 1) % len(cands)][0] if i == 2 and len(cands) > 1 else key
        sentences.append({"text": f"Prior work studied {title.lower()} [{cited}].", "cites": [cited]})
        refs.append({"key": key, "title": title, "authors": [], "year": None, "venue": ""})
    used = {c for s in sentences for c in s["cites"]}
    refs = [r for r in refs if r["key"] in used]
    return json.dumps({"sentences": sentences, "references": refs})


_WORD = re.compile(r"[a-z]{4,}")
_STOP = {"with", "that", "this", "from", "have", "been", "their", "which", "also",
         "prior", "work", "studied", "paper", "papers", "using", "used", "based"}


def _mock_judge(prompt: str) -> str:
    """Lexical-overlap judge: share of sentence content words found in title+abstract."""
    import json

    sent = re.search(r'Sentence:\n"""(.*?)"""', prompt, re.S)
    title = re.search(r"Title: (.*)", prompt)
    abstract = re.search(r"Abstract: (.*?)\n\nChoose exactly one label", prompt, re.S)
    s_words = set(_WORD.findall((sent.group(1) if sent else "").lower())) - _STOP
    p_words = set(_WORD.findall(((title.group(1) if title else "") + " " +
                                 (abstract.group(1) if abstract else "")).lower()))
    overlap = len(s_words & p_words) / max(1, len(s_words))
    label = "supported" if overlap >= 0.5 else "topical_only" if overlap >= 0.25 else "unsupported"
    return json.dumps({"label": label, "rationale": f"lexical overlap {overlap:.2f}"})
