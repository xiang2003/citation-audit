<p align="right"><b>English</b> | <a href="README.zh-TW.md">繁體中文</a></p>

# Real but Wrong: auditing LLM-generated citations beyond existence

Code, data and paper for the mini-thesis *"Real but Wrong: How Much Do Existence
Checks Miss in LLM-Generated Citations?"*

Most studies and tools check only whether a citation produced by an LLM **exists**.
This project adds a second layer: for citations that do exist, does the cited
paper's abstract actually **support** the sentence that cites it? It measures how
many errors an existence-only check misses (RQ1), whether retrieval-grounded
prompting removes them (RQ2), and how well an LLM judge agrees with a human (RQ3).

```
generate ──► verify_exist ──► verify_support ──► judge2 ──► analyze ──► figures
(LLM writes   (layer 1: S2 /    (layer 2: LLM       (2nd judge   (rates, bootstrap   (paper/figures,
 related work) Crossref/OpenAlex) judge on abstract)  on sample)   CIs, kappa)         numbers.tex)
```

## Reproduce every number in the paper (no API keys, ~1 minute)

All LLM outputs and API responses are cached in `data/cache/` and committed, so the
whole analysis re-runs offline:

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
pip install -e .
python scripts/run_all.py --config configs/experiment.yaml --offline
```

This rewrites `results/summary.json`, `results/instances.csv`,
`paper/numbers.tex`, `paper/tables/main_table.tex` and `paper/figures/*`.
`git status` should then show no changes. The paper takes every result number
from `paper/numbers.tex` and `paper/tables/`, never from hand-typed text.

Tested with Python 3.14.4 on Windows 11; exact package versions are pinned in
`requirements.txt`.

## Re-run the experiment from scratch

### 1. Models

Models are set in `configs/experiment.yaml`:

| Role | Model | Family | Runs on |
|---|---|---|---|
| Generator | Llama 3.1 8B | Meta | local (Ollama) |
| Generator | Qwen2.5 7B | Alibaba | local (Ollama) |
| Generator | Gemini 3.5 Flash-Lite | Google | API, free tier (15 req/min, 500 req/day) |
| Support judge (all citations) | Phi-4 14B | Microsoft | local (Ollama) |
| Second judge (annotated sample only) | Gemini 3.5 Flash-Lite | Google | API |

The main judge comes from a different family than every generator, so no judge
grades its own family's output. Gemini needs about 60 generation calls plus
about 150 second-judge calls, which fits in one day of the free tier.

- **Local models (free):** install [Ollama](https://ollama.com), then
  ```bash
  ollama pull llama3.1:8b
  ollama pull qwen2.5:7b
  ollama pull phi4:14b
  ```
  Each fits on a 12 GB GPU; Ollama loads one at a time.
- **Gemini:** create a key in Google AI Studio and set it as `GEMINI_API_KEY`.
  Confirm the model id your key can use with
  `python -m citeaudit.list_gemini_models flash-lite` and update the config if it
  differs. Calls are throttled to the configured `rpm`; if the daily quota runs
  out, the run stops with `QuotaExhausted`, and re-running the next day resumes
  from the cache.
- **Claude (optional):** set `enabled: true` on the `claude-opus-5.5` entry and
  sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`). Switch the model to
  `claude-haiku-5-5` to lower cost.

### 2. Optional API keys (higher rate limits)

| Variable | Used for | Without it |
|---|---|---|
| `S2_API_KEY` | Semantic Scholar | lookups fall through to Crossref/OpenAlex when S2 rate-limits |
| `GEMINI_API_KEY` | Gemini generator and second judge | Gemini entries fail; disable them in the config |
| `OPENALEX_API_KEY` | OpenAlex | requests share a small free daily budget |
| `CITEAUDIT_MAILTO` | Crossref polite pool | slower Crossref |

Keys are sent with requests but never written to `data/cache/`.

### 3. Run

```bash
# Smoke test: mock generator and judge, real scholarly APIs, 2 topics (~5 minutes)
python scripts/run_all.py --config configs/smoke.yaml

# The paper's run: first 10 topics x 2 conditions x all enabled models
python scripts/run_all.py --config configs/experiment.yaml
```

The paper reports the first 10 of the 30 topics in `configs/topics.yaml`
(`n_topics: 10` in `configs/experiment.yaml`). Setting `n_topics: null` runs all
30; those extra topics are not in the cache, so that needs the models and APIs.

Every stage can also be run alone: `python -m citeaudit.<stage> --config ...`
with `<stage>` in `generate`, `verify_exist`, `verify_support`, `analyze`, `figures`.
Re-running is cheap: anything already in `data/cache/` is not requested again.

`verify_exist` labels a reference `unresolved` when one of its sources fails
(Semantic Scholar often answers 429 without `S2_API_KEY`), and failed responses
are not cached. So that labels do not depend on how busy an API was, it retries
those lookups in up to `verification.retry_passes` extra passes and ends with
either `all lookups completed without source errors` or a warning with the
count still failing. If you see the warning, re-run `verify_exist` later before
`verify_support` and `analyze`.

### 4. Human annotation

Both checking layers are validated against human labels. The annotator never
sees the pipeline's or either judge's label.

**Layer 1, existence and metadata** (after `verify_exist`): about 60 cited
references, 15 per pipeline label (`annotation.n_exist_per_label`). The tool
shows the reference as the model wrote it, with Google Scholar and DBLP search
links; you look it up and choose `exists_correct`, `exists_metadata_error`,
`fabricated` or `cannot_verify`.

```bash
python -m citeaudit.annotate sample --layer exist --config configs/experiment.yaml
python -m citeaudit.annotate label  --layer exist --config configs/experiment.yaml
```

**Layer 2, support (RQ3)** (after `verify_support`): about 150 citation
instances, 25 per model × condition.

```bash
python -m citeaudit.annotate sample --config configs/experiment.yaml   # --layer support is the default
python -m citeaudit.annotate label  --config configs/experiment.yaml   # interactive, resumable
python scripts/run_all.py --config configs/experiment.yaml --from judge2   # second judge + analysis
```

Instead of `label`, you can `export-csv`, fill the `human_label` column in
Excel, and `import-csv` (same `--layer` flag).

The analysis reports:

- **Layer 1:** precision of each pipeline label, Cohen's kappa where both sides
  decided (the pipeline's `unresolved` and the human's `cannot_verify` are
  excluded), what share of `unresolved` references are really fabricated, and
  the share of each label after re-weighting the pipeline's labels by the
  human sample. The sample is stratified by pipeline label, so per-label
  precision and the re-weighted shares are unbiased. These shares count cited
  references, not citation instances.
- **Layer 2:** kappa for the main judge vs. human, the second judge vs. human,
  and the two judges against each other.
- **Sensitivity (`sensitivity_exists_correct` in `summary.json`, `\Sens*`
  macros):** layer-2 rates recomputed over `exists_correct` references only.
  Some references the pipeline labels `exists_metadata_error` are fabricated
  references whose generic title matches an unrelated paper, so the judge reads
  the wrong abstract; this shows how much they move the layer-2 rates.

## Definitions

- **Unit of analysis:** a citation instance, i.e. one (sentence, cited reference) pair.
- **Layer 1 labels:** `exists_correct`, `exists_metadata_error` (first-author surname
  or year off by more than 1), `unresolved` (closest title similarity in [0.75, 0.90),
  or a lookup failed), `fabricated` (no title ≥ 0.75 in any database).
- **Layer 2 labels** (existing references only): `supported`, `topical_only`,
  `unsupported`, `cannot_judge` (no abstract found, or unparseable judge output).
- **Existence-flagged:** fabricated, unresolved, or metadata error.
  **Fully flagged:** existence-flagged or unsupported (strict variant: also topical-only).
- **Hidden ratio:** fully flagged ÷ existence-flagged. A value of 1 means existence
  checks miss nothing.
- **Confidence intervals:** 95% percentile bootstrap, resampling topics (cluster
  bootstrap), 1,000 resamples.

## Seeds and determinism

| What | Seed | Where |
|---|---|---|
| Annotation sample, bootstrap | `seed: 20261211` | `configs/experiment.yaml` |
| Ollama generation (temperature 0) | `generation.seed: 0` | `configs/experiment.yaml` |
| Gemini (model-default temperature) | `generation.seed: 0` | `configs/experiment.yaml` |
| Claude | no sampling parameters on current models | outputs are fixed by the cache |

LLM outputs are not bit-reproducible across model versions, which is why the cache,
not the seed, is the source of truth for the paper's numbers.

## Repository layout

```
configs/            experiment.yaml (main), smoke.yaml, topics.yaml (30 fixed topics)
prompts/            generation (closed-book, retrieval-grounded) and judge prompts
src/citeaudit/      pipeline stages + check_bib, audit_numbers, lit_search tools
scripts/run_all.py  one command for the whole pipeline
data/cache/         every LLM and API response (the reproducibility record)
data/retrieval/     candidate papers shown in the retrieval condition
data/generations/   one JSON per (model, condition, topic)
data/annotations/   human labels
results/            exist.jsonl, support.jsonl, instances.csv, summary.json
paper/              main.tex, references.bib, generated numbers.tex, tables/, figures/
.claude/skills/     agent skills (below)
tests/              unit tests: python -m pytest
```

## Agent skills (bonus)

`.claude/skills/` packages the pipeline as four skills that Claude Code loads
automatically when this repository is opened:

| Skill | What it does |
|---|---|
| `citation-check` | Two-layer check of any `.tex` + `.bib` (existence, metadata, support) |
| `results-audit` | Re-runs everything offline and flags hand-typed numbers in the paper |
| `figure-regen` | Regenerates figures, tables and number macros from results |
| `lit-search` | Semantic Scholar search to verified BibTeX with abstracts |

## Building the paper

`paper/main.tex` uses the arXiv preprint style; `paper/arxiv.sty` is included
(from the Overleaf template "Style and Template for Preprints (arXiv,
bio-arXiv)"). Upload the whole `paper/` folder to any Overleaf project and set
`main.tex` as the main document, or run
`pdflatex main && bibtex main && pdflatex main && pdflatex main` in `paper/`.

## License

Code: MIT. Cached API responses are subject to the terms of Semantic Scholar,
Crossref and OpenAlex.
