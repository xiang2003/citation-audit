"""Stage 4: join both layers, compute rates with topic-level bootstrap CIs, judge agreement.

    python -m citeaudit.analyze --config configs/experiment.yaml
Writes results/instances.csv, results/summary.json, paper/numbers.tex,
paper/tables/main_table.tex. The paper takes every number from these files.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from .config import cfg_path, load_config, read_jsonl, write_json
from .generate import iter_generations
from .parse import citation_instances
from .verify_support import SUPPORT_LABELS, instance_id

CATEGORIES = ["supported", "topical_only", "cannot_judge", "unsupported", "unresolved", "fabricated"]
FLAGS = ["meta_err", "exists", "exist_flag", "full_flag", "full_flag_strict",
         "is_unsupported", "is_topical"]


# --- build the instance table -------------------------------------------------

def build_instances(cfg: dict) -> pd.DataFrame:
    results = cfg_path(cfg, "results")
    exist = {(r["gen_id"], r["key"]): r for r in read_jsonl(results / "exist.jsonl")}
    support = {r["instance_id"]: r for r in read_jsonl(results / "support.jsonl")}
    rows = []
    for g in iter_generations(cfg):
        if not g["parsed"]:
            continue
        for inst in citation_instances(g["parsed"]):
            e = exist.get((g["gen_id"], inst["key"]))
            if e is None:
                continue
            iid = instance_id(g["gen_id"], inst["sentence_idx"], inst["key"])
            if e["label"] in ("fabricated", "unresolved"):
                category = e["label"]
            else:
                category = support.get(iid, {}).get("label", "cannot_judge")
            rows.append({"instance_id": iid, "gen_id": g["gen_id"], "model": g["model"],
                         "condition": g["condition"], "topic_id": g["topic_id"],
                         "key": inst["key"], "exist_label": e["label"], "category": category})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no citation instances found: run generate / verify stages first")
    df["meta_err"] = df.exist_label.eq("exists_metadata_error")
    df["exists"] = df.exist_label.str.startswith("exists")
    df["is_unsupported"] = df.category.eq("unsupported")
    df["is_topical"] = df.category.eq("topical_only")
    # What an existence-only checker flags vs. what the two-layer check flags.
    df["exist_flag"] = df.category.isin(["fabricated", "unresolved"]) | df.meta_err
    df["full_flag"] = df.exist_flag | df.is_unsupported
    df["full_flag_strict"] = df.full_flag | df.is_topical
    for c in CATEGORIES:
        df[f"cat_{c}"] = df.category.eq(c)
    return df


# --- metrics with topic-cluster bootstrap ------------------------------------

def _metrics(s: dict) -> dict:
    """Metrics from column sums `s` (numpy arrays or scalars). x/0 gives nan, not an error."""
    s = {k: np.asarray(v, dtype=float) for k, v in s.items()}
    n = s["n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = {f"pct_{c}": s[f"cat_{c}"] / n for c in CATEGORIES}
        m.update({
            "pct_meta_err": s["meta_err"] / n,
            "pct_exist_flag": s["exist_flag"] / n,
            "pct_full_flag": s["full_flag"] / n,
            "pct_full_flag_strict": s["full_flag_strict"] / n,
            "unsup_given_exists": s["is_unsupported"] / s["exists"],
            "unsup_or_topical_given_exists": (s["is_unsupported"] + s["is_topical"]) / s["exists"],
            "hidden_ratio": s["full_flag"] / s["exist_flag"],
            "hidden_ratio_strict": s["full_flag_strict"] / s["exist_flag"],
            "missed_share": (s["full_flag"] - s["exist_flag"]) / s["full_flag"],
            "missed_share_strict": (s["full_flag_strict"] - s["exist_flag"]) / s["full_flag_strict"],
        })
    return m


def _topic_sums(df: pd.DataFrame) -> pd.DataFrame:
    cols = FLAGS + [f"cat_{c}" for c in CATEGORIES]
    agg = df.groupby("topic_id")[cols].sum().astype(float)
    agg["n"] = df.groupby("topic_id").size().astype(float)
    return agg


def summarize(df: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> dict:
    agg = _topic_sums(df)
    point = _metrics({c: agg[c].sum() for c in agg.columns})
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    mat = agg.to_numpy()
    boot_sums = mat[idx].sum(axis=1)  # (n_boot, n_cols)
    boot = _metrics({c: boot_sums[:, j] for j, c in enumerate(agg.columns)})
    out = {"n_instances": int(len(df)), "n_topics": int(len(agg)),
           "n_generations": int(df.gen_id.nunique())}
    for k, v in point.items():
        lo, hi = np.nanpercentile(boot[k], [2.5, 97.5]) if np.isfinite(boot[k]).any() else (np.nan, np.nan)
        out[k] = {"value": _f(v), "ci95": [_f(lo), _f(hi)]}
    return out


def paired_condition_diff(df: pd.DataFrame, metric: str, n_boot: int, rng) -> dict:
    """retrieval minus closed, resampling the same topics for both conditions."""
    a = _topic_sums(df[df.condition == "closed"])
    b = _topic_sums(df[df.condition == "retrieval"])
    topics = sorted(set(a.index) & set(b.index))
    if not topics:
        return {}
    a, b = a.loc[topics], b.loc[topics]
    point = _metrics({c: b[c].sum() for c in b.columns})[metric] - \
        _metrics({c: a[c].sum() for c in a.columns})[metric]
    idx = rng.integers(0, len(topics), size=(n_boot, len(topics)))
    sa, sb = a.to_numpy()[idx].sum(axis=1), b.to_numpy()[idx].sum(axis=1)
    diff = (_metrics({c: sb[:, j] for j, c in enumerate(b.columns)})[metric]
            - _metrics({c: sa[:, j] for j, c in enumerate(a.columns)})[metric])
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    return {"value": _f(point), "ci95": [_f(lo), _f(hi)], "n_topics": len(topics)}


SENSITIVITY_METRICS = ("pct_supported", "pct_topical_only", "pct_unsupported",
                       "pct_cannot_judge", "unsup_or_topical_given_exists")


def sensitivity_exists_correct(df: pd.DataFrame, models: list, conditions: list,
                               n_boot: int, rng) -> dict:
    """Layer-2 rates over citations whose reference is `exists_correct` only.

    The layer-1 validation found that some references labelled
    `exists_metadata_error` are really fabricated references whose generic title
    matches an unrelated paper; the judge then reads that paper's abstract. Dropping
    them shows how much they move the layer-2 rates. Every rate here is a share of
    exists_correct citation instances (so pct_* equals "given exists").
    """
    sub = df[df.exist_label.eq("exists_correct")]
    out = {"n_excluded_metadata_error": int(df.exist_label.eq("exists_metadata_error").sum())}
    for model in models + ["ALL"]:
        for cond in conditions + ["ALL"]:
            if model != "ALL" and cond == "ALL":
                continue
            g = sub[((sub.model == model) | (model == "ALL"))
                    & ((sub.condition == cond) | (cond == "ALL"))]
            if len(g):
                s = summarize(g, n_boot, rng)
                out[f"{model}|{cond}"] = {"n_instances": s["n_instances"],
                                          **{k: s[k] for k in SENSITIVITY_METRICS}}
    return out


def _f(x) -> float | None:
    x = float(x)
    return None if not np.isfinite(x) else round(x, 6)


# --- judge vs human ---------------------------------------------------------------

def _agreement(ref: dict, other: dict) -> dict:
    """Agreement of `other` labels with reference labels `ref` (both: instance_id -> label)."""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    pairs = [(ref[i], other[i]) for i in ref
             if i in other and ref[i] in SUPPORT_LABELS and other[i] in SUPPORT_LABELS]
    if len(pairs) < 2:
        return {"n": len(pairs)}
    h, j = zip(*pairs)
    hb = ["supported" if x == "supported" else "not" for x in h]
    jb = ["supported" if x == "supported" else "not" for x in j]
    labels = list(SUPPORT_LABELS)
    # Treating "not supported" (topical_only or unsupported) as a flag raised by the judge:
    # precision = flags the reference agrees with; recall = reference flags the judge raised.
    flagged = [(a != "supported", b != "supported") for a, b in pairs]
    n_judge_flags = sum(b for _, b in flagged)
    n_ref_flags = sum(a for a, _ in flagged)
    n_both = sum(a and b for a, b in flagged)
    return {
        "n": len(pairs),
        "flag_precision": _f(n_both / n_judge_flags) if n_judge_flags else None,
        "flag_recall": _f(n_both / n_ref_flags) if n_ref_flags else None,
        "agreement": _f(np.mean([a == b for a, b in pairs])),
        "kappa_3way": _f(cohen_kappa_score(h, j, labels=labels)),
        "kappa_binary": _f(cohen_kappa_score(hb, jb)),
        "labels": labels,
        "confusion_rows_ref_cols_judge": confusion_matrix(h, j, labels=labels).tolist(),
        "ref_rates": {lab: _f(np.mean([x == lab for x in h])) for lab in labels},
        "judge_rates": {lab: _f(np.mean([x == lab for x in j])) for lab in labels},
    }


def judge_agreement(cfg: dict) -> dict | None:
    """Main judge and second judge against human labels, and against each other."""
    results = cfg_path(cfg, "results")
    human = {r["instance_id"]: r["human_label"]
             for r in read_jsonl(cfg_path(cfg, "annotations") / "human.jsonl")}
    j1 = {r["instance_id"]: r["label"] for r in read_jsonl(results / "support.jsonl")}
    j2 = {r["instance_id"]: r["label"] for r in read_jsonl(results / "support_judge2.jsonl")}
    out: dict = {"judge1": cfg["judge"]["name"],
                 "judge2": (cfg.get("second_judge") or {}).get("name")}
    if human:
        out["n_human_labeled"] = len(human)
        out["n_human_cannot_judge"] = sum(1 for v in human.values() if v == "cannot_judge")
        out["judge1_vs_human"] = _agreement(human, j1)
        if j2:
            out["judge2_vs_human"] = _agreement(human, j2)
    if j2:
        out["judge2_vs_judge1"] = _agreement(j1, {i: j2[i] for i in j2 if i in j1})
    return out if len(out) > 2 else None


# --- existence check vs human (layer 1) -------------------------------------------

def exist_validation_from(pipeline: dict, human: dict) -> dict | None:
    """Validate layer-1 labels against human lookups.

    pipeline: ref_id -> pipeline label for EVERY checked reference (the population);
    human:    ref_id -> human label for the sample (stratified by pipeline label).

    Because the sample is stratified by pipeline label, per-label precision is unbiased,
    and the population can be re-weighted: corrected share of human label H =
    sum over pipeline labels L of share(L) * P(H | L), with `cannot_verify` dropped.
    """
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    from .annotate import EXIST_HUMAN_LABELS, EXIST_PIPELINE_LABELS

    pairs = [(pipeline[i], human[i]) for i in human if i in pipeline]
    if not pairs:
        return None
    decided = ("exists_correct", "exists_metadata_error", "fabricated")
    out: dict = {
        "n": len(pairs),
        "n_cannot_verify": sum(1 for _, h in pairs if h == "cannot_verify"),
        "pipeline_labels": list(EXIST_PIPELINE_LABELS),
        "human_labels": list(EXIST_HUMAN_LABELS),
        "confusion_rows_pipeline_cols_human": confusion_matrix(
            [p for p, _ in pairs], [h for _, h in pairs],
            labels=list(EXIST_PIPELINE_LABELS) + ["cannot_verify"],
        )[: len(EXIST_PIPELINE_LABELS)].tolist(),
    }
    # Human label distribution within each pipeline label (cannot_verify excluded).
    given = {}
    for lab in EXIST_PIPELINE_LABELS:
        hs = [h for p, h in pairs if p == lab and h in decided]
        given[lab] = {"n": len(hs), **{h: _f(np.mean([x == h for x in hs])) if hs else None
                                       for h in decided}}
    out["human_given_pipeline"] = given
    out["precision"] = {lab: given[lab][lab] for lab in decided}

    # Kappa where both sides made a decision (pipeline's unresolved is a triage bucket).
    both = [(p, h) for p, h in pairs if p in decided and h in decided]
    if len(both) >= 2:
        p3, h3 = zip(*both)
        pb = ["exists" if x != "fabricated" else "fabricated" for x in p3]
        hb = ["exists" if x != "fabricated" else "fabricated" for x in h3]
        out.update({
            "n_decided": len(both),
            "agreement": _f(np.mean([a == b for a, b in both])),
            "kappa_3way": _f(cohen_kappa_score(p3, h3, labels=list(decided))),
            "kappa_binary": _f(cohen_kappa_score(pb, hb, labels=["exists", "fabricated"])),
        })

    # Population shares, as the pipeline labels them and corrected by the human sample.
    counts = {lab: sum(1 for v in pipeline.values() if v == lab) for lab in EXIST_PIPELINE_LABELS}
    total = sum(counts.values())
    out["pipeline_share"] = {lab: _f(counts[lab] / total) for lab in EXIST_PIPELINE_LABELS}
    present = [lab for lab in EXIST_PIPELINE_LABELS if counts[lab]]
    if all(given[lab]["n"] for lab in present):
        out["corrected_share"] = {
            h: _f(sum(counts[lab] / total * given[lab][h] for lab in present)) for h in decided}
    return out


def exist_validation(cfg: dict) -> dict | None:
    from .annotate import ref_id

    pipeline = {ref_id(r["gen_id"], r["key"]): r["label"]
                for r in read_jsonl(cfg_path(cfg, "results") / "exist.jsonl")}
    human = {r["instance_id"]: r["human_label"]
             for r in read_jsonl(cfg_path(cfg, "annotations") / "exist_human.jsonl")}
    return exist_validation_from(pipeline, human) if human else None


# --- LaTeX outputs ---------------------------------------------------------------

def _pct(x) -> str:
    return "--" if x is None else f"{100 * x:.1f}\\%"


def _num(x, nd=2) -> str:
    return "--" if x is None else f"{x:.{nd}f}"


def _macro(name: str) -> str:
    name = re.sub(r"[^A-Za-z]", "", name.title())
    return name


def write_numbers_tex(summary: dict, path) -> None:
    lines = ["% AUTO-GENERATED by citeaudit.analyze -- do not edit by hand.", ""]

    def add(name, value):
        lines.append(f"\\newcommand{{\\{_macro(name)}}}{{{value}}}")

    st = summary.get("settings") or {}
    if st:
        add("set title match", f"{st['title_match']:.2f}")
        add("set title partial", f"{st['title_partial']:.2f}")
        add("set year tolerance", str(st["year_tolerance"]))
        add("set top k", str(st["top_k"]))
        add("set abstract chars", str(st["abstract_chars"]))
        add("set n citations", str(st["n_citations"]))
        add("set n bootstrap", f"{st['n_bootstrap']:,}")
        add("set n per stratum", str(st["n_per_stratum"]))
        add("set n exist per label", str(st["n_exist_per_label"]))
    cn = summary.get("counts") or {}
    if cn:
        add("n paragraphs generated", f"{cn['generations']:,}")
        add("n references checked", f"{cn['references_checked']:,}")
        add("n support judgments", f"{cn['support_judgments']:,}")
    allall = summary["groups"]["ALL|ALL"]
    add("n instances total", f"{allall['n_instances']:,}")
    add("n generations total", f"{allall['n_generations']:,}")
    add("n topics", f"{allall['n_topics']}")
    add("n models", f"{len(summary['models'])}")
    for cond in ["ALL"] + summary["conditions"]:
        g = summary["groups"].get(f"ALL|{cond}")
        if not g:
            continue
        p = f"{cond} "
        add(p + "n", f"{g['n_instances']:,}")
        for k in ["pct_fabricated", "pct_unresolved", "pct_meta_err", "pct_unsupported",
                  "pct_topical_only", "pct_supported", "pct_cannot_judge", "pct_exist_flag",
                  "pct_full_flag", "pct_full_flag_strict", "unsup_given_exists",
                  "unsup_or_topical_given_exists", "missed_share", "missed_share_strict"]:
            v = g[k]
            add(p + k.replace("_", " "), _pct(v["value"]))
            add(p + k.replace("_", " ") + " lo", _pct(v["ci95"][0]))
            add(p + k.replace("_", " ") + " hi", _pct(v["ci95"][1]))
        for k in ["hidden_ratio", "hidden_ratio_strict"]:
            v = g[k]
            add(p + k.replace("_", " "), _num(v["value"]))
            add(p + k.replace("_", " ") + " lo", _num(v["ci95"][0]))
            add(p + k.replace("_", " ") + " hi", _num(v["ci95"][1]))
    for metric, d in summary.get("condition_diff", {}).get("ALL", {}).items():
        if d:
            add(f"diff {metric.replace('_', ' ')}", _pct(d["value"]))
    # Sensitivity: layer 2 over exists_correct references only (e.g. \SensRetrievalPctTopicalOnly).
    sens = summary.get("sensitivity_exists_correct") or {}
    if sens:
        add("sens n excluded metadata error", f"{sens['n_excluded_metadata_error']:,}")
    for cond in ["ALL"] + summary["conditions"]:
        g = sens.get(f"ALL|{cond}")
        if not g:
            continue
        p = f"sens {cond} "
        add(p + "n", f"{g['n_instances']:,}")
        for k in SENSITIVITY_METRICS:
            v = g[k]
            add(p + k.replace("_", " "), _pct(v["value"]))
            add(p + k.replace("_", " ") + " lo", _pct(v["ci95"][0]))
            add(p + k.replace("_", " ") + " hi", _pct(v["ci95"][1]))
    ag = summary.get("judge_agreement") or {}
    for key, prefix in [("judge1_vs_human", "judge one"), ("judge2_vs_human", "judge two"),
                        ("judge2_vs_judge1", "judge two vs one")]:
        a = ag.get(key)
        if a and a.get("kappa_3way") is not None:
            add(f"{prefix} n", str(a["n"]))
            add(f"{prefix} kappa", _num(a["kappa_3way"]))
            add(f"{prefix} kappa binary", _num(a["kappa_binary"]))
            add(f"{prefix} agreement", _pct(a["agreement"]))
            add(f"{prefix} flag precision", _pct(a.get("flag_precision")))
            add(f"{prefix} flag recall", _pct(a.get("flag_recall")))
            for lab in a["labels"]:
                add(f"{prefix} rate {lab.replace('_', ' ')}", _pct(a["judge_rates"][lab]))
                if key != "judge2_vs_judge1":
                    add(f"{prefix} ref rate {lab.replace('_', ' ')}", _pct(a["ref_rates"][lab]))
    # Layer-1 validation. Shares here are per cited reference, not per citation instance.
    ev = summary.get("exist_validation") or {}
    if ev:
        add("exist human n", str(ev["n"]))
        add("exist human cannot verify", str(ev["n_cannot_verify"]))
        if ev.get("kappa_3way") is not None:
            add("exist human n decided", str(ev["n_decided"]))
            add("exist kappa", _num(ev["kappa_3way"]))
            add("exist kappa binary", _num(ev["kappa_binary"]))
            add("exist agreement", _pct(ev["agreement"]))
        for lab, v in ev["precision"].items():
            add(f"exist prec {lab.replace('_', ' ')}", _pct(v))
        unres = ev["human_given_pipeline"]["unresolved"]
        if unres["n"]:
            add("exist unresolved n", str(unres["n"]))
            add("exist unresolved fabricated", _pct(unres["fabricated"]))
            add("exist unresolved exists", _pct((unres["exists_correct"] or 0)
                                                + (unres["exists_metadata_error"] or 0)))
        for lab, v in ev["pipeline_share"].items():
            add(f"exist pipeline pct {lab.replace('_', ' ')}", _pct(v))
        for lab, v in (ev.get("corrected_share") or {}).items():
            add(f"exist corrected pct {lab.replace('_', ' ')}", _pct(v))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


MODEL_DISPLAY = {"gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite", "llama3.1-8b": "Llama 3.1 8B",
                 "qwen2.5-7b": "Qwen2.5 7B", "claude-opus-5.5": "Claude Opus 5.5"}


def write_main_table(summary: dict, path) -> None:
    """Per model x condition rates. `Missed' = share of strictly flagged citations
    (existence error, unsupported or topical-only) that an existence-only check misses."""
    head = ("\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
            "Model & Condition & $N$ & Fabr. & Unres. & Meta err. & Unsupp. & Topical & Missed \\\\\n"
            "\\midrule\n")
    body = []
    for key, g in summary["groups"].items():
        model, cond = key.split("|")
        if model == "ALL" and cond == "ALL":
            continue
        if model == "ALL" and body and not body[-1].startswith(("\\midrule", "All models")):
            body.append("\\midrule")
        name = "All models" if model == "ALL" else MODEL_DISPLAY.get(model, model).replace("_", "\\_")
        body.append(" & ".join([
            name, cond, str(g["n_instances"]),
            _pct(g["pct_fabricated"]["value"]), _pct(g["pct_unresolved"]["value"]),
            _pct(g["pct_meta_err"]["value"]), _pct(g["pct_unsupported"]["value"]),
            _pct(g["pct_topical_only"]["value"]), _pct(g["missed_share_strict"]["value"]),
        ]) + " \\\\")
    tex = ("% AUTO-GENERATED by citeaudit.analyze -- do not edit by hand.\n" + head +
           "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tex, encoding="utf-8", newline="\n")


def _settings(cfg: dict) -> dict:
    """Method constants the paper states, so the text cannot drift from the config."""
    v, r, a = cfg["verification"], cfg["retrieval"], cfg["annotation"]
    return {"title_match": v["title_match"], "title_partial": v["title_partial"],
            "year_tolerance": v["year_tolerance"], "top_k": r["top_k"],
            "abstract_chars": r["abstract_chars"], "n_citations": cfg["generation"]["n_citations"],
            "n_bootstrap": cfg["analysis"]["n_bootstrap"], "n_per_stratum": a["n_per_stratum"],
            "n_exist_per_label": a.get("n_exist_per_label", 15)}


def copy_prompts(paper_dir) -> None:
    """Copy the prompt templates next to the paper for its appendix (\\VerbatimInput)."""
    from .config import repo_path

    out = paper_dir / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(repo_path("prompts").glob("*.txt")):
        (out / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")


# --- main ------------------------------------------------------------------------

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    n_boot = cfg["analysis"]["n_bootstrap"]
    rng = np.random.default_rng(cfg["seed"])

    df = build_instances(cfg)
    results = cfg_path(cfg, "results")
    df.sort_values("instance_id").to_csv(results / "instances.csv", index=False,
                                         lineterminator="\n")

    models = sorted(df.model.unique())
    conditions = [c for c in cfg["conditions"] if c in set(df.condition)]
    groups = {}
    for model in models + ["ALL"]:
        for cond in conditions + ["ALL"]:
            sub = df[((df.model == model) | (model == "ALL")) & ((df.condition == cond) | (cond == "ALL"))]
            if model != "ALL" and cond == "ALL":
                continue
            if len(sub):
                groups[f"{model}|{cond}"] = summarize(sub, n_boot, rng)

    diffs = {}
    if {"closed", "retrieval"} <= set(conditions):
        for model in models + ["ALL"]:
            sub = df if model == "ALL" else df[df.model == model]
            diffs[model] = {m: paired_condition_diff(sub, m, n_boot, rng)
                            for m in ["pct_fabricated", "pct_unsupported", "unsup_given_exists",
                                      "pct_full_flag"]}

    # Drawn after the main results so it does not shift their bootstrap draws.
    sens = sensitivity_exists_correct(df, models, conditions, n_boot, rng)

    summary = {
        "run_name": cfg["run_name"], "seed": cfg["seed"], "n_bootstrap": n_boot,
        "models": models, "conditions": conditions, "groups": groups,
        "condition_diff": diffs, "sensitivity_exists_correct": sens,
        "judge_agreement": judge_agreement(cfg),
        "exist_validation": exist_validation(cfg),
        "unparseable_generations": sum(1 for g in iter_generations(cfg) if not g["parsed"]),
        "counts": {
            "generations": sum(1 for _ in iter_generations(cfg)),
            "references_checked": sum(1 for _ in read_jsonl(results / "exist.jsonl")),
            "support_judgments": sum(1 for _ in read_jsonl(results / "support.jsonl")),
        },
        "settings": _settings(cfg),
    }
    write_json(results / "summary.json", summary)
    paper = cfg_path(cfg, "paper")
    write_numbers_tex(summary, paper / "numbers.tex")
    write_main_table(summary, paper / "tables" / "main_table.tex")
    copy_prompts(paper)

    a = groups["ALL|ALL"]
    print(f"{a['n_instances']} citation instances, {a['n_generations']} paragraphs, "
          f"{a['n_topics']} topics")
    print(f"existence-only check flags {_pct(a['pct_exist_flag']['value'])}; "
          f"two-layer check flags {_pct(a['pct_full_flag']['value'])} "
          f"(hidden ratio {_num(a['hidden_ratio']['value'])})")
    print(f"wrote {results / 'summary.json'} and {paper / 'numbers.tex'}")


if __name__ == "__main__":
    main()
