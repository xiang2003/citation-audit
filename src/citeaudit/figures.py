"""Stage 5: figures for the paper, drawn only from results/summary.json.

    python -m citeaudit.figures --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import cfg_path, load_config, read_json  # noqa: E402

# Okabe-Ito palette (colour-blind safe); ordered from "fine" to "worst".
STACK = [
    ("supported", "Supported", "#009E73"),
    ("topical_only", "Topical only", "#F0E442"),
    ("cannot_judge", "Cannot judge", "#BBBBBB"),
    ("unsupported", "Unsupported", "#E69F00"),
    ("unresolved", "Unresolved", "#56B4E9"),
    ("fabricated", "Fabricated", "#D55E00"),
]


# Short display names for axis labels; unknown model ids are shown as they are.
DISPLAY = {"gemini-3.5-flash-lite": "Gemini 3.5\nFlash-Lite", "llama3.1-8b": "Llama 3.1\n8B",
           "qwen2.5-7b": "Qwen2.5\n7B", "claude-opus-5.5": "Claude\nOpus 5.5"}


def _group_label(key: str) -> str:
    model, cond = key.split("|")
    return f"{DISPLAY.get(model, model)}\n({cond})"


def _style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})


def fig_breakdown(summary: dict, out_dir) -> None:
    keys = [k for k in summary["groups"] if not k.startswith("ALL|") and not k.endswith("|ALL")]
    labels = [_group_label(k) for k in keys]
    fig, ax = plt.subplots(figsize=(max(4.0, 1.0 * len(keys) + 2), 3.4))
    bottom = np.zeros(len(keys))
    for cat, name, color in STACK:
        vals = np.array([summary["groups"][k][f"pct_{cat}"]["value"] or 0 for k in keys]) * 100
        ax.bar(labels, vals, bottom=bottom, color=color, label=name, edgecolor="white", lw=0.5)
        bottom += vals
    ax.set_ylabel("Citation instances (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=1, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.savefig(out_dir / "fig1_breakdown.pdf")
    fig.savefig(out_dir / "fig1_breakdown.png", dpi=200)
    plt.close(fig)


def fig_detection(summary: dict, out_dir) -> None:
    conds = summary["conditions"]
    metrics = [("pct_exist_flag", "Existence check only", "#56B4E9"),
               ("pct_full_flag", "+ unsupported", "#E69F00"),
               ("pct_full_flag_strict", "+ unsupported or topical only", "#D55E00")]
    x = np.arange(len(conds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for i, (m, name, color) in enumerate(metrics):
        vals, err = [], [[], []]
        for c in conds:
            g = summary["groups"][f"ALL|{c}"][m]
            v = (g["value"] or 0) * 100
            lo, hi = [(b or 0) * 100 for b in g["ci95"]]
            vals.append(v)
            err[0].append(max(0, v - lo))
            err[1].append(max(0, hi - v))
        ax.bar(x + (i - (len(metrics) - 1) / 2) * w, vals, w, yerr=err, capsize=3, color=color, label=name)
    ax.set_xticks(x, conds)
    ax.set_ylabel("Citations flagged as erroneous (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    fig.savefig(out_dir / "fig2_detection.pdf")
    fig.savefig(out_dir / "fig2_detection.png", dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    summary = read_json(cfg_path(cfg, "results") / "summary.json")
    out = cfg_path(cfg, "paper") / "figures"
    out.mkdir(parents=True, exist_ok=True)
    _style()
    fig_breakdown(summary, out)
    fig_detection(summary, out)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
