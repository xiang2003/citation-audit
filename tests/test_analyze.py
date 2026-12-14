import numpy as np
import pandas as pd

from citeaudit.analyze import CATEGORIES, _metrics, summarize


def _df(rows):
    df = pd.DataFrame(rows, columns=["topic_id", "gen_id", "category", "meta_err"])
    df["exists"] = ~df.category.isin(["fabricated", "unresolved"])
    df["is_unsupported"] = df.category.eq("unsupported")
    df["is_topical"] = df.category.eq("topical_only")
    df["exist_flag"] = ~df.exists | df.meta_err
    df["full_flag"] = df.exist_flag | df.is_unsupported
    df["full_flag_strict"] = df.full_flag | df.is_topical
    for c in CATEGORIES:
        df[f"cat_{c}"] = df.category.eq(c)
    return df


def test_hidden_ratio_point_estimate():
    df = _df([
        ("t1", "g1", "supported", False),
        ("t1", "g1", "unsupported", False),   # hidden error
        ("t1", "g1", "fabricated", False),    # caught by existence check
        ("t2", "g2", "supported", True),      # metadata error, caught
        ("t2", "g2", "unsupported", False),   # hidden error
        ("t2", "g2", "topical_only", False),
    ])
    s = summarize(df, n_boot=200, rng=np.random.default_rng(0))
    assert s["n_instances"] == 6
    assert s["pct_exist_flag"]["value"] == round(2 / 6, 6)
    assert s["pct_full_flag"]["value"] == round(4 / 6, 6)
    assert s["hidden_ratio"]["value"] == 2.0
    assert s["hidden_ratio_strict"]["value"] == 2.5
    assert s["unsup_given_exists"]["value"] == round(2 / 5, 6)
    lo, hi = s["pct_full_flag"]["ci95"]
    assert lo <= s["pct_full_flag"]["value"] <= hi


def test_metrics_handle_zero_denominator():
    sums = {k: 0.0 for k in ["n", "meta_err", "exists", "exist_flag", "full_flag",
                             "full_flag_strict", "is_unsupported", "is_topical"]}
    sums.update({f"cat_{c}": 0.0 for c in CATEGORIES})
    sums["n"] = 1.0
    m = _metrics(sums)
    assert np.isnan(m["hidden_ratio"])


def test_sensitivity_drops_metadata_error_references():
    from citeaudit.analyze import sensitivity_exists_correct

    df = _df([
        ("t1", "g1", "supported", False),
        ("t1", "g1", "topical_only", True),    # metadata error: excluded
        ("t1", "g1", "fabricated", False),     # not an existing reference: excluded
        ("t2", "g2", "topical_only", False),
        ("t2", "g2", "unsupported", True),     # metadata error: excluded
    ])
    df["exist_label"] = np.where(df.category.eq("fabricated"), "fabricated",
                                 np.where(df.meta_err, "exists_metadata_error", "exists_correct"))
    df["model"], df["condition"] = "m", "closed"
    s = sensitivity_exists_correct(df, ["m"], ["closed"], n_boot=100, rng=np.random.default_rng(0))
    assert s["n_excluded_metadata_error"] == 2
    a = s["ALL|ALL"]
    assert a["n_instances"] == 2
    assert a["pct_topical_only"]["value"] == 0.5
    assert a["pct_unsupported"]["value"] == 0.0
    assert a["unsup_or_topical_given_exists"]["value"] == 0.5
    assert s["m|closed"]["n_instances"] == 2
