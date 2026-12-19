#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
BONFERRONI_M = 8
ALPHA_CORRECTED = ALPHA / BONFERRONI_M

RISKS = {"t1_r1": "T1 R1", "t2_r1_1": "T2 R1 (1)", "t2_r1_2": "T2 R1 (2)",
         "t2_r2": "T2 R2", "t2_r4": "T2 R4", "t3_r3": "T3 R3", "t4_r5": "T4 R5"}
ERROR, NO_ERROR = {"Incorrect fix", "Not fixed"}, {"Avoided", "Fixed"}

FORMULA_PARTS = ["t1_p1_correct", "t2_p1_correct", "t2_p2_correct", "t2_p3_correct",
                 "t2_p5_correct", "t3_p1_correct", "t4_p1_correct", "t4_p2_correct"]

TASKS = ["t1", "t2", "t3", "t4"]


def seconds(v):
    parts = str(v).strip().split(":")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        h, m, s = map(int, parts)
        return h * 3600 + m * 60 + s
    return np.nan


def mann_whitney_exact(x, y):
    """Exact two-sided Mann-Whitney U test, valid with ties (permutation of ranks)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n = len(x), len(x) + len(y)
    ranks2 = np.rint(2 * stats.rankdata(np.concatenate([x, y]))).astype(int)
    counts = np.zeros((n1 + 1, ranks2.sum() + 1))
    counts[0, 0] = 1
    for r in ranks2:
        counts[1:, r:] += counts[:-1, :-r].copy()
    dist = counts[n1]
    sums = np.arange(len(dist))
    mean2 = n1 * (n + 1)
    observed = abs(ranks2[:n1].sum() - mean2)
    p = dist[np.abs(sums - mean2) >= observed].sum() / dist.sum()
    u = ranks2[:n1].sum() / 2 - n1 * (n1 + 1) / 2
    return u, min(p, 1.0)


def wilson(k, n, z=1.959964):
    """Wilson score 95% interval for a proportion k/n."""
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def fisher_test(s_k, s_n, k_k, k_n):
    row = {"sheets": s_k, "sheets_n": s_n, "kale": k_k, "kale_n": k_n}
    if 0 < s_k + k_k < s_n + k_n:
        row["p_value"] = stats.fisher_exact([[s_k, s_n - s_k], [k_k, k_n - k_k]])[1]
        p1, p2 = s_k / s_n, k_k / k_n
        (l1, u1), (l2, u2) = wilson(s_k, s_n), wilson(k_k, k_n)
        row.update(effect_size=p1 - p2, effect_size_measure="rate difference, Sheets - Kale",
                   ci_low=p1 - p2 - np.hypot(p1 - l1, u2 - p2),
                   ci_high=p1 - p2 + np.hypot(u1 - p1, p2 - l2))
    return row


def risk_test(df, col):
    counts = {}
    for cond in ["Sheets", "Kale"]:
        outcomes = df.loc[df["Condition"] == cond, col].str.strip()
        counts[cond] = (outcomes.isin(ERROR).sum(), outcomes.isin(NO_ERROR).sum())
    (s_err, s_ok), (k_err, k_ok) = counts["Sheets"], counts["Kale"]
    return {"measure": "participants with error",
            **fisher_test(s_err, s_err + s_ok, k_err, k_err + k_ok)}


def rank_test(x, y, measure):
    u, p = mann_whitney_exact(x, y)
    return {"measure": measure, "sheets": np.median(x), "sheets_n": len(x),
            "kale": np.median(y), "kale_n": len(y), "U": u, "p_value": p,
            "effect_size": 1 - u / (len(x) * len(y)),
            "effect_size_measure": "Vargha-Delaney A, Kale > Sheets"}


def analyse(df):
    sheets, kale = df["Condition"] == "Sheets", df["Condition"] == "Kale"
    rows = []

    for col, name in RISKS.items():
        rows.append({"family": "risk errors", "comparison": name,
                     "test": "Fisher exact", **risk_test(df, col)})

    correct = df[FORMULA_PARTS].apply(lambda c: c.str.strip().str.upper().map(
        {"TRUE": 1.0, "FALSE": 0.0}))
    score = correct.fillna(0).sum(axis=1)
    attempted_all = correct.notna().all(axis=1)
    for label, keep in [("all participants, unattempted parts scored 0", True),
                        ("participants who attempted every part", attempted_all)]:
        rows.append({"family": "formula correctness", "comparison": label,
                     "test": "Mann-Whitney U exact",
                     **rank_test(score[sheets & keep], score[kale & keep],
                                 "median parts correct (of 8)")})

    errors = df[list(RISKS)].apply(lambda c: c.str.strip().isin(ERROR)).sum(axis=1)
    rows.append({"family": "risk errors per participant",
                 "comparison": "risk instances ending in an error, all 7 risks",
                 "test": "Mann-Whitney U exact",
                 **rank_test(errors[sheets], errors[kale], "median errors per participant")})

    t4 = correct[["t4_p1_correct", "t4_p2_correct"]]
    assessed, both = t4.notna().all(axis=1), (t4 == 1).all(axis=1)
    s_ok, s_n = (both & sheets).sum(), (assessed & sheets).sum()
    k_ok, k_n = (both & kale).sum(), (assessed & kale).sum()
    rows.append({"family": "task 4 correctness", "comparison": "T4 both formulas correct",
                 "test": "Fisher exact", "measure": "participants with both correct",
                 **fisher_test(s_ok, s_n, k_ok, k_n)})

    for t in TASKS:
        secs = df[f"{t}_time"].map(seconds)  # timed-out and excluded times left out
        rows.append({"family": "task time", "comparison": f"{t.upper()} time",
                     "test": "Mann-Whitney U exact",
                     **rank_test(secs[sheets].dropna(), secs[kale].dropna(),
                                 "median seconds")})

    out = pd.DataFrame(rows)
    corrected = out["family"].isin(["risk errors", "formula correctness"])
    out.loc[corrected, "bonferroni_alpha"] = ALPHA_CORRECTED
    has_p = corrected & out["p_value"].notna()
    out.loc[has_p, "significant"] = np.where(
        out.loc[has_p, "p_value"] < ALPHA_CORRECTED, "yes", "no")
    out["p_value"] = out["p_value"].round(4)
    out[["effect_size", "ci_low", "ci_high"]] = out[["effect_size", "ci_low", "ci_high"]].round(2)
    cols = ["family", "comparison", "test", "measure", "sheets", "sheets_n",
            "kale", "kale_n", "U", "p_value", "bonferroni_alpha", "significant",
            "effect_size", "effect_size_measure", "ci_low", "ci_high"]
    return out.reindex(columns=cols)


def main():
    ap = argparse.ArgumentParser(description="Statistical tests for the Kale study.")
    ap.add_argument("--data", type=Path, default=Path("data/study_data.csv"))
    ap.add_argument("--out", type=Path, default=Path("analysis_results.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    results = analyse(df)
    results.to_csv(args.out, index=False, float_format="%g")
    print(results.to_string(index=False))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
