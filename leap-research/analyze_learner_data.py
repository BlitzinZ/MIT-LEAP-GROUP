"""Learner-data analysis for the 2.25.1x LLM study.

Outputs are written to outputs/data_analysis/.
The script intentionally reports associations/trends; it does not claim causality.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "learner"
OUT = ROOT / "outputs" / "data_analysis"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "sessions": "LTI_edX_MIT_Cambridge.adaptivesessions_20251211.json",
    "assessments": "LTI_edX_MIT_Cambridge.assessmentresults_20251211.json",
    "responses": "LTI_edX_MIT_Cambridge.userresponses_20251211.json",
    "surveys": "LTI_edX_MIT_Cambridge.surveysubmissions_20251211.json",
}
CONDITION_ORDER = ["STATIC_MCQ", "ADAPTIVE_MCQ", "FEYNMAN_TECHNIQUE"]


def load_json(name: str):
    with open(DATA / FILES[name], encoding="utf-8") as f:
        return json.load(f)


def ci95(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    mean = values.mean()
    sem = stats.sem(values)
    margin = stats.t.ppf(0.975, len(values) - 1) * sem
    return mean - margin, mean + margin


def savefig(name: str):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close()


def build_paired_assessments(sessions, assessments):
    session_type = {s.get("sessionId"): s.get("type") for s in sessions}
    by_session = defaultdict(dict)
    for r in assessments:
        sid = r.get("sessionId")
        flag = r.get("isPreassessment")
        if sid and flag in (True, False):
            # If duplicates ever occur, keep the most recently encountered export row.
            by_session[sid][flag] = r

    rows = []
    for sid, pair in by_session.items():
        if True not in pair or False not in pair:
            continue
        condition = session_type.get(sid)
        if condition not in CONDITION_ORDER:
            continue
        pre = float(pair[True]["score"])
        post = float(pair[False]["score"])
        rows.append(
            {
                "sessionId": sid,
                "condition": condition,
                "pre_score": pre,
                "post_score": post,
                "improvement": post - pre,
                "pre_time_seconds": pair[True].get("timeSpentSeconds"),
                "post_time_seconds": pair[False].get("timeSpentSeconds"),
            }
        )
    return pd.DataFrame(rows)


def assessment_analysis(paired: pd.DataFrame):
    paired.to_csv(OUT / "paired_pre_post.csv", index=False)

    summary_rows = []
    for condition in CONDITION_ORDER:
        g = paired[paired["condition"] == condition]
        if g.empty:
            continue
        lo, hi = ci95(g["improvement"])
        summary_rows.append(
            {
                "condition": condition,
                "n": len(g),
                "mean_pre": g["pre_score"].mean(),
                "mean_post": g["post_score"].mean(),
                "mean_improvement": g["improvement"].mean(),
                "median_improvement": g["improvement"].median(),
                "sd_improvement": g["improvement"].std(ddof=1),
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "assessment_group_summary.csv", index=False)

    # Mean improvement with 95% confidence intervals.
    x = np.arange(len(summary))
    means = summary["mean_improvement"].to_numpy()
    lower = means - summary["ci95_low"].to_numpy()
    upper = summary["ci95_high"].to_numpy() - means
    plt.figure(figsize=(8, 5))
    plt.bar(x, means)
    plt.errorbar(x, means, yerr=np.vstack([lower, upper]), fmt="none", capsize=5)
    plt.xticks(x, summary["condition"], rotation=15)
    plt.ylabel("Post score − pre score")
    plt.title("Mean Assessment Improvement (95% CI)")
    savefig("01_mean_improvement_ci.png")

    # Distribution of individual improvements.
    groups = [paired.loc[paired["condition"] == c, "improvement"].to_numpy() for c in CONDITION_ORDER]
    plt.figure(figsize=(8, 5))
    plt.boxplot(groups, tick_labels=CONDITION_ORDER, showmeans=True)
    plt.axhline(0, linewidth=1)
    plt.xticks(rotation=15)
    plt.ylabel("Post score − pre score")
    plt.title("Distribution of Individual Assessment Improvement")
    savefig("02_improvement_distribution.png")

    # Mean pre/post score by condition.
    pre_means = [paired.loc[paired.condition == c, "pre_score"].mean() for c in CONDITION_ORDER]
    post_means = [paired.loc[paired.condition == c, "post_score"].mean() for c in CONDITION_ORDER]
    x = np.arange(len(CONDITION_ORDER))
    width = 0.36
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, pre_means, width, label="Pre")
    plt.bar(x + width / 2, post_means, width, label="Post")
    plt.xticks(x, CONDITION_ORDER, rotation=15)
    plt.ylim(0, 1)
    plt.ylabel("Mean assessment score")
    plt.title("Pre- and Post-Assessment Scores")
    plt.legend()
    savefig("03_pre_post_scores.png")

    return summary


def question_level_analysis(sessions, responses):
    session_type = {s.get("sessionId"): s.get("type") for s in sessions}
    rows = []
    for r in responses:
        sid = r.get("sessionId")
        rows.append(
            {
                "sessionId": sid,
                "condition": session_type.get(sid),
                "question_type": r.get("questionType"),
                "sequence_id": r.get("sequenceId"),
                "is_correct": r.get("isCorrect"),
                "response_time_seconds": r.get("timeNeededToAnswer"),
                "question_id": (r.get("questionId") or {}).get("$oid") if isinstance(r.get("questionId"), dict) else r.get("questionId"),
            }
        )
    df = pd.DataFrame(rows)
    df = df[df["condition"].isin(CONDITION_ORDER)].copy()
    df["is_correct_num"] = df["is_correct"].astype(float)
    df["response_time_seconds"] = pd.to_numeric(df["response_time_seconds"], errors="coerce")
    df.to_csv(OUT / "userresponses_with_condition.csv", index=False)

    by_type = (
        df.groupby(["condition", "question_type"], dropna=False)
        .agg(
            n=("is_correct_num", "size"),
            accuracy=("is_correct_num", "mean"),
            mean_response_time_seconds=("response_time_seconds", "mean"),
            median_response_time_seconds=("response_time_seconds", "median"),
        )
        .reset_index()
    )
    by_type.to_csv(OUT / "question_type_summary.csv", index=False)

    by_seq = (
        df.dropna(subset=["sequence_id"])
        .groupby(["condition", "sequence_id"])
        .agg(n=("is_correct_num", "size"), accuracy=("is_correct_num", "mean"))
        .reset_index()
        .sort_values(["condition", "sequence_id"])
    )
    by_seq.to_csv(OUT / "accuracy_by_sequence.csv", index=False)

    plt.figure(figsize=(9, 5))
    for condition in CONDITION_ORDER:
        g = by_seq[by_seq["condition"] == condition]
        if not g.empty:
            plt.plot(g["sequence_id"], g["accuracy"], marker="o", label=condition)
    plt.ylim(0, 1)
    plt.xlabel("Question sequence")
    plt.ylabel("Accuracy")
    plt.title("Question-Level Accuracy Across Sequence")
    plt.legend()
    savefig("04_accuracy_by_sequence.png")

    return by_type


def survey_analysis(sessions, surveys, paired):
    session_type = {s.get("sessionId"): s.get("type") for s in sessions}
    rows = []
    for s in surveys:
        numeric = [a.get("answer") for a in s.get("answers", []) if isinstance(a.get("answer"), (int, float))]
        if not numeric:
            continue
        rows.append(
            {
                "sessionId": s.get("sessionId"),
                "condition": session_type.get(s.get("sessionId")),
                "survey_name": s.get("surveyName"),
                "mean_item_score": float(np.mean(numeric)),
                "n_items": len(numeric),
            }
        )
    df = pd.DataFrame(rows)
    df = df[df["condition"].isin(CONDITION_ORDER)].copy()
    df.to_csv(OUT / "survey_session_scores.csv", index=False)

    if df.empty:
        return pd.DataFrame()

    summary = (
        df.groupby(["survey_name", "condition"])
        .agg(n=("mean_item_score", "size"), mean_score=("mean_item_score", "mean"), sd=("mean_item_score", "std"))
        .reset_index()
    )
    summary.to_csv(OUT / "survey_group_summary.csv", index=False)

    # Connect survey scores to learning improvement when both exist.
    merged = df.merge(paired[["sessionId", "improvement"]], on="sessionId", how="inner")
    merged.to_csv(OUT / "survey_vs_improvement.csv", index=False)
    return summary


def write_statistics(paired: pd.DataFrame):
    lines = []
    lines.append("Exploratory statistical checks\n")
    lines.append("These results show associations in the exported dataset and should not be interpreted as causal effects without confirming the study design/randomization.\n")

    for condition in CONDITION_ORDER:
        g = paired[paired.condition == condition]
        if len(g) >= 2:
            t, p = stats.ttest_rel(g["post_score"], g["pre_score"])
            lines.append(f"Paired pre/post t-test — {condition}: n={len(g)}, t={t:.3f}, p={p:.4g}")

    groups = [paired.loc[paired.condition == c, "improvement"].to_numpy() for c in CONDITION_ORDER]
    if all(len(g) >= 2 for g in groups):
        f, p = stats.f_oneway(*groups)
        h, pk = stats.kruskal(*groups)
        lines.append(f"\nOne-way ANOVA on improvement across conditions: F={f:.3f}, p={p:.4g}")
        lines.append(f"Kruskal-Wallis on improvement across conditions: H={h:.3f}, p={pk:.4g}")

    # Simple ANCOVA-style OLS: post ~ pre + condition dummies.
    # STATIC_MCQ is the reference condition.
    d_adaptive = (paired["condition"] == "ADAPTIVE_MCQ").astype(float).to_numpy()
    d_feynman = (paired["condition"] == "FEYNMAN_TECHNIQUE").astype(float).to_numpy()
    X = np.column_stack([np.ones(len(paired)), paired["pre_score"].to_numpy(), d_adaptive, d_feynman])
    y = paired["post_score"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta
    n, k = X.shape
    if n > k:
        sigma2 = residuals @ residuals / (n - k)
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        tvals = beta / se
        pvals = 2 * stats.t.sf(np.abs(tvals), df=n - k)
        names = ["intercept", "pre_score", "ADAPTIVE_MCQ vs STATIC_MCQ", "FEYNMAN_TECHNIQUE vs STATIC_MCQ"]
        lines.append("\nExploratory OLS (post_score ~ pre_score + condition; STATIC_MCQ reference):")
        for name, b, s, p in zip(names, beta, se, pvals):
            lines.append(f"  {name}: beta={b:.4f}, SE={s:.4f}, p={p:.4g}")

    (OUT / "statistical_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    sessions = load_json("sessions")
    assessments = load_json("assessments")
    responses = load_json("responses")
    surveys = load_json("surveys")

    paired = build_paired_assessments(sessions, assessments)
    summary = assessment_analysis(paired)
    question_level_analysis(sessions, responses)
    survey_analysis(sessions, surveys, paired)
    write_statistics(paired)

    print("\nPaired pre/post summary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved analysis outputs to: {OUT}")


if __name__ == "__main__":
    main()
