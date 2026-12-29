"""
Shafia's part, step 2: evaluation and model comparison.

Run:  python src/evaluation.py     (after src/models.py)

Reads results/test_predictions.csv and results/model_info.csv and writes
  results/metrics.csv            the file the course checker reads: one row per model, primary metric
                                 (macro F1) on the test rows, with a 95% bootstrap interval
  results/extra_metrics.csv      other numbers for the report: accuracy, precision and recall for
                                 'yes', ROC AUC, confusion-matrix counts
  results/model_comparison.csv   each pair of models: the difference in macro F1 and its 95% interval
  results/comparison.txt         the comparison in plain sentences (requirement T6), for the report
  results/figures/fig6_model_intervals.png

How the intervals are made (requirements 6 and 7 of the handout)
  * Bootstrap: draw 8,180 test rows WITH replacement, score every model on that same draw, repeat
    1,000 times. The 2.5% and 97.5% points of the 1,000 scores are the 95% interval.
  * All models are scored on the SAME 1,000 draws ("paired"). So for two models we can also look at
    the 1,000 differences. If the 95% interval of the difference does not contain 0, one model is
    better by more than the uncertainty in the estimates.
  * Only the test rows are used here. Nothing is fitted in this file.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, SEED

BOOTSTRAP = 1000
METRIC = "f1_macro"                     # the primary metric registered in project.json
FIG = os.path.join(RESULTS, "figures")
os.makedirs(FIG, exist_ok=True)


def score(y, yhat):
    """Macro F1: the F1 of 'yes' and the F1 of 'no', averaged with equal weight."""
    return f1_score(y, yhat, average="macro", zero_division=0)


def bootstrap_scores(y, preds, b=BOOTSTRAP, seed=SEED):
    """Score every model on the same b resamples of the test rows. Returns {model: array of b scores}."""
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = [rng.integers(0, n, n) for _ in range(b)]
    return {name: np.array([score(y[i], yhat[i]) for i in draws]) for name, yhat in preds.items()}


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    pred = pd.read_csv(os.path.join(RESULTS, "test_predictions.csv")).sort_values("row_id")
    info = pd.read_csv(os.path.join(RESULTS, "model_info.csv"))
    y = pred["label"].to_numpy()
    preds = {m: pred["pred_" + m].to_numpy() for m in info["model"]}
    print(f"test rows: {len(y)}, yes-rate {y.mean():.3%}, {BOOTSTRAP} bootstrap resamples")

    boot = bootstrap_scores(y, preds)

    # ---------------------------------------------------------------- metrics.csv (the checker's file)
    rows = []
    for _, r in info.iterrows():
        lo, hi = interval(boot[r["model"]])
        rows.append({"model": r["model"], "family": r["family"], "engine": r["engine"], "metric": METRIC,
                     "value": round(score(y, preds[r["model"]]), 4),
                     "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(RESULTS, "metrics.csv"), index=False)
    print("\nmetrics.csv\n" + met.to_string(index=False))

    # ---------------------------------------------------------------- extra numbers for the report
    extra = []
    for m in info["model"]:
        yh = preds[m]
        tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
        prob = pred.get("prob_" + m)
        extra.append({"model": m,
                      "f1_macro": round(score(y, yh), 4),
                      "accuracy": round(accuracy_score(y, yh), 4),
                      "balanced_accuracy": round(balanced_accuracy_score(y, yh), 4),
                      "precision_yes": round(precision_score(y, yh, zero_division=0), 4),
                      "recall_yes": round(recall_score(y, yh, zero_division=0), 4),
                      "f1_yes": round(f1_score(y, yh, zero_division=0), 4),
                      "f1_no": round(f1_score(y, yh, pos_label=0, zero_division=0), 4),
                      "roc_auc": round(roc_auc_score(y, prob), 4) if prob is not None else "",
                      "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    extra = pd.DataFrame(extra)
    extra.to_csv(os.path.join(RESULTS, "extra_metrics.csv"), index=False)
    print("\nextra_metrics.csv\n" + extra.to_string(index=False))

    # ---------------------------------------------------------------- paired comparisons
    names = list(info["model"])
    comp = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = boot[a] - boot[b]
            lo, hi = interval(d)
            comp.append({"model_a": a, "model_b": b,
                         "difference_a_minus_b": round(score(y, preds[a]) - score(y, preds[b]), 4),
                         "diff_ci_low": round(lo, 4), "diff_ci_high": round(hi, 4),
                         "share_of_resamples_a_better": round(float((d > 0).mean()), 3),
                         "clear_difference": "yes" if lo > 0 or hi < 0 else "no"})
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(RESULTS, "model_comparison.csv"), index=False)

    # ---------------------------------------------------------------- the comparison in words (T6)
    ranked = met[met["family"] != "baseline"].sort_values("value", ascending=False)
    base = met[met["family"] == "baseline"].iloc[0]
    best, second = ranked.iloc[0], ranked.iloc[1]
    overlap = best["ci_low"] <= second["ci_high"] and second["ci_low"] <= best["ci_high"]
    d = boot[best["model"]] - boot[second["model"]]
    dlo, dhi = interval(d)
    db = boot[best["model"]] - boot[base["model"]]
    blo, bhi = interval(db)

    lines = [
        f"Primary metric: macro F1 on the {len(y)} test rows, 95% bootstrap intervals from {BOOTSTRAP} resamples.",
        "",
        "Models, best first:",
    ]
    for _, r in met.sort_values("value", ascending=False).iterrows():
        lines.append(f"  {r['model']:<28} {r['value']:.4f}  ({r['ci_low']:.4f} to {r['ci_high']:.4f})  "
                     f"{r['family']}, {r['engine']}")
    lines += [
        "",
        f"Best model against the baseline: {best['model']} {best['value']:.4f} against "
        f"{base['model']} {base['value']:.4f}. Difference {best['value'] - base['value']:+.4f}, "
        f"95% interval {blo:+.4f} to {bhi:+.4f}. "
        + ("The interval is far from 0, so the best model clearly beats the baseline (T1)."
           if blo > 0 else "The interval contains 0: the best model does NOT clearly beat the baseline."),
        "",
        f"The two best models: {best['model']} ({best['ci_low']:.4f} to {best['ci_high']:.4f}) and "
        f"{second['model']} ({second['ci_low']:.4f} to {second['ci_high']:.4f}).",
        f"Do their intervals overlap? {'Yes' if overlap else 'No'}.",
        f"Paired difference (same resamples): {best['value'] - second['value']:+.4f}, "
        f"95% interval {dlo:+.4f} to {dhi:+.4f}; the best model is ahead in "
        f"{(d > 0).mean():.0%} of the resamples.",
    ]
    if dlo > 0:
        lines.append("Meaning: the paired interval excludes 0, so the best model is better by more than the "
                     "uncertainty, even though " + ("the separate intervals overlap. Overlapping separate "
                     "intervals do not prove 'no difference': both models are scored on the same test rows, "
                     "so their errors move together, and the paired interval is the sharper test."
                     if overlap else "and the separate intervals do not overlap either."))
    else:
        lines.append("Meaning: the paired interval contains 0, so on this test set we cannot say the best "
                     "model is better than the second; the gap is within the uncertainty of the estimates. "
                     "We would prefer the simpler or faster model unless more data shows a real gap.")
    # The two families (linear against tree ensemble): their best models, the same way.
    fam_best = ranked.groupby("family", sort=False).head(1)
    if len(fam_best) >= 2:
        a, b = fam_best.iloc[0], fam_best.iloc[1]
        dd = boot[a["model"]] - boot[b["model"]]
        flo, fhi = interval(dd)
        f_overlap = a["ci_low"] <= b["ci_high"] and b["ci_low"] <= a["ci_high"]
        lines += [
            "",
            f"Between the two families: best {a['family']} model {a['model']} ({a['ci_low']:.4f} to "
            f"{a['ci_high']:.4f}) against best {b['family']} model {b['model']} ({b['ci_low']:.4f} to "
            f"{b['ci_high']:.4f}). Intervals overlap? {'Yes' if f_overlap else 'No'}.",
            f"Paired difference {a['value'] - b['value']:+.4f}, 95% interval {flo:+.4f} to {fhi:+.4f}; "
            f"ahead in {(dd > 0).mean():.0%} of the resamples. "
            + (f"The paired interval excludes 0, so the {a['family']} family is better by more than the "
               "uncertainty." if flo > 0 else
               "The paired interval contains 0, so the two families cannot be told apart on this test set."),
        ]
    text = "\n".join(lines)
    open(os.path.join(RESULTS, "comparison.txt"), "w", encoding="utf-8").write(text + "\n")
    print("\n" + text)

    # ---------------------------------------------------------------- figure 6
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = met.sort_values("value")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = ["#b8b8b8" if f == "baseline" else "#2c6fbb" if e == "spark" else "#e08a1e"
              for f, e in zip(m["family"], m["engine"])]
    ypos = np.arange(len(m))
    ax.errorbar(m["value"], ypos, xerr=[m["value"] - m["ci_low"], m["ci_high"] - m["value"]],
                fmt="none", ecolor="#444444", capsize=4, lw=1.2)
    ax.scatter(m["value"], ypos, color=colors, s=60, zorder=3)
    for yy, v in zip(ypos, m["value"]):
        ax.text(v, yy + 0.22, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_yticks(ypos, m["model"])
    ax.set_ylim(-0.6, len(m) - 0.3)
    ax.set_xlabel("Macro F1 on the test rows (dot) with 95% bootstrap interval (bar)")
    ax.set_title("Fig 6. Macro F1 of every model on the test rows, with its 95% bootstrap interval",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_model_intervals.png"), dpi=150)
    plt.close()
    print("\nsaved results/metrics.csv, extra_metrics.csv, model_comparison.csv, comparison.txt, "
          "figures/fig6_model_intervals.png")


if __name__ == "__main__":
    main()
