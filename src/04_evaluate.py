"""Step 6: final evaluation on the held-out test set.

Every model from Step 5 is scored once on the test set. Nothing on the test set is used to choose
anything: the highlighted model is the best by cross-validated ROC-AUC (Step 5), and each model's
decision threshold is picked on out-of-fold predictions for the training set, then applied to the
test set unchanged.

Threshold rules (each chosen per model, on training out-of-fold predictions):
  default       0.5
  recall_target the highest threshold that still catches --target-recall of diabetes cases (screening)
  max_f1        the threshold with the best F1 score

Input : data/processed/brfss2023_clean.parquet, data/processed/split.parquet, results/models/*.joblib,
        results/cv_results.csv
Output: results/test_metrics.csv           every model x threshold rule, with CV ROC-AUC alongside
        results/test_auc_bootstrap.csv     test ROC-AUC 95% CI, and paired difference vs logistic regression
        results/thresholds.csv             the thresholds chosen on the training set
        results/test_predictions.parquet   test-set probabilities per model (used in Step 7)
        results/oof_train_predictions.parquet  out-of-fold training probabilities (cached)
        figures/fig6_test_vs_cv.png        test vs cross-validated ROC-AUC
        figures/fig7_roc_pr.png            ROC and precision-recall curves, with the operating points
        figures/fig8_confusion.png         confusion matrices at the screening threshold
        figures/fig9_calibration.png       predicted vs observed diabetes rate
        figures/captions_evaluation.md     draft APA captions

Run:    .venv/bin/python src/04_evaluate.py [--target-recall 0.85] [--refresh-oof]
"""

import argparse
import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils.class_weight import compute_sample_weight

from plot_style import (BLUE, BLUE_250, BLUE_600, DEEMPH, GAP_IN, HAIR, INK, INK2, LINE, ORANGE, PCT1, ROUND,
                        SEQ_BLUE, SURFACE, dot, ink_on, rounded_bar, style_value_axis, units_per_inch)

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
_spec = importlib.util.spec_from_file_location("train", ROOT / "src" / "03_train.py")
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)          # shares load(), MODELS, SEED, folds with Step 5

REFERENCE = "logreg"                     # interpretable reference model, highlighted alongside the best
N_BOOT = 1000


# --- Predictions ---------------------------------------------------------------------------------
def oof_predictions(names, X, y, refresh):
    """Out-of-fold probabilities on the training set, same folds as Step 5. Cached: about 3 minutes."""
    path = RES / "oof_train_predictions.parquet"
    if path.exists() and not refresh:
        cached = pd.read_parquet(path)
        newer_model = any((RES / "models" / f"{n}.joblib").stat().st_mtime > path.stat().st_mtime for n in names)
        if len(cached) == len(y) and all(f"p_{n}" in cached for n in names) and not newer_model:
            return cached
    cv = StratifiedKFold(n_splits=train.N_FOLDS, shuffle=True, random_state=train.SEED)
    out = pd.DataFrame({"row": X.index.to_numpy(), "diabetes": y.to_numpy()})
    for n in names:
        spec = train.MODELS[n]
        pipe = clone(joblib.load(RES / "models" / f"{n}.joblib"))   # best setting, unfitted
        params = {"model__sample_weight": compute_sample_weight("balanced", y)} if spec.get("sample_weight") else None
        out[f"p_{n}"] = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", params=params,
                                          n_jobs=min(spec["jobs"], train.N_FOLDS))[:, 1]
        print(f"  out-of-fold predictions: {spec['label']}", flush=True)
    out.to_parquet(path, index=False)
    return out


def choose_thresholds(y, p, target_recall):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]                   # align with thr: predict 1 when p >= thr[i]
    i_rec = np.flatnonzero(rec >= target_recall).max()  # recall falls as the threshold rises
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return {"default": 0.5, "recall_target": float(thr[i_rec]), "max_f1": float(thr[f1.argmax()])}


def at_threshold(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    rec, spec = tp / (tp + fn), tn / (tn + fp)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return {"threshold": t, "recall": rec, "specificity": spec, "precision": prec,
            "npv": tn / (tn + fn) if tn + fn else 0.0,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "balanced_accuracy": (rec + spec) / 2, "flagged_pct": 100 * (tp + fp) / len(y),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def bootstrap_auc(y, probs, seed):
    """Percentile 95% CIs for test ROC-AUC, and for each model's paired difference vs the reference."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    names = list(probs)
    draws = np.empty((N_BOOT, len(names)))
    for b in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        draws[b] = [roc_auc_score(y[idx], probs[n][idx]) for n in names]
    ref = draws[:, names.index(REFERENCE)]
    rows = []
    for j, n in enumerate(names):
        d = draws[:, j] - ref
        rows.append({"model": n, "roc_auc": roc_auc_score(y, probs[n]),
                     "roc_auc_lo": np.percentile(draws[:, j], 2.5), "roc_auc_hi": np.percentile(draws[:, j], 97.5),
                     "diff_vs_logreg": roc_auc_score(y, probs[n]) - roc_auc_score(y, probs[REFERENCE]),
                     "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


# --- Figures --------------------------------------------------------------------------------------
def emphasis(names, best):
    """Draw order (context first) and colour per model: best in slot 1, reference in slot 2, rest grey."""
    order = [n for n in names if n not in (best, REFERENCE)] + [REFERENCE, best]
    return order, {n: BLUE if n == best else ORANGE if n == REFERENCE else DEEMPH for n in names}


def emphasis_legend(fig, names, best, labels, anchor, extra=()):
    others = ", ".join(labels[n].lower().replace("neural network (mlp)", "MLP") for n in names
                       if n not in (best, REFERENCE))
    handles = [Line2D([], [], color=BLUE, lw=LINE, label=labels[best]),
               Line2D([], [], color=ORANGE, lw=LINE, label=labels[REFERENCE]),
               Line2D([], [], color=DEEMPH, lw=LINE, label=f"Other models ({others})"), *extra]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=anchor, ncol=len(handles),
               handlelength=1.6, handletextpad=0.5, columnspacing=1.4, labelcolor=INK)


def fig_test_vs_cv(boot, cv, labels):
    t = boot.merge(cv, on="model").sort_values("roc_auc", ascending=False).reset_index(drop=True)
    n = len(t)
    h = 0.42 * n + 0.9
    fig = plt.figure(figsize=(6.5, h))
    fig.subplots_adjust(left=0.27, right=0.95, top=1 - 0.5 / h, bottom=0.45 / h)
    ax = fig.add_subplot()
    lo = min(t["roc_auc_lo"].min(), t["roc_auc_mean"].min())
    hi = max(t["roc_auc_hi"].max(), t["roc_auc_mean"].max())
    ax.set_xlim(np.floor((lo - 0.002) * 200) / 200, np.ceil((hi + 0.006) * 200) / 200)
    ax.set_ylim(n - 0.5, -0.5)
    for i, r in t.iterrows():
        ax.plot([r["roc_auc_lo"], r["roc_auc_hi"]], [i, i], color=BLUE_600, lw=LINE, zorder=2, **ROUND)
        dot(ax, r["roc_auc_mean"], i, BLUE_250, zorder=3)
        dot(ax, r["roc_auc"], i, BLUE_600, zorder=4)
        ax.text(max(r["roc_auc_hi"], r["roc_auc_mean"]) + 0.0012, i, f"{r['roc_auc']:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(range(n), [labels[m] for m in t["model"]], color=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax.set_xlabel("ROC-AUC", labelpad=5)
    style_value_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], ls="", marker="o", ms=7.5, mfc=BLUE_250, mec=SURFACE, mew=1.5,
                      label="Cross-validation, training set"),
               Line2D([], [], color=BLUE_600, lw=LINE, marker="o", ms=7.5, mfc=BLUE_600, mec=SURFACE, mew=1.5,
                      label="Test set, with 95% CI")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.27, 1.0), ncol=2, handletextpad=0.5,
               columnspacing=1.6, labelcolor=INK)
    fig.savefig(FIG / "fig6_test_vs_cv.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_roc_pr(y, probs, best, labels, ops, prevalence, target):
    names = list(probs)
    order, color = emphasis(names, best)
    fig = plt.figure(figsize=(6.5, 3.6))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.14, wspace=0.28)
    ax_roc, ax_pr = fig.subplots(1, 2)
    for ax in (ax_roc, ax_pr):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(PCT1)
        ax.yaxis.set_major_formatter(PCT1)
    ax_roc.plot([0, 1], [0, 1], color=INK2, lw=HAIR, zorder=1)
    ax_roc.text(0.62, 0.55, "Chance", color=INK2, fontsize=8, rotation=45, rotation_mode="anchor")
    ax_pr.axhline(prevalence, color=INK2, lw=HAIR, zorder=1)
    ax_pr.text(0.99, prevalence + 0.015, f"No skill ({100 * prevalence:.1f}% prevalence)", color=INK2,
               fontsize=8, ha="right", va="bottom")
    for n in order:
        fpr, tpr, _ = roc_curve(y, probs[n])
        prec, rec, _ = precision_recall_curve(y, probs[n])
        z = 3 if n == best else 2.5 if n == REFERENCE else 2
        lw = LINE if n in (best, REFERENCE) else LINE * 0.75
        ax_roc.plot(fpr, tpr, color=color[n], lw=lw, zorder=z, **ROUND)
        ax_pr.plot(rec, prec, color=color[n], lw=lw, zorder=z, **ROUND)
    for n in (REFERENCE, best):
        o = ops[n]
        dot(ax_roc, 1 - o["specificity"], o["recall"], color[n], zorder=5)
        dot(ax_pr, o["recall"], o["precision"], color[n], zorder=5)
    ax_roc.set_title("ROC curve", loc="left", color=INK, pad=6)
    ax_pr.set_title("Precision-recall curve", loc="left", color=INK, pad=6)
    ax_roc.set_xlabel("False-positive rate (1 − specificity)", labelpad=5)
    ax_roc.set_ylabel("True-positive rate (recall)")
    ax_pr.set_xlabel("Recall (share of diabetes cases caught)", labelpad=5)
    ax_pr.set_ylabel("Precision (share of flags that are cases)")
    op = Line2D([], [], ls="", marker="o", ms=7.5, mfc=INK2, mec=SURFACE, mew=1.5,
                label=f"Screening threshold ({100 * target:.0f}% recall)")
    emphasis_legend(fig, names, best, labels, (0.07, 1.0), extra=(op,))
    fig.savefig(FIG / "fig7_roc_pr.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_confusion(y, probs, thresholds, show, labels):
    fig = plt.figure(figsize=(6.5, 2.7))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.70, bottom=0.04, wspace=0.12)
    axes = fig.subplots(1, len(show))
    rows = [("Has diabetes", 1, "of those with diabetes"), ("No diabetes", 0, "of those without")]
    cols = [("Flagged", True), ("Not flagged", False)]
    for k, (ax, n) in enumerate(zip(axes, show)):
        t = thresholds[n]["recall_target"]
        pred = probs[n] >= t
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.axis("off")
        ux, uy = units_per_inch(ax)
        gx, gy = GAP_IN * ux, GAP_IN * uy
        for i, (_, actual, of_row) in enumerate(rows):
            in_row = y == actual
            for j, (_, flagged) in enumerate(cols):
                count = int((in_row & (pred == flagged)).sum())
                share = count / in_row.sum()
                fill = SEQ_BLUE(share)
                rounded_bar(ax, i + 0.5, 1 - gx, 1 - gy, fill, horizontal=True, base=j + gx / 2, round_base=True)
                ink = ink_on(fill)
                ax.text(j + 0.5, i + 0.43, f"{count:,}", ha="center", va="center", fontsize=10.5,
                        fontweight="bold", color=ink)
                ax.text(j + 0.5, i + 0.68, f"{100 * share:.0f}% {of_row}", ha="center", va="center",
                        fontsize=7.5, color=ink)
        for j, (cname, _) in enumerate(cols):
            ax.text(j + 0.5, -0.08, cname, ha="center", va="bottom", fontsize=8.5, color=INK)
        if k == 0:
            for i, (rname, _, _) in enumerate(rows):
                ax.text(-0.06, i + 0.5, rname, ha="right", va="center", fontsize=8.5, color=INK)
        ax.text(0, -0.42, f"{labels[n]}", ha="left", va="bottom", fontsize=10, color=INK)
        ax.text(2, -0.42, f"threshold {t:.2f}", ha="right", va="bottom", fontsize=8, color=INK2)
    fig.savefig(FIG / "fig8_confusion.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_calibration(y, probs, best, labels):
    names = list(probs)
    order, color = emphasis(names, best)
    fig = plt.figure(figsize=(6.5, 4.0))
    fig.subplots_adjust(left=0.30, right=0.80, top=0.86, bottom=0.12)
    ax = fig.add_subplot()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.plot([0, 1], [0, 1], color=INK2, lw=HAIR, zorder=1)
    ax.text(0.5, 0.53, "Perfect calibration", color=INK2, fontsize=8, rotation=45, rotation_mode="anchor",
            ha="center")
    curves = []
    for n in order:
        obs, pred = calibration_curve(y, probs[n], n_bins=10, strategy="quantile")
        curves.append(pd.DataFrame({"model": n, "bin": range(1, len(obs) + 1), "mean_predicted": pred,
                                    "observed_rate": obs}))
        z = 3 if n == best else 2.5 if n == REFERENCE else 2
        ax.plot(pred, obs, color=color[n], lw=LINE if n in (best, REFERENCE) else LINE * 0.75, zorder=z, **ROUND)
        if n in (best, REFERENCE):
            dot(ax, pred, obs, color[n], zorder=z + 0.1)
    ax.xaxis.set_major_formatter(PCT1)
    ax.yaxis.set_major_formatter(PCT1)
    ax.set_xlabel("Predicted probability (mean per tenth of respondents)", labelpad=5)
    ax.set_ylabel("Observed diabetes rate")
    emphasis_legend(fig, names, best, labels, (0.02, 1.0))
    fig.savefig(FIG / "fig9_calibration.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pd.concat(curves, ignore_index=True)


# --- Main -----------------------------------------------------------------------------------------
def main(target_recall, refresh_oof):
    df, numeric, categorical = train.load()
    split = pd.read_parquet(train.SPLIT)
    assert len(split) == len(df), "split.parquet does not match the cleaned data: rerun src/03_train.py"
    features = numeric + categorical
    tr, te = df.loc[split["split"] == "train"], df.loc[split["split"] == "test"]
    X_tr, y_tr, X_te, y_te = tr[features], tr[train.TARGET], te[features], te[train.TARGET].to_numpy()
    cv = pd.read_csv(RES / "cv_results.csv")
    names = [m for m in train.MODELS if m != "baseline"]
    labels = {m: train.MODELS[m]["label"] for m in train.MODELS}
    best = cv[cv["model"] != "baseline"].sort_values("roc_auc_mean").iloc[-1]["model"]   # chosen by CV, not test
    print(f"Test set: {len(te):,} rows, {100 * y_te.mean():.2f}% diabetes. Highlighted model (best CV): {labels[best]}")

    oof = oof_predictions(names, X_tr, y_tr, refresh_oof)
    models = {m: joblib.load(RES / "models" / f"{m}.joblib") for m in train.MODELS}
    probs = {m: models[m].predict_proba(X_te)[:, 1] for m in train.MODELS}
    pd.DataFrame({"row": te.index.to_numpy(), "diabetes": y_te, **{f"p_{m}": p for m, p in probs.items()}}) \
        .to_parquet(RES / "test_predictions.parquet", index=False)

    thresholds = {m: choose_thresholds(oof["diabetes"], oof[f"p_{m}"], target_recall) for m in names}
    thresholds["baseline"] = {"default": 0.5}
    pd.DataFrame([{"model": m, "rule": r, "threshold": t} for m, d in thresholds.items() for r, t in d.items()]) \
        .to_csv(RES / "thresholds.csv", index=False)

    print("Bootstrapping test ROC-AUC ...", flush=True)
    boot = bootstrap_auc(y_te, {m: probs[m] for m in names}, train.SEED)
    boot.round(4).to_csv(RES / "test_auc_bootstrap.csv", index=False)
    boot_i = boot.set_index("model")

    rows = []
    for m in train.MODELS:
        base = {"model": m, "label": labels[m], "roc_auc": roc_auc_score(y_te, probs[m]),
                "pr_auc": average_precision_score(y_te, probs[m]), "brier": brier_score_loss(y_te, probs[m])}
        if m in boot_i.index:
            base.update(roc_auc_lo=boot_i.loc[m, "roc_auc_lo"], roc_auc_hi=boot_i.loc[m, "roc_auc_hi"])
        c = cv.set_index("model").loc[m]
        base.update(cv_roc_auc=c["roc_auc_mean"], cv_roc_auc_sd=c["roc_auc_sd"],
                    test_minus_cv=base["roc_auc"] - c["roc_auc_mean"])
        for rule, t in thresholds[m].items():
            rows.append({**base, "rule": rule, **at_threshold(y_te, probs[m], t)})
    metrics = pd.DataFrame(rows)
    metrics.round(4).to_csv(RES / "test_metrics.csv", index=False)

    ops = {m: metrics[(metrics["model"] == m) & (metrics["rule"] == "recall_target")].iloc[0] for m in names}
    fig_test_vs_cv(boot, cv[["model", "roc_auc_mean", "roc_auc_sd"]], labels)
    fig_roc_pr(y_te, {m: probs[m] for m in names}, best, labels, ops, y_te.mean(), target_recall)
    fig_confusion(y_te, probs, thresholds, [best, REFERENCE], labels)
    calib = fig_calibration(y_te, {m: probs[m] for m in names}, best, labels)
    calib.round(4).to_csv(RES / "test_calibration.csv", index=False)

    # --- Report -----------------------------------------------------------------------------------
    pd.set_option("display.width", 200)
    view = metrics[metrics["rule"] == "recall_target"].set_index("label")
    print(f"\nTest set at each model's screening threshold (chosen on training data for {100 * target_recall:.0f}% recall):")
    print(view[["threshold", "roc_auc", "pr_auc", "recall", "precision", "specificity", "f1", "flagged_pct",
                "brier"]].round(3).to_string())
    print("\nTest ROC-AUC with 95% bootstrap CI, and paired difference vs logistic regression:")
    print(boot.assign(label=boot["model"].map(labels)).set_index("label")
          [["roc_auc", "roc_auc_lo", "roc_auc_hi", "diff_vs_logreg", "diff_lo", "diff_hi"]].round(4).to_string())
    gaps = metrics.drop_duplicates("model").set_index("label")[["cv_roc_auc", "roc_auc", "test_minus_cv"]]
    print("\nCV vs test ROC-AUC:")
    print(gaps.round(4).to_string())
    worst = gaps["test_minus_cv"].abs().max()
    print(f"\nStep 6 check - largest |test - CV| ROC-AUC gap {worst:.4f}: "
          + ("OK, test matches cross-validation (no overfitting)" if worst <= 0.01 else "CHECK: gap above 0.01"))

    b, r = ops[best], ops[REFERENCE]
    bb, rb = boot_i.loc[best], boot_i.loc[REFERENCE]
    tb = metrics[(metrics.model == best) & (metrics.rule == "recall_target")].iloc[0]
    captions = f"""# Draft figure captions (APA 7): evaluation

All numbers are for the held-out test set (N = {len(te):,}; {100 * y_te.mean():.1f}% with diabetes), which was
not used for training, tuning or choosing thresholds.

**Figure 6**
*Test-Set and Cross-Validated ROC-AUC for Each Model*
*Note.* Light dots give the mean 5-fold cross-validated ROC-AUC on the training set; dark dots give the
test-set ROC-AUC with a 95% bootstrap confidence interval ({N_BOOT:,} resamples). The majority-class baseline
(ROC-AUC = .500) is not shown. The largest gap between test and cross-validated ROC-AUC is {worst:.3f}.

**Figure 7**
*ROC and Precision-Recall Curves on the Test Set*
*Note.* {labels[best]} (highest cross-validated ROC-AUC) and logistic regression are highlighted; the other
models are grey. Dots mark each highlighted model's screening threshold, set on the training data to catch
{100 * target_recall:.0f}% of diabetes cases. At that threshold {labels[best].lower()} catches {100 * b['recall']:.1f}% of
cases on the test set with precision {100 * b['precision']:.1f}%; logistic regression catches {100 * r['recall']:.1f}%
with precision {100 * r['precision']:.1f}%.

**Figure 8**
*Confusion Matrices at the Screening Threshold*
*Note.* Thresholds were chosen on the training data to catch {100 * target_recall:.0f}% of diabetes cases.
Shading shows each cell's share of its row. {labels[best]} flags {tb['flagged_pct']:.1f}% of respondents.

**Figure 9**
*Calibration of Predicted Probabilities on the Test Set*
*Note.* Respondents are grouped into tenths by predicted probability; each point is a group's mean
predicted probability against its observed diabetes rate. Models were trained with balanced class weights,
which raises predicted probabilities above the true rate; ranking (ROC-AUC) and threshold-based screening
are unaffected, but the probabilities would need recalibration before being read as individual risk.
"""
    (FIG / "captions_evaluation.md").write_text(captions)
    print(f"\nHighlighted: {labels[best]} test ROC-AUC {bb['roc_auc']:.4f} [{bb['roc_auc_lo']:.4f}, {bb['roc_auc_hi']:.4f}]"
          f" vs logistic regression {rb['roc_auc']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-recall", type=float, default=0.85,
                    help="share of diabetes cases the screening threshold must catch on training data")
    ap.add_argument("--refresh-oof", action="store_true", help="recompute cached out-of-fold predictions")
    a = ap.parse_args()
    main(a.target_recall, a.refresh_oof)
