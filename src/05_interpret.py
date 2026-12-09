"""Step 7: interpretation - what drives the predictions, who the model works less well for, who it misses.

All analyses use the held-out test set and the models and screening thresholds fixed in Steps 5-6;
nothing here feeds back into model choice.

  1. Permutation importance: drop in test ROC-AUC when one feature is shuffled (best model and
     logistic regression).
  2. Logistic-regression odds ratios with 95% CIs. The model was fitted with balanced class weights,
     so standard errors use the robust (sandwich) estimator for weighted estimating equations.
     BMI is per 5 kg/m2 and health days per 10 days; categories are against a reference group.
  3. Performance by subgroup (sex, age, income, race/ethnicity) at the screening threshold, with
     bootstrap 95% CIs. Race/ethnicity is not a model input; it is used only for this check.
  4. Error analysis: profile of the diabetes cases the screening threshold catches vs misses.

Input : results/models/*.joblib, results/test_predictions.parquet, results/thresholds.csv,
        results/cv_results.csv, data/processed/*.parquet
Output: results/permutation_importance.csv, results/odds_ratios.csv, results/subgroup_metrics.csv,
        results/error_analysis.csv, results/interpretation_summary.json
        figures/fig10_importance.png, fig11_odds_ratios.png, fig12_subgroups.png, fig13_missed_cases.png
        figures/captions_interpretation.md

Run:    .venv/bin/python src/05_interpret.py
"""

import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from plot_style import (BLUE, BLUE_250, BLUE_600, HAIR, INK, INK2, LINE, ORANGE, PCT1, ROUND, SURFACE, dot,
                        style_value_axis)

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load("train", "03_train.py")     # load(), MODELS, SEED
eda = _load("eda", "02_eda.py")           # feature display names
REFERENCE = "logreg"
N_REPEATS, N_BOOT = 10, 500

AGE = ["18–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54", "55–59", "60–64", "65–69", "70–74",
       "75–79", "80+"]
INCOME = ["<$15k", "$15–25k", "$25–35k", "$35–50k", "$50–100k", "$100–200k", "$200k+"]
EDUC = ["No high-school diploma", "High-school graduate", "Some college", "College graduate"]
HEALTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]
SMOKE = ["Never smoked", "Former smoker", "Current smoker"]


# --- 1. Permutation importance ---------------------------------------------------------------------
def perm_importance(models, names, X, y):
    rows = []
    for m in names:
        r = permutation_importance(models[m], X, y, scoring="roc_auc", n_repeats=N_REPEATS,
                                   random_state=train.SEED, n_jobs=1)
        rows += [{"model": m, "feature": f, "auc_drop": mu, "auc_drop_sd": sd}
                 for f, mu, sd in zip(X.columns, r.importances_mean, r.importances_std)]
        print(f"  permutation importance: {train.MODELS[m]['label']}", flush=True)
    return pd.DataFrame(rows)


# --- 2. Odds ratios ------------------------------------------------------------------------------------
def term_label(term):
    """Readable label and group for one encoded logistic-regression column (None = not plotted)."""
    kind, rest = term.split("__", 1)
    if kind == "num":
        return {"bmi": ("BMI, per 5 kg/m²", "Body and health days"),
                "phys_hlth_days": ("Poor physical-health days, per 10", "Body and health days"),
                "ment_hlth_days": ("Poor mental-health days, per 10", "Body and health days")}[rest]
    if kind == "num_missing":
        return None
    feat, code = rest.rsplit("_", 1)
    code = float(code)
    if code == -1:
        return None                                    # 'no answer' levels: in the CSV, not the figure
    c = int(code)
    if feat == "age_group":
        return f"{AGE[c - 1]}", "Age (vs 18–24)"
    if feat == "gen_health":
        return f"{HEALTH[c - 1]}", "Self-rated health (vs excellent)"
    if feat == "income":
        return f"{INCOME[c - 1]}", "Household income (vs <$15k)"
    if feat == "education":
        return f"{EDUC[c - 1]}", "Education (vs no diploma)"
    if feat == "smoking":
        return SMOKE[c], "Behaviour"
    binary = {
        "high_bp": ("High blood pressure", "Health conditions"), "high_chol": ("High cholesterol", "Health conditions"),
        "heart_disease": ("Coronary heart disease", "Health conditions"), "stroke": ("Stroke", "Health conditions"),
        "diff_walk": ("Difficulty walking", "Health conditions"),
        "phys_active": ("Physically active", "Behaviour"), "heavy_drinker": ("Heavy drinking", "Behaviour"),
        "chol_check_5yr": ("Cholesterol checked in 5 years", "Access and other"),
        "has_insurance": ("Has health insurance", "Access and other"),
        "cost_barrier": ("Couldn't afford a doctor", "Access and other"),
        "female": ("Female (vs male)", "Access and other"),
    }
    return binary[feat]


def odds_ratios(pipe, X, y):
    prep, lr = pipe.named_steps["prep"], pipe.named_steps["model"]
    Z = np.asarray(prep.transform(X), dtype=float)
    Z = np.column_stack([np.ones(len(Z)), Z])
    beta = np.r_[lr.intercept_, lr.coef_.ravel()]
    yv = np.asarray(y, dtype=float)
    w = compute_sample_weight("balanced", yv)
    p = 1 / (1 + np.exp(-Z @ beta))
    H = (Z * (w * p * (1 - p))[:, None]).T @ Z         # weighted information
    B = (Z * ((w * (yv - p)) ** 2)[:, None]).T @ Z      # outer product of weighted scores
    Hinv = np.linalg.inv(H)
    se = np.sqrt(np.diag(Hinv @ B @ Hinv))

    names = prep.get_feature_names_out()
    scale = dict(zip(prep.transformers_[0][2], prep.named_transformers_["num"].named_steps["scale"].scale_))
    per = {"bmi": 5, "phys_hlth_days": 10, "ment_hlth_days": 10}
    rows = []
    for term, b, s in zip(names, beta[1:], se[1:]):
        k = 1.0
        if term.startswith("num__"):
            f = term.split("__")[1]
            k = per[f] / scale[f]                       # standardised coefficient -> per 5 or 10 units
        lab = term_label(term)
        rows.append({"term": term, "label": lab[0] if lab else None, "group": lab[1] if lab else None,
                     "coef": b, "se": s, "odds_ratio": np.exp(k * b),
                     "or_lo": np.exp(k * (b - 1.96 * s)), "or_hi": np.exp(k * (b + 1.96 * s))})
    return pd.DataFrame(rows)


# --- 3. Subgroups -------------------------------------------------------------------------------------
GROUPS = [
    ("Sex", "female", [(0, "Male"), (1, "Female")]),
    ("Age", "age_group", [(lambda s: s.between(1, 5), "18–44"), (lambda s: s.between(6, 9), "45–64"),
                          (lambda s: s >= 10, "65 and older")]),
    ("Household income", "income", [(lambda s: s.between(1, 3), "Under $35k"),
                                     (lambda s: s.between(4, 5), "$35k–100k"),
                                     (lambda s: s >= 6, "$100k or more"), (lambda s: s.isna(), "Not reported")]),
    ("Race and ethnicity", "race_eth", [(1, "White"), (5, "Hispanic"), (2, "Black"), (3, "Other race"),
                                        (4, "Multiracial")]),
]


def screen_stats(y, flag):
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    return {"recall": tp / (tp + fn) if tp + fn else np.nan, "precision": tp / (tp + fp) if tp + fp else np.nan,
            "fpr": fp / (fp + tn) if fp + tn else np.nan, "flagged_pct": 100 * (tp + fp) / len(y)}


def subgroup_metrics(test, p, t):
    rng = np.random.default_rng(train.SEED)
    rows = []
    for gname, col, levels in GROUPS:
        for lev, lab in levels:
            mask = (lev(test[col]) if callable(lev) else test[col] == lev).to_numpy()
            y, pg = test["diabetes"].to_numpy()[mask], p[mask]
            flag = pg >= t
            aucs, recs = np.empty(N_BOOT), np.empty(N_BOOT)
            for b in range(N_BOOT):
                i = rng.integers(0, len(y), len(y))
                aucs[b] = roc_auc_score(y[i], pg[i])
                pos = y[i] == 1
                recs[b] = flag[i][pos].mean()
            rows.append({"group": gname, "level": lab, "n": int(mask.sum()), "n_diabetes": int(y.sum()),
                         "prevalence_pct": 100 * y.mean(), "roc_auc": roc_auc_score(y, pg),
                         "roc_auc_lo": np.percentile(aucs, 2.5), "roc_auc_hi": np.percentile(aucs, 97.5),
                         **screen_stats(y, flag),
                         "recall_lo": np.percentile(recs, 2.5), "recall_hi": np.percentile(recs, 97.5)})
    return pd.DataFrame(rows)


# --- 4. Missed cases -----------------------------------------------------------------------------------
TRAITS = [
    ("Aged 65 or older", "age_group", lambda s: s >= 10), ("Aged under 45", "age_group", lambda s: s <= 5),
    ("Obese (BMI 30 or more)", "bmi", lambda s: s >= 30), ("High blood pressure", "high_bp", lambda s: s == 1),
    ("High cholesterol", "high_chol", lambda s: s == 1),
    ("Fair or poor self-rated health", "gen_health", lambda s: s >= 4),
    ("Difficulty walking", "diff_walk", lambda s: s == 1), ("Coronary heart disease", "heart_disease", lambda s: s == 1),
    ("Physically active", "phys_active", lambda s: s == 1), ("Female", "female", lambda s: s == 1),
    ("Household income $100k or more", "income", lambda s: s >= 6),
    ("College graduate", "education", lambda s: s == 4),
]


def error_analysis(test, p, t):
    cases = test[test["diabetes"] == 1]
    caught = p[test["diabetes"].to_numpy() == 1] >= t
    rows = []
    for lab, col, fn in TRAITS:
        s = cases[col]
        known = s.notna().to_numpy()
        has = fn(s).to_numpy() & known
        rows.append({"trait": lab, "caught_pct": 100 * has[caught & known].sum() / (caught & known).sum(),
                     "missed_pct": 100 * has[~caught & known].sum() / (~caught & known).sum()})
    out = pd.DataFrame(rows)
    out["gap_pts"] = out["caught_pct"] - out["missed_pct"]
    return out, int(caught.sum()), int((~caught).sum())


# --- Figures ----------------------------------------------------------------------------------------------
def fig_importance(imp, best, labels):
    piv = imp.pivot(index="feature", columns="model", values="auc_drop").sort_values(best, ascending=False)
    sd = imp.pivot(index="feature", columns="model", values="auc_drop_sd")
    n = len(piv)
    h = 0.24 * n + 0.8
    fig = plt.figure(figsize=(6.5, h))
    fig.subplots_adjust(left=0.36, right=0.96, top=1 - 0.45 / h, bottom=0.45 / h)
    ax = fig.add_subplot()
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(min(0, piv.to_numpy().min()) - 0.001, piv.to_numpy().max() * 1.12)
    for m, color, off in ((REFERENCE, ORANGE, 0.14), (best, BLUE, -0.14)):
        for i, f in enumerate(piv.index):
            v, s = piv.loc[f, m], sd.loc[f, m]
            ax.plot([v - s, v + s], [i + off] * 2, color=color, lw=LINE, zorder=2, **ROUND)
            dot(ax, v, i + off, color, zorder=3)
    # No value labels: two dots per row make a label's owner ambiguous; values are in the CSV.
    ax.axvline(0, color=INK2, lw=HAIR, zorder=1)
    ax.set_yticks(range(n), [eda.NAMES[f] for f in piv.index], color=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}" if v else "0"))
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled", labelpad=5)
    style_value_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], color=c, lw=LINE, marker="o", ms=7.5, mfc=c, mec=SURFACE, mew=1.5, label=labels[m])
               for m, c in ((best, BLUE), (REFERENCE, ORANGE))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.36, 1.0), ncol=2, handletextpad=0.5,
               columnspacing=1.6, labelcolor=INK)
    fig.savefig(FIG / "fig10_importance.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _forest_rows(ors, groups):
    rows = []
    for g in groups:
        sub = ors[ors["group"] == g]
        rows.append(("header", g, None))
        rows += [("term", r["label"], r) for _, r in sub.iterrows()]
    return rows


def fig_odds_ratios(ors):
    left = ["Health conditions", "Behaviour", "Body and health days", "Access and other"]
    right = ["Self-rated health (vs excellent)", "Age (vs 18–24)", "Household income (vs <$15k)",
             "Education (vs no diploma)"]
    panels = [_forest_rows(ors, left), _forest_rows(ors, right)]
    n = max(len(r) for r in panels)
    shown = ors[ors["group"].notna()]
    lo, hi = shown["or_lo"].min(), shown["or_hi"].max()
    ticks = [t for t in (0.25, 0.5, 1, 2, 4, 8, 16, 32) if lo / 1.3 <= t <= hi * 1.3]
    h = 0.19 * n + 0.6
    fig = plt.figure(figsize=(6.5, h))
    bottom, height = 0.42 / h, 1 - 0.55 / h
    for k, rows in enumerate(panels):
        ax = fig.add_axes([(1.55 if k == 0 else 4.55) / 6.5, bottom, 1.45 / 6.5, height])
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.25, hi * 1.25)
        ax.set_ylim(n - 0.5, -0.5)
        ax.axvline(1, color=INK2, lw=HAIR, zorder=1)
        for i, (kind, lab, r) in enumerate(rows):
            if kind == "term":
                ax.plot([r["or_lo"], r["or_hi"]], [i, i], color=BLUE, lw=LINE, zorder=2, **ROUND)
                dot(ax, r["odds_ratio"], i, BLUE, zorder=3)
        ax.set_yticks(range(len(rows)), [lab for _, lab, _ in rows])
        for tick, (kind, _, _) in zip(ax.get_yticklabels(), rows):
            tick.set_color(INK)
            if kind == "header":
                tick.set_fontweight("bold")
                tick.set_fontsize(8.5)
            else:
                tick.set_fontsize(8)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Odds ratio (log scale)", labelpad=4)
        style_value_axis(ax, "x")
        ax.spines["left"].set_visible(False)
    fig.savefig(FIG / "fig11_odds_ratios.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_subgroups(sg, overall):
    rows = []
    for g, sub in sg.groupby("group", sort=False):
        rows.append(("header", g, None))
        rows += [("level", f"{r['level']} (n = {r['n']:,})", r) for _, r in sub.iterrows()]
    n = len(rows)
    h = 0.22 * n + 0.75
    fig = plt.figure(figsize=(6.5, h))
    bottom, height = 0.45 / h, 1 - 0.75 / h
    panels = [("roc_auc", "ROC-AUC", True), ("recall", "Recall (cases caught)", True),
              ("precision", "Precision (flags that are cases)", False)]
    for k, (key, title, ci) in enumerate(panels):
        ax = fig.add_axes([(1.85 + k * 1.55) / 6.5, bottom, 1.3 / 6.5, height])
        vals = sg[key]
        lo = min(vals.min(), sg[f"{key}_lo"].min() if ci else vals.min())
        hi = max(vals.max(), sg[f"{key}_hi"].max() if ci else vals.max())
        pad = (hi - lo) * 0.12
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(n - 0.5, -0.5)
        ax.axvline(overall[key], color=INK2, lw=HAIR, zorder=1)
        for i, (kind, _, r) in enumerate(rows):
            if kind == "level":
                if ci:
                    ax.plot([r[f"{key}_lo"], r[f"{key}_hi"]], [i, i], color=BLUE, lw=LINE, zorder=2, **ROUND)
                dot(ax, r[key], i, BLUE, zorder=3)
        ax.set_yticks(range(n), [lab for _, lab, _ in rows] if k == 0 else [""] * n)
        if k == 0:
            for tick, (kind, _, _) in zip(ax.get_yticklabels(), rows):
                tick.set_color(INK)
                tick.set_fontsize(8.5 if kind == "header" else 8)
                tick.set_fontweight("bold" if kind == "header" else "normal")
        ax.set_title(title, loc="left", color=INK, fontsize=9, pad=6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}") if key == "roc_auc" else PCT1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        style_value_axis(ax, "x")
        ax.spines["left"].set_visible(False)
    fig.text(1.85 / 6.5, 0.02 / h, "Vertical line: all test respondents", fontsize=8, color=INK2)
    fig.savefig(FIG / "fig12_subgroups.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_missed(err, n_caught, n_missed):
    t = err.sort_values("gap_pts", ascending=False).reset_index(drop=True)
    n = len(t)
    h = 0.32 * n + 0.9
    fig = plt.figure(figsize=(6.5, h))
    fig.subplots_adjust(left=0.36, right=0.96, top=1 - 0.55 / h, bottom=0.45 / h)
    ax = fig.add_subplot()
    ax.set_xlim(0, 100)
    ax.set_ylim(n - 0.5, -0.5)
    for i, r in t.iterrows():
        ax.plot([r["missed_pct"], r["caught_pct"]], [i, i], color="#c2c2c2", lw=1.5, zorder=2, **ROUND)
        dot(ax, r["caught_pct"], i, BLUE_250, zorder=3)
        dot(ax, r["missed_pct"], i, BLUE_600, zorder=4)
        left = r["missed_pct"] <= r["caught_pct"]
        if left and r["missed_pct"] < 8:      # no room before the axis: the value stays in the CSV
            continue
        ax.text(r["missed_pct"] + (-1.6 if left else 1.6), i, f"{r['missed_pct']:.0f}%",
                ha="right" if left else "left", va="center", fontsize=8.5)
    ax.set_yticks(range(n), t["trait"], color=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Share of diabetes cases with the trait", labelpad=5)
    style_value_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], ls="", marker="o", ms=7.5, mfc=c, mec=SURFACE, mew=1.5, label=l)
               for c, l in ((BLUE_600, f"Missed cases (n = {n_missed:,})"), (BLUE_250, f"Caught cases (n = {n_caught:,})"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.36, 1.0), ncol=2, handletextpad=0.3,
               columnspacing=1.6, labelcolor=INK)
    fig.savefig(FIG / "fig13_missed_cases.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# --- Main -------------------------------------------------------------------------------------------------
def main():
    df, numeric, categorical = train.load()
    features = numeric + categorical
    split = pd.read_parquet(train.SPLIT)
    tr, te = df.loc[split["split"] == "train"], df.loc[split["split"] == "test"]
    preds = pd.read_parquet(RES / "test_predictions.parquet")
    assert (preds["row"].to_numpy() == te.index.to_numpy()).all(), "test_predictions.parquet is stale: rerun 04"
    cv = pd.read_csv(RES / "cv_results.csv")
    best = cv[cv["model"] != "baseline"].sort_values("roc_auc_mean").iloc[-1]["model"]
    thr = pd.read_csv(RES / "thresholds.csv").query("rule == 'recall_target'").set_index("model")["threshold"]
    labels = {m: s["label"] for m, s in train.MODELS.items()}
    models = {m: joblib.load(RES / "models" / f"{m}.joblib") for m in (best, REFERENCE)}
    p_best, t_best = preds[f"p_{best}"].to_numpy(), float(thr[best])
    print(f"Interpreting {labels[best]} (screening threshold {t_best:.3f}) and logistic regression on "
          f"{len(te):,} test rows", flush=True)

    imp = perm_importance(models, [best, REFERENCE], te[features], te[train.TARGET])
    imp.round(5).to_csv(RES / "permutation_importance.csv", index=False)

    ors = odds_ratios(models[REFERENCE], tr[features], tr[train.TARGET])
    ors.round(4).to_csv(RES / "odds_ratios.csv", index=False)

    print("  subgroup metrics (bootstrap) ...", flush=True)
    sg = subgroup_metrics(te, p_best, t_best)
    sg.round(4).to_csv(RES / "subgroup_metrics.csv", index=False)
    overall = {"roc_auc": roc_auc_score(te[train.TARGET], p_best),
               **screen_stats(te[train.TARGET].to_numpy(), p_best >= t_best)}

    err, n_caught, n_missed = error_analysis(te, p_best, t_best)
    err.round(2).to_csv(RES / "error_analysis.csv", index=False)

    fig_importance(imp, best, labels)
    fig_odds_ratios(ors)
    fig_subgroups(sg, overall)
    fig_missed(err, n_caught, n_missed)

    # --- Findings ------------------------------------------------------------------------------------
    ib = imp[imp["model"] == best].sort_values("auc_drop", ascending=False)
    il = imp[imp["model"] == REFERENCE].sort_values("auc_drop", ascending=False)
    o = ors.set_index("term")
    sgi = sg.set_index(["group", "level"])
    e = err.set_index("trait")
    s = {
        "top_features_best": [[eda.NAMES[f], round(v, 4)] for f, v in zip(ib["feature"][:5], ib["auc_drop"][:5])],
        "top_features_logreg": [[eda.NAMES[f], round(v, 4)] for f, v in zip(il["feature"][:5], il["auc_drop"][:5])],
        "same_top3": set(ib["feature"][:3]) == set(il["feature"][:3]),
        "or_high_bp": o.loc["cat__high_bp_1.0", ["odds_ratio", "or_lo", "or_hi"]].round(2).tolist(),
        "or_bmi_per5": o.loc["num__bmi", ["odds_ratio", "or_lo", "or_hi"]].round(2).tolist(),
        "or_poor_health": o.loc["cat__gen_health_5.0", ["odds_ratio", "or_lo", "or_hi"]].round(2).tolist(),
        "or_age_70_74": o.loc["cat__age_group_11.0", ["odds_ratio", "or_lo", "or_hi"]].round(2).tolist(),
        "or_income_200k": o.loc["cat__income_7.0", ["odds_ratio", "or_lo", "or_hi"]].round(2).tolist(),
        "or_heavy_drinking": o.loc["cat__heavy_drinker_1.0", ["odds_ratio", "or_lo", "or_hi"]].round(2).tolist(),
        "or_high_chol": o.loc["cat__high_chol_1.0", ["odds_ratio", "or_lo", "or_hi"]].round(2).tolist(),
        "recall_overall": round(overall["recall"], 3),
        "recall_by_age": {k: round(sgi.loc[("Age", k), "recall"], 3) for k in ("18–44", "45–64", "65 and older")},
        "auc_by_age": {k: round(sgi.loc[("Age", k), "roc_auc"], 3) for k in ("18–44", "45–64", "65 and older")},
        "recall_by_sex": {k: round(sgi.loc[("Sex", k), "recall"], 3) for k in ("Male", "Female")},
        "recall_by_race": {k: round(sgi.loc[("Race and ethnicity", k), "recall"], 3)
                           for k in ("White", "Hispanic", "Black", "Other race", "Multiracial")},
        "auc_range_race": [round(sg[sg.group == "Race and ethnicity"]["roc_auc"].min(), 3),
                           round(sg[sg.group == "Race and ethnicity"]["roc_auc"].max(), 3)],
        "n_caught": n_caught, "n_missed": n_missed,
        "missed_vs_caught_pct": {t: [round(e.loc[t, "missed_pct"], 1), round(e.loc[t, "caught_pct"], 1)]
                                 for t in ("Aged under 45", "High blood pressure", "Obese (BMI 30 or more)",
                                           "Fair or poor self-rated health")},
    }
    (RES / "interpretation_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))

    fmt = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    captions = f"""# Draft figure captions (APA 7): interpretation

All results use the held-out test set (N = {len(te):,}) and the screening threshold fixed in Step 6
({labels[best].lower()}: {t_best:.3f}), except the odds ratios, which come from the logistic regression fitted
on the training set.

**Figure 10**
*Permutation Feature Importance on the Test Set*
*Note.* Each feature was shuffled {N_REPEATS} times; dots give the mean drop in test ROC-AUC and lines one standard
deviation. Shuffling one of two related features (for example, self-rated health and poor physical-health days)
understates both, because the model can partly fall back on the other.

**Figure 11**
*Adjusted Odds Ratios for Diabetes From the Logistic Regression*
*Note.* Odds ratios are adjusted for every other feature and shown with 95% confidence intervals (robust
standard errors for the class-weighted fit). BMI is per 5 kg/m² and health days per 10 days; categories are
compared with the group named in each heading. "No answer" categories are in `results/odds_ratios.csv`.
Associations are cross-sectional and not causal.

**Figure 12**
*Model Performance by Subgroup*
*Note.* {labels[best]} at the screening threshold. Lines are 95% bootstrap confidence intervals ({N_BOOT}
resamples); vertical lines mark the value for all test respondents. ROC-AUC within an age band is lower than
overall because the band removes most of the age differences the model relies on. Race and ethnicity were not
model inputs.

**Figure 13**
*Traits of Diabetes Cases the Screening Threshold Catches and Misses*
*Note.* Test-set respondents with diabetes, split by whether {labels[best].lower()} flagged them at the screening
threshold. Shares are among respondents who answered the question.
"""
    (FIG / "captions_interpretation.md").write_text(captions)

    print(f"\nTop features ({labels[best]}): " + ", ".join(f"{a} {b:.3f}" for a, b in s["top_features_best"]))
    print("Top features (logistic regression): " + ", ".join(f"{a} {b:.3f}" for a, b in s["top_features_logreg"]))
    print(f"Odds ratios: high BP {fmt(s['or_high_bp'])}; BMI per 5 {fmt(s['or_bmi_per5'])}; poor vs excellent "
          f"health {fmt(s['or_poor_health'])}; age 70-74 vs 18-24 {fmt(s['or_age_70_74'])}; income $200k+ vs <$15k "
          f"{fmt(s['or_income_200k'])}; heavy drinking {fmt(s['or_heavy_drinking'])}")
    print("\nSubgroups at the screening threshold:")
    print(sg[["group", "level", "n", "prevalence_pct", "roc_auc", "recall", "precision", "fpr"]].round(3)
          .to_string(index=False))
    print(f"\nMissed {n_missed:,} of {n_caught + n_missed:,} test cases. Missed vs caught (% with trait):")
    print(err.sort_values("gap_pts", ascending=False).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
