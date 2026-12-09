"""Step 3: exploratory analysis of the cleaned BRFSS 2023 data.

Input : data/processed/brfss2023_clean.parquet  (from src/01_load_clean.py)
Output: figures/fig1_outcome.png              outcome split (no diabetes / prediabetes / diabetes)
        figures/fig2_rate_by_group.png        diabetes rate by age, BMI, income, general health
        figures/fig3_risk_factors.png         diabetes rate with vs without each yes/no risk factor
        figures/fig4_correlation.png          each feature's rank correlation with diabetes
        figures/fig5_missing.png              share of missing answers per feature
        figures/captions.md                   draft APA captions, numbers filled in from the data
        results/eda_rates.csv                 every rate plotted, with n and the survey-weighted rate
        results/eda_correlations.csv          full Spearman matrix (features + target)
        results/eda_missing.csv               missing share per feature

Rates in the figures are unweighted shares of respondents, i.e. the data the models are trained on.
Survey-weighted rates (population estimates) are in results/eda_rates.csv for the report text.

Run:    .venv/bin/python src/02_eda.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_style import (AXIS, BLUE, BLUE_250, BLUE_500, BLUE_600, BLUE_700, GAP_IN, HAIR, INK, INK2,
                        NEAR_BLACK, PCT, PX, RED, SURFACE, bar_thickness, rounded_bar, style_value_axis,
                        text_width_in, units_per_inch)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "brfss2023_clean.parquet"
FIG = ROOT / "figures"
RES = ROOT / "results"

# Plain names (missing chart, tables) and direction-of-increase names (correlation chart).
NAMES = {
    "bmi": "Body mass index", "high_bp": "High blood pressure", "high_chol": "High cholesterol",
    "chol_check_5yr": "Cholesterol checked in 5 years", "smoking": "Smoking status",
    "phys_active": "Physically active", "heavy_drinker": "Heavy drinking",
    "heart_disease": "Coronary heart disease", "stroke": "Stroke", "diff_walk": "Difficulty walking",
    "gen_health": "Self-rated general health", "phys_hlth_days": "Poor physical-health days",
    "ment_hlth_days": "Poor mental-health days", "age_group": "Age group", "female": "Sex",
    "income": "Household income", "education": "Education", "has_insurance": "Health insurance",
    "cost_barrier": "Couldn't afford a doctor",
}
CORR_NAMES = {
    **NAMES, "bmi": "Higher BMI", "smoking": "Smoking (never to current)",
    "gen_health": "Worse self-rated health", "phys_hlth_days": "More poor physical-health days",
    "ment_hlth_days": "More poor mental-health days", "age_group": "Older age", "female": "Female",
    "income": "Higher income", "education": "More education", "has_insurance": "Has health insurance",
}


# --- Data helpers -------------------------------------------------------------------------------
def rate_table(df, col, levels, labels, variable):
    rows = []
    for lev, lab in zip(levels, labels):
        g = df[df[col] == lev] if not callable(lev) else df[lev(df[col])]
        rows.append({
            "variable": variable, "level": lab, "n": len(g), "n_diabetes": int(g["diabetes"].sum()),
            "rate_pct": 100 * g["diabetes"].mean(),
            "rate_weighted_pct": 100 * np.average(g["diabetes"], weights=g["survey_weight"]),
        })
    return pd.DataFrame(rows)


# --- Figure 1: outcome split (tall segmented bar) -----------------------------------------------
def fig_outcome(df):
    counts = df["diabetes_3class"].value_counts().reindex([0, 1, 2])
    share = 100 * counts / counts.sum()
    parts = [("No diabetes", share[0], BLUE_250, NEAR_BLACK),
             ("Prediabetes", share[1], BLUE_500, "white"),
             ("Diabetes", share[2], BLUE_700, "white")]

    fig = plt.figure(figsize=(6.5, 1.0))
    ax = fig.add_axes([0.0, 0.5, 1.0, 0.29 / 1.0])   # 28px-tall bar
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ux, _ = units_per_inch(ax)
    gap, pad = GAP_IN * ux, 8 * PX * ux
    start, handles = 0.0, []
    for name, s, fill, ink in parts:
        x0, x1 = start + (gap / 2 if start > 0 else 0), start + s - (gap / 2 if start + s < 99.999 else 0)
        rounded_bar(ax, 0.5, x1 - x0, 1.0, fill, horizontal=True, base=x0, round_base=True)
        label = f"{s:.1f}%"
        fits = (x1 - x0) / ux >= text_width_in(fig, label, 9) + 2 * 8 * PX
        if fits:
            ax.text(x0 + pad, 0.5, label, ha="left", va="center", color=ink, fontsize=9, fontweight="bold")
        handles.append(Patch(facecolor=fill, label=name if fits else f"{name} {label}"))
        start += s
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.42), ncol=3,
               handlelength=1.0, handleheight=1.0, columnspacing=1.6, labelcolor=INK)
    fig.savefig(FIG / "fig1_outcome.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pd.DataFrame({"variable": "outcome", "level": [p[0] for p in parts],
                         "n": counts.values, "rate_pct": share.values})


# --- Figure 2: rate by ordered group (2x2 small multiples, shared y) ----------------------------
def fig_groups(df):
    bmi_bands = [(lambda s: s < 18.5, "<18.5"), (lambda s: (s >= 18.5) & (s < 25), "18.5–25"),
                 (lambda s: (s >= 25) & (s < 30), "25–30"), (lambda s: (s >= 30) & (s < 35), "30–35"),
                 (lambda s: (s >= 35) & (s < 40), "35–40"), (lambda s: s >= 40, "40+")]
    age_labels = ["18–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54", "55–59",
                  "60–64", "65–69", "70–74", "75–79", "80+"]
    panels = [
        ("Age", "Age group (years)", "age_group", list(range(1, 14)), age_labels),
        ("Body mass index", "BMI (kg/m²)", "bmi", [b[0] for b in bmi_bands], [b[1] for b in bmi_bands]),
        ("Household income", "Income ($ thousands per year)", "income", list(range(1, 8)),
         ["<15", "15–25", "25–35", "35–50", "50–100", "100–200", "200+"]),
        ("Self-rated general health", "Respondent's own rating", "gen_health", [1, 2, 3, 4, 5],
         ["Excellent", "Very good", "Good", "Fair", "Poor"]),
    ]
    tables = [rate_table(df, col, levs, labs, title) for title, _, col, levs, labs in panels]
    ymax = 5 * np.ceil(max(t["rate_pct"].max() for t in tables) * 1.12 / 5)

    fig = plt.figure(figsize=(6.5, 5.0))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.94, bottom=0.10, wspace=0.18, hspace=0.62)
    axes = fig.subplots(2, 2).ravel()
    for i, (ax, (title, xlabel, _, _, labs), t) in enumerate(zip(axes, panels, tables)):
        n = len(labs)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(0, ymax)
        w = bar_thickness(ax)
        rates = t["rate_pct"].to_numpy()
        for j, r in enumerate(rates):
            rounded_bar(ax, j, r, w, BLUE)
        for j in {int(rates.argmin()), int(rates.argmax())}:      # label the extremes only
            ax.text(j, rates[j] + ymax * 0.02, f"{rates[j]:.0f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(range(n))
        if title == "Age":   # 13 bands: label every other one
            ax.set_xticklabels([l if k % 2 == 0 else "" for k, l in enumerate(labs)])
        elif title in ("Household income", "Self-rated general health"):   # too wide on one line
            ax.set_xticklabels([l.replace("–", "–\n") if "–" in l else l.replace(" ", "\n") for l in labs])
        else:
            ax.set_xticklabels(labs)
        ax.set_title(title, loc="left", color=INK, pad=6)
        ax.set_xlabel(xlabel, labelpad=5)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_ylabel("Share with diabetes" if i % 2 == 0 else "")
        if i % 2:
            ax.set_yticklabels([])
        style_value_axis(ax, "y")
    fig.savefig(FIG / "fig2_rate_by_group.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pd.concat(tables, ignore_index=True)


# --- Figure 3: rate with vs without each yes/no factor (dumbbell) -------------------------------
def fig_risk_factors(df, overall):
    factors = [
        ("High blood pressure", "high_bp", 1), ("High cholesterol", "high_chol", 1),
        ("Coronary heart disease", "heart_disease", 1), ("Stroke", "stroke", 1),
        ("Difficulty walking", "diff_walk", 1), ("No leisure-time activity", "phys_active", 0),
        ("Former or current smoker", "smoking", "ever"), ("Heavy drinking", "heavy_drinker", 1),
        ("Couldn't afford a doctor", "cost_barrier", 1), ("No health insurance", "has_insurance", 0),
    ]
    rows = []
    for name, col, yes in factors:
        s = df[col]
        has = s.isin([1, 2]) if yes == "ever" else (s == yes)
        hasnt = (s == 0) if yes == "ever" else (s == 1 - yes)
        for flag, mask in (("with", has), ("without", hasnt)):
            g = df[mask]
            rows.append({"variable": name, "level": flag, "n": len(g), "n_diabetes": int(g["diabetes"].sum()),
                         "rate_pct": 100 * g["diabetes"].mean(),
                         "rate_weighted_pct": 100 * np.average(g["diabetes"], weights=g["survey_weight"])})
    t = pd.DataFrame(rows)
    wide = t.pivot(index="variable", columns="level", values="rate_pct").sort_values("with", ascending=False)

    n = len(wide)
    fig = plt.figure(figsize=(6.5, 0.34 * n + 0.9))
    fig.subplots_adjust(left=0.30, right=0.97, top=1 - 0.55 / (0.34 * n + 0.9), bottom=0.45 / (0.34 * n + 0.9))
    ax = fig.add_subplot()
    xmax = 5 * np.ceil(wide.to_numpy().max() * 1.12 / 5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(n - 0.5, -0.5)
    ax.axvline(overall, color=INK2, lw=HAIR, zorder=1)
    ax.text(overall, -0.75, f"All respondents {overall:.1f}%", ha="center", va="bottom", fontsize=8, color=INK2)
    for i, (name, r) in enumerate(wide.iterrows()):
        ax.plot([r["without"], r["with"]], [i, i], color=AXIS, lw=1.5, solid_capstyle="round", zorder=2)
        for key, fill in (("without", BLUE_250), ("with", BLUE_600)):
            ax.plot(r[key], i, "o", ms=7.5, mfc=fill, mec=SURFACE, mew=1.5, zorder=3)
        right = r["with"] >= r["without"]
        ax.text(r["with"] + (0.6 if right else -0.6), i, f"{r['with']:.0f}%", ha="left" if right else "right",
                va="center", fontsize=8.5)
    ax.set_yticks(range(n), wide.index, color=INK)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Share with diabetes", labelpad=5)
    style_value_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], ls="", marker="o", ms=7.5, mfc=c, mec=SURFACE, mew=1.5, label=l)
               for c, l in ((BLUE_250, "Without the factor"), (BLUE_600, "With the factor"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.30, 1.0), ncol=2, handletextpad=0.3,
               columnspacing=1.6, labelcolor=INK)
    fig.savefig(FIG / "fig3_risk_factors.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return t


# --- Figure 4: correlation with diabetes (diverging bars) ---------------------------------------
def fig_correlation(df, features):
    corr = df[["diabetes", *features]].corr(method="spearman")
    r = corr["diabetes"].drop("diabetes").sort_values(ascending=False)
    n = len(r)
    h = 0.24 * n + 0.8
    fig = plt.figure(figsize=(6.5, h))
    fig.subplots_adjust(left=0.36, right=0.97, top=1 - 0.45 / h, bottom=0.45 / h)
    ax = fig.add_subplot()
    lim = np.ceil(r.abs().max() * 1.25 * 20) / 20
    ax.set_xlim(-lim * 0.75, lim)
    ax.set_ylim(n - 0.5, -0.5)
    w = bar_thickness(ax, horizontal=True)
    for i, v in enumerate(r):
        rounded_bar(ax, i, v, w, RED if v > 0 else BLUE, horizontal=True)
        if abs(v) >= 0.2:
            ax.text(v + 0.006, i, f"{v:.2f}", ha="left", va="center", fontsize=8.5)
    ax.axvline(0, color=AXIS, lw=HAIR, zorder=3)
    ax.set_yticks(range(n), [CORR_NAMES[c] for c in r.index], color=INK)
    ax.set_xlabel("Spearman correlation with diabetes", labelpad=5)
    style_value_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    handles = [Patch(facecolor=RED, label="Higher diabetes rate"), Patch(facecolor=BLUE, label="Lower diabetes rate")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.36, 1.0), ncol=2, handlelength=1.0,
               handleheight=1.0, columnspacing=1.6, labelcolor=INK)
    fig.savefig(FIG / "fig4_correlation.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return corr


# --- Figure 5: missing answers per feature (ranked bars) ----------------------------------------
def fig_missing(df, features):
    miss = (100 * df[features].isna().mean()).sort_values(ascending=False)
    shown = miss[miss > 0]
    n = len(shown)
    h = 0.24 * n + 0.6
    fig = plt.figure(figsize=(6.5, h))
    fig.subplots_adjust(left=0.36, right=0.97, top=1 - 0.15 / h, bottom=0.45 / h)
    ax = fig.add_subplot()
    ax.set_xlim(0, 5 * np.ceil(shown.max() * 1.12 / 5))
    ax.set_ylim(n - 0.5, -0.5)
    w = bar_thickness(ax, horizontal=True)
    for i, v in enumerate(shown):
        rounded_bar(ax, i, v, w, BLUE, horizontal=True)
        if v >= 5:
            ax.text(v + 0.25, i, f"{v:.1f}%", ha="left", va="center", fontsize=8.5)
    ax.set_yticks(range(n), [NAMES[c] for c in shown.index], color=INK)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Respondents with no usable answer", labelpad=5)
    style_value_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    fig.savefig(FIG / "fig5_missing.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return miss


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA)
    dd = pd.read_csv(RES / "data_dictionary.csv")
    features = dd.loc[dd["kind"].isin(["binary", "ordinal", "numeric"]), "column"].tolist()
    overall = 100 * df["diabetes"].mean()

    outcome = fig_outcome(df)
    groups = fig_groups(df)
    risks = fig_risk_factors(df, overall)
    corr = fig_correlation(df, features)
    miss = fig_missing(df, features)

    rates = pd.concat([outcome.assign(figure="fig1"), groups.assign(figure="fig2"), risks.assign(figure="fig3")],
                      ignore_index=True)
    rates.round(2).to_csv(RES / "eda_rates.csv", index=False)
    corr.round(4).to_csv(RES / "eda_correlations.csv")
    miss.round(2).rename("missing_pct").rename_axis("feature").to_csv(RES / "eda_missing.csv")

    # Numbers for the captions and the report text.
    pairs = corr.drop(index="diabetes", columns="diabetes")
    pairs = pairs.where(np.triu(np.ones(pairs.shape, bool), 1)).stack()
    top_pair = pairs.abs().idxmax()
    r_dia = corr["diabetes"].drop("diabetes")
    complete = 100 * df[features].notna().all(axis=1).mean()
    g = groups.set_index(["variable", "level"])["rate_pct"]
    rw = risks.pivot(index="variable", columns="level", values="rate_pct")
    summary = {
        "n": len(df), "diabetes_pct": round(overall, 2),
        "diabetes_weighted_pct": round(100 * np.average(df["diabetes"], weights=df["survey_weight"]), 2),
        "prediabetes_pct": round(float(outcome.loc[1, "rate_pct"]), 2),
        "age_18_24_pct": round(g[("Age", "18–24")], 1), "age_max_band": g["Age"].idxmax(),
        "age_max_pct": round(g["Age"].max(), 1),
        "bmi_healthy_pct": round(g[("Body mass index", "18.5–25")], 1),
        "bmi_40_pct": round(g[("Body mass index", "40+")], 1),
        "income_lowest_pct": round(g[("Household income", "<15")], 1),
        "income_highest_pct": round(g[("Household income", "200+")], 1),
        "health_excellent_pct": round(g[("Self-rated general health", "Excellent")], 1),
        "health_poor_pct": round(g[("Self-rated general health", "Poor")], 1),
        "high_bp_with_without": [round(rw.loc["High blood pressure", k], 1) for k in ("with", "without")],
        "lower_with_factor": rw.index[rw["with"] < rw["without"]].tolist(),
        "strongest_r": [r_dia.abs().idxmax(), round(float(r_dia[r_dia.abs().idxmax()]), 3)],
        "max_pair_r": [list(top_pair), round(float(pairs[top_pair]), 3)],
        "most_missing": [miss.index[0], round(float(miss.iloc[0]), 1)],
        "complete_case_pct": round(complete, 1),
    }
    (RES / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    s = summary
    r_apa = f"{s['max_pair_r'][1]:.2f}".replace("0.", ".", 1)   # APA: no leading zero for r
    captions = f"""# Draft figure captions (APA 7)

Numbers come from `results/eda_summary.json`. All rates are unweighted shares of the
{s['n']:,} BRFSS 2023 respondents with a usable diabetes answer; survey-weighted rates are in
`results/eda_rates.csv`.

**Figure 1**
*Diabetes Status of BRFSS 2023 Respondents*
*Note.* N = {s['n']:,}. "No diabetes" includes diabetes during pregnancy only. Prediabetes
({s['prediabetes_pct']:.1f}%) is grouped with "no diabetes" in the binary target, which leaves
{s['diabetes_pct']:.1f}% positive cases (survey-weighted {s['diabetes_weighted_pct']:.1f}%).

**Figure 2**
*Share of Respondents With Diabetes by Age, Body Mass Index, Income and Self-Rated Health*
*Note.* Labels mark the lowest and highest group in each panel. BMI bands follow the WHO cut-offs
(healthy weight 18.5–25; obesity classes I–III from 30).

**Figure 3**
*Share With Diabetes Among Respondents With and Without Each Risk Factor*
*Note.* The vertical line is the rate across all respondents ({s['diabetes_pct']:.1f}%). Labels give the
rate among respondents with the factor. These are crude rates, not adjusted for age or other factors.

**Figure 4**
*Spearman Rank Correlation of Each Feature With Diabetes*
*Note.* Ordered features are coded so that a positive value means the diabetes rate rises as the
feature increases. The strongest correlation between two features is
*r* = {r_apa} ({NAMES[s['max_pair_r'][0][0]]} and {NAMES[s['max_pair_r'][0][1]].lower()}); the full
matrix is in `results/eda_correlations.csv`.

**Figure 5**
*Share of Respondents With No Usable Answer, by Feature*
*Note.* "Don't know" and "refused" count as missing. High cholesterol is not asked of respondents
whose cholesterol was never checked. Sex has no missing values and is not shown.
{s['complete_case_pct']:.1f}% of respondents answered every feature.
"""
    (FIG / "captions.md").write_text(captions)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
