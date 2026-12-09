"""Step 2: load the CDC BRFSS 2023 file, recode survey answers, build the diabetes target.

Input : data/raw/LLCP2023XPT.zip (or an extracted LLCP2023.XPT) downloaded from cdc.gov
Output: data/processed/brfss2023_clean.parquet  cleaned analysis dataset
        results/data_dictionary.csv            one row per output column
        results/raw_value_counts.csv           raw codes per source variable, to check against the codebook
        results/cleaning_report.json           row counts and prevalence

Run:    .venv/bin/python src/01_load_clean.py
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parent.parent

# BRFSS codes not listed in a mapping (7/77 don't know, 9/99 refused, 14 age unknown, blanks)
# become missing. Each entry: source variable -> (clean name, kind, mapping or rule, description).
# kind: binary | ordinal | numeric | weight | subgroup (kept for fairness analysis, not a model input by default)
YES1_NO2 = {1: 1, 2: 0}        # core questions: 1 = yes, 2 = no
CALC_NO1_YES2 = {1: 0, 2: 1}   # calculated risk-factor flags: 1 = no, 2 = yes
DAYS = "days"                  # 1-30 days, 88 = none -> 0, 77/99 -> missing

FEATURES = {
    "_BMI5":    ("bmi", "numeric", "bmi", "Body mass index (computed by CDC from self-reported height and weight)"),
    "_RFHYPE6": ("high_bp", "binary", CALC_NO1_YES2, "Ever told high blood pressure by a health professional"),
    "_RFCHOL3": ("high_chol", "binary", CALC_NO1_YES2, "Ever told high cholesterol (among those ever checked)"),
    "CHOLCHK3": ("chol_check_5yr", "binary", {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 8: 0},
                 "Cholesterol checked within the past 5 years"),
    "_SMOKER3": ("smoking", "ordinal", {4: 0, 3: 1, 2: 2, 1: 2}, "Smoking status: 0 never, 1 former, 2 current"),
    "_TOTINDA": ("phys_active", "binary", {1: 1, 2: 0}, "Any leisure-time physical activity in the past 30 days"),
    "_RFDRHV8": ("heavy_drinker", "binary", CALC_NO1_YES2, "Heavy drinking (men >14, women >7 drinks/week)"),
    # Fruit/vegetable intake (_FRTLT1A, _VEGLT1A) is not asked in 2023: no such columns in the file.
    "CVDCRHD4": ("heart_disease", "binary", YES1_NO2, "Ever told coronary heart disease or angina"),
    "CVDSTRK3": ("stroke", "binary", YES1_NO2, "Ever told had a stroke"),
    "DIFFWALK": ("diff_walk", "binary", YES1_NO2, "Serious difficulty walking or climbing stairs"),
    "GENHLTH":  ("gen_health", "ordinal", {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}, "Self-rated health: 1 excellent ... 5 poor"),
    "PHYSHLTH": ("phys_hlth_days", "numeric", DAYS, "Days of poor physical health in the past 30"),
    "MENTHLTH": ("ment_hlth_days", "numeric", DAYS, "Days of poor mental health in the past 30"),
    "_AGEG5YR": ("age_group", "ordinal", {i: i for i in range(1, 14)}, "Age group: 1 = 18-24 ... 13 = 80+"),
    "_SEX":     ("female", "binary", {1: 0, 2: 1}, "Sex: 1 female, 0 male"),
    "_INCOMG1": ("income", "ordinal", {i: i for i in range(1, 8)}, "Household income: 1 <$15k ... 7 >=$200k"),
    "_EDUCAG":  ("education", "ordinal", {1: 1, 2: 2, 3: 3, 4: 4},
                 "Education: 1 no HS diploma, 2 HS, 3 some college, 4 college graduate"),
    "PRIMINS1": ("has_insurance", "binary", {**{i: 1 for i in range(1, 11)}, 88: 0}, "Has any health coverage"),
    "MEDCOST1": ("cost_barrier", "binary", YES1_NO2, "Could not see a doctor in the past year because of cost"),
    "_RACEGR3": ("race_eth", "subgroup", {i: i for i in range(1, 6)},
                 "Race/ethnicity: 1 White, 2 Black, 3 Other, 4 Multiracial (all non-Hispanic), 5 Hispanic"),
    "_LLCPWT":  ("survey_weight", "weight", None, "CDC final survey weight"),
}
TARGET_SOURCE = "DIABETE4"  # 1 yes, 2 yes but only during pregnancy, 3 no, 4 prediabetes, 7 DK, 9 refused
REQUIRED = {TARGET_SOURCE, "_BMI5", "_RFHYPE6", "_RFCHOL3", "_AGEG5YR", "_SEX"}
# CDC's file is not UTF-8: the label of RCSXBRTH contains a Windows-1252 acute accent ("CHILD´S").
XPT_ENCODING = "windows-1252"


def find_xpt(raw_dir: Path) -> Path:
    """Return the XPT file, extracting it from the CDC zip if needed."""
    xpts = [p for p in raw_dir.iterdir() if p.name.strip().upper().endswith(".XPT")]
    if xpts:
        return xpts[0]
    zips = sorted(raw_dir.glob("LLCP2023*.zip")) or sorted(raw_dir.glob("*.zip"))
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                # CDC's member name has a trailing space ("LLCP2023.XPT "), so strip it.
                if member.strip().upper().endswith(".XPT"):
                    out = raw_dir / member.strip()
                    print(f"Extracting {member!r} from {z.name} ...")
                    with zf.open(member) as src, open(out, "wb") as dst:
                        while chunk := src.read(1 << 24):
                            dst.write(chunk)
                    return out
    raise FileNotFoundError(f"No .XPT file or zip containing one in {raw_dir}")


def recode(series: pd.Series, rule) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").round(6)  # XPT stores floats; tiny values like 5.4e-79 mean blank
    if rule is None:
        return s
    if rule == "bmi":
        return (s / 100).where((s >= 1200) & (s <= 9999))  # CDC stores BMI x100; valid range 12.00-99.99
    if rule == DAYS:
        return s.where(s.between(1, 30)).mask(s == 88, 0)
    return s.map(rule)  # codes not in the mapping -> NaN


def main(raw_dir: Path, processed_dir: Path, results_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    xpt = find_xpt(raw_dir)
    _, meta = pyreadstat.read_xport(str(xpt), metadataonly=True, encoding=XPT_ENCODING)
    available = set(meta.column_names)
    wanted = [TARGET_SOURCE, *FEATURES]
    missing = [c for c in wanted if c not in available]
    if REQUIRED & set(missing):
        raise KeyError(f"Required variables not in file: {sorted(REQUIRED & set(missing))}")
    if missing:
        print(f"WARNING: optional variables not in file, skipped: {missing}")
    usecols = [c for c in wanted if c in available]

    print(f"Reading {len(usecols)} of {len(available)} columns from {xpt.name} ...")
    raw, _ = pyreadstat.read_xport(str(xpt), usecols=usecols, encoding=XPT_ENCODING)
    n_raw = len(raw)
    print(f"Raw rows: {n_raw:,}")

    # Raw code counts, so every mapping above can be checked against the CDC codebook.
    vc_rows = []
    for col in usecols:
        if col in ("_BMI5", "_LLCPWT"):
            continue
        counts = pd.to_numeric(raw[col], errors="coerce").round(6).value_counts(dropna=False).sort_index()
        vc_rows += [{"variable": col, "code": code, "count": n} for code, n in counts.items()]
    pd.DataFrame(vc_rows).to_csv(results_dir / "raw_value_counts.csv", index=False)

    # Target: 1 = diabetes; 2 (pregnancy only), 3 (no), 4 (prediabetes) = 0; 7/9/blank dropped.
    t = pd.to_numeric(raw[TARGET_SOURCE], errors="coerce").round(6)
    clean = pd.DataFrame(index=raw.index)
    clean["diabetes"] = t.map({1: 1, 2: 0, 3: 0, 4: 0})
    clean["diabetes_3class"] = t.map({3: 0, 2: 0, 4: 1, 1: 2})  # 0 none, 1 prediabetes, 2 diabetes

    dictionary = [
        {"column": "diabetes", "source": TARGET_SOURCE, "kind": "target",
         "description": "Ever told by a doctor they have diabetes (1) vs not, incl. prediabetes and pregnancy-only (0)"},
        {"column": "diabetes_3class", "source": TARGET_SOURCE, "kind": "target_alt",
         "description": "0 no diabetes, 1 prediabetes, 2 diabetes (optional extension)"},
    ]
    for src, (name, kind, rule, desc) in FEATURES.items():
        if src in available:
            clean[name] = recode(raw[src], rule)
            dictionary.append({"column": name, "source": src, "kind": kind, "description": desc})

    n_no_target = int(clean["diabetes"].isna().sum())
    clean = clean[clean["diabetes"].notna()].reset_index(drop=True)
    clean["diabetes"] = clean["diabetes"].astype("int8")
    clean["diabetes_3class"] = clean["diabetes_3class"].astype("int8")

    dd = pd.DataFrame(dictionary)
    dd["missing_pct"] = dd["column"].map(lambda c: round(100 * clean[c].isna().mean(), 2))
    dd.to_csv(results_dir / "data_dictionary.csv", index=False)
    clean.to_parquet(processed_dir / "brfss2023_clean.parquet", index=False)

    w = clean.get("survey_weight")
    feature_cols = [r["column"] for r in dictionary if r["kind"] in ("binary", "ordinal", "numeric")]
    report = {
        "source_file": xpt.name,
        "rows_raw": n_raw,
        "rows_dropped_no_target": n_no_target,
        "rows_clean": len(clean),
        "n_model_features": len(feature_cols),
        "skipped_variables": missing,
        "diabetes_prevalence_unweighted_pct": round(100 * clean["diabetes"].mean(), 2),
        "diabetes_prevalence_weighted_pct": (
            round(100 * np.average(clean["diabetes"], weights=w.fillna(0)), 2) if w is not None else None
        ),
        "prediabetes_pct_unweighted": round(100 * (clean["diabetes_3class"] == 1).mean(), 2),
        "rows_complete_on_all_features": int(clean[feature_cols].notna().all(axis=1).sum()),
    }
    (results_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print("\nMissing % per column:")
    print(dd[["column", "kind", "missing_pct"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    main(a.raw_dir, a.processed_dir, a.results_dir)
