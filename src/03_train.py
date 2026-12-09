"""Steps 4-5: hold out a test set, build the preprocessing pipelines, tune and cross-validate the models.

Models: majority-class baseline, logistic regression, decision tree, random forest,
histogram gradient boosting and a small neural network (MLP).

Each model gets a small grid search scored by 5-fold stratified cross-validation on the training
set; the best setting (by ROC-AUC) is reported and refitted on the whole training set. Every model
handles the 1-in-7 class imbalance the same way: classes weighted inversely to their frequency
(class_weight="balanced"; balanced sample weights for the MLP, which has no class_weight option).
The decision threshold is chosen later, in Step 6.

Input : data/processed/brfss2023_clean.parquet  (from src/01_load_clean.py)
        results/data_dictionary.csv             (feature list and kinds)
Output: data/processed/split.parquet            row -> "train" / "test"; every later step uses this split
        results/cv_folds.csv                    every metric, every fold, best setting per model
        results/cv_results.csv                  mean and SD per model, with the chosen setting
        results/search/<model>.csv              every setting tried, with its mean CV ROC-AUC
        results/models/<model>.joblib           best pipeline, refitted on the whole training set

The test set is never read here. All preprocessing sits inside the Pipeline, so in cross-validation
it is fitted on the training folds only.

Run:    .venv/bin/python src/03_train.py [--models logreg tree ...]
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "brfss2023_clean.parquet"
SPLIT = ROOT / "data" / "processed" / "split.parquet"
RES = ROOT / "results"
MODELS_DIR = RES / "models"
SEARCH_DIR = RES / "search"

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
N_CPU = 10
TARGET = "diabetes"
MISSING_CODE = -1   # missing answers become their own category / a value below every real code

SCORING = {
    "roc_auc": "roc_auc",                     # model-selection metric
    "pr_auc": "average_precision",
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
}


def load():
    df = pd.read_parquet(DATA)
    dd = pd.read_csv(RES / "data_dictionary.csv")
    numeric = dd.loc[dd["kind"] == "numeric", "column"].tolist()
    categorical = dd.loc[dd["kind"].isin(["binary", "ordinal"]), "column"].tolist()
    return df, numeric, categorical


def make_split(df):
    """Stratified 80/20 split by row number, saved so evaluation reuses exactly the same test set."""
    rows = np.arange(len(df))
    train_rows, test_rows = train_test_split(rows, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
    split = pd.DataFrame({"row": rows, "split": "train"})
    split.loc[test_rows, "split"] = "test"
    split.to_parquet(SPLIT, index=False)
    return np.sort(train_rows), np.sort(test_rows)


# --- Preprocessing ------------------------------------------------------------------------------
def onehot_preprocessor(df, numeric, categorical):
    """For logistic regression and the MLP.
    Numeric: median-impute, standardise, plus a 0/1 flag per column marking imputed values.
    Categorical (yes/no and ordered answers): missing -> its own level, then one-hot with a fixed
    reference level (the lowest code: 'no' for yes/no questions, the first band for ordered ones),
    so logistic-regression odds ratios read as 'compared with the reference group'."""
    refs = [float(df[c].min()) for c in categorical]
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CODE)),
        ("onehot", OneHotEncoder(drop=refs, handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num, numeric),
        ("num_missing", MissingIndicator(features="all"), numeric),
        ("cat", cat, categorical),
    ])


def tree_preprocessor(df, numeric, categorical):
    """For tree models: keep the original codes (ordered features stay ordered) and set missing to -1,
    below every real value, so one split can separate 'no answer' from the rest."""
    return ColumnTransformer([
        ("all", SimpleImputer(strategy="constant", fill_value=MISSING_CODE), numeric + categorical),
    ])


# --- Models -------------------------------------------------------------------------------------
# name -> label, preprocessor, estimator, grid (keys without the "model__" prefix),
#         jobs (parallel CV fits; models that use every core themselves run their fits one at a time)
MODELS = {
    "baseline": dict(label="Majority class", prep=onehot_preprocessor,
                     est=DummyClassifier(strategy="most_frequent"), grid={}, jobs=N_FOLDS),
    "logreg": dict(label="Logistic regression", prep=onehot_preprocessor,
                   est=LogisticRegression(class_weight="balanced", max_iter=2000),
                   grid={"C": [0.01, 0.1, 1.0]}, jobs=N_CPU),
    "tree": dict(label="Decision tree", prep=tree_preprocessor,
                 est=DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                 grid={"max_depth": [6, 10, 14], "min_samples_leaf": [50, 200]}, jobs=N_CPU),
    "forest": dict(label="Random forest", prep=tree_preprocessor,
                   est=RandomForestClassifier(n_estimators=200, max_samples=0.5, class_weight="balanced",
                                              n_jobs=N_CPU, random_state=SEED),
                   grid={"min_samples_leaf": [20, 100], "max_features": ["sqrt", 0.5]}, jobs=1),
    "hgb": dict(label="Gradient boosting", prep=tree_preprocessor,
                est=HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                                   n_iter_no_change=20, class_weight="balanced",
                                                   random_state=SEED),
                grid={"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31, 63]}, jobs=1),
    "mlp": dict(label="Neural network (MLP)", prep=onehot_preprocessor,
                est=MLPClassifier(batch_size=512, learning_rate_init=1e-3, max_iter=100, early_stopping=True,
                                  n_iter_no_change=5, random_state=SEED),
                grid={"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]}, jobs=N_CPU,
                sample_weight=True),
}


def search_model(name, df, numeric, categorical, X, y, cv):
    spec = MODELS[name]
    pipe = Pipeline([("prep", spec["prep"](df, numeric, categorical)), ("model", spec["est"])])
    grid = {f"model__{k}": v for k, v in spec["grid"].items()}
    search = GridSearchCV(pipe, grid, scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=spec["jobs"],
                          return_train_score=True, error_score="raise")
    fit_params = ({"model__sample_weight": compute_sample_weight("balanced", y)}
                  if spec.get("sample_weight") else {})
    search.fit(X, y, **fit_params)   # also refits the best setting on the whole training set

    cvr, best = search.cv_results_, search.best_index_
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    folds = pd.DataFrame([{
        "model": name, "label": spec["label"], "fold": k + 1,
        **{f"test_{m}": cvr[f"split{k}_test_{m}"][best] for m in SCORING},
        **{f"train_{m}": cvr[f"split{k}_train_{m}"][best] for m in SCORING},
        "fit_time": cvr["mean_fit_time"][best],
        "best_params": json.dumps(params, default=str),
    } for k in range(N_FOLDS)])
    tried = pd.DataFrame({
        "params": [json.dumps({k.removeprefix("model__"): v for k, v in p.items()}, default=str)
                   for p in cvr["params"]],
        "roc_auc_mean": cvr["mean_test_roc_auc"], "roc_auc_sd": cvr["std_test_roc_auc"],
        "pr_auc_mean": cvr["mean_test_pr_auc"], "train_roc_auc_mean": cvr["mean_train_roc_auc"],
        "fit_time_s": cvr["mean_fit_time"], "rank": cvr["rank_test_roc_auc"],
    }).sort_values("rank")
    tried.round(4).to_csv(SEARCH_DIR / f"{name}.csv", index=False)
    joblib.dump(search.best_estimator_, MODELS_DIR / f"{name}.joblib")
    return folds, params, len(tried)


def summarise(folds):
    rows = []
    for (model, label), g in folds.groupby(["model", "label"], sort=False):
        row = {"model": model, "label": label}
        for m in SCORING:
            row[f"{m}_mean"] = g[f"test_{m}"].mean()
            row[f"{m}_sd"] = g[f"test_{m}"].std(ddof=1)
        row["train_roc_auc_mean"] = g["train_roc_auc"].mean()   # vs roc_auc_mean: overfitting check
        row["fit_time_s_mean"] = g["fit_time"].mean()
        row["best_params"] = g["best_params"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def main(model_names):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    df, numeric, categorical = load()
    features = numeric + categorical
    train_rows, test_rows = make_split(df)
    train = df.iloc[train_rows]
    X, y = train[features], train[TARGET]
    print(f"Train {len(train_rows):,} rows ({100 * y.mean():.2f}% diabetes) | "
          f"test {len(test_rows):,} rows ({100 * df[TARGET].iloc[test_rows].mean():.2f}%) held out, not used")
    print(f"Features: {len(numeric)} numeric, {len(categorical)} categorical", flush=True)

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_frames = []
    for name in model_names:
        t0 = time.time()
        folds, params, n_tried = search_model(name, df, numeric, categorical, X, y, cv)
        fold_frames.append(folds)
        print(f"  {MODELS[name]['label']:22s} ROC-AUC {folds['test_roc_auc'].mean():.4f} ± "
              f"{folds['test_roc_auc'].std(ddof=1):.4f}  best of {n_tried}: {params}  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    folds = pd.concat(fold_frames, ignore_index=True)
    # Keep results of models not rerun this time, if they came from this same procedure.
    path = RES / "cv_folds.csv"
    if path.exists():
        prev = pd.read_csv(path)
        if "best_params" in prev.columns:
            folds = pd.concat([prev[~prev["model"].isin(model_names)], folds], ignore_index=True)
    order = {m: i for i, m in enumerate(MODELS)}
    folds = folds.sort_values(["model", "fold"], key=lambda s: s.map(order) if s.name == "model" else s)
    folds.to_csv(path, index=False)
    summary = summarise(folds)
    summary.round(4).to_csv(RES / "cv_results.csv", index=False)

    show = summary.set_index("label")
    cols = ["roc_auc", "pr_auc", "recall", "precision", "f1", "balanced_accuracy"]
    print(f"\n{N_FOLDS}-fold cross-validation on the training set (mean ± SD; threshold 0.5):")
    print(pd.DataFrame({c: [f"{m:.3f} ± {s:.3f}" for m, s in zip(show[f'{c}_mean'], show[f'{c}_sd'])]
                        for c in cols}, index=show.index).to_string())
    print("\nTrain vs CV ROC-AUC (a large gap means overfitting):")
    print(show[["train_roc_auc_mean", "roc_auc_mean"]].round(4).to_string())

    missing = [m for m in MODELS if m not in summary["model"].values]
    print(f"\nStep 5 check - cv_results.csv has {len(summary)} of {len(MODELS)} models"
          + (f"; missing: {missing}" if missing else ", all with mean ± SD"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    main(ap.parse_args().models)
