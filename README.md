# Predicting diabetes from U.S. health-survey data

A comparison of six machine-learning classifiers that predict diagnosed diabetes from answers to the
CDC's 2023 Behavioral Risk Factor Surveillance System (BRFSS) survey. The data come straight from the
raw CDC file (433,323 respondents) and are cleaned here, not taken from a pre-processed extract.
Everything below is rebuilt by one script from that file.

The full write-up is in [report/AAI6600_Final_Report.pdf](report/AAI6600_Final_Report.pdf) (15 pages, APA style).

## Results

Scores are on a held-out test set of 86,468 respondents (13.8% with diabetes). The test set was not
used for training, tuning or choosing thresholds.

| Model | Test ROC-AUC (95% CI) | PR-AUC | Cross-validated ROC-AUC |
|---|---|---|---|
| **Gradient boosting** | **0.823** (0.819–0.827) | 0.408 | 0.825 |
| Neural network (MLP) | 0.821 (0.818–0.825) | 0.406 | 0.823 |
| Random forest | 0.820 (0.817–0.824) | 0.404 | 0.822 |
| Logistic regression | 0.819 (0.816–0.823) | 0.396 | 0.821 |
| Decision tree | 0.809 (0.805–0.813) | 0.386 | 0.811 |
| Majority class (baseline) | 0.500 | 0.138 | 0.500 |

- **The models are close.** Gradient boosting beats logistic regression on every cross-validation fold
  and on the test set, but by only 0.004 ROC-AUC (95% CI 0.003–0.005). The survey answers set the limit,
  not the algorithm, and logistic regression is almost as good while being far easier to explain.
- **No overfitting.** Each model's test ROC-AUC is within 0.0022 of its cross-validated score.
- **As a screening tool:** with a threshold set on the training data to catch 85% of diabetes cases,
  gradient boosting catches 84.9% on the test set. It flags 42.5% of respondents, and 27.6% of those
  it flags have diabetes.
- **The predicted probabilities run high.** Training with balanced class weights pushes them above the
  true rate. This doesn't change the ranking or the screening results, but the probabilities would need
  recalibrating before being read as an individual's risk.

![ROC and precision-recall curves on the test set](figures/fig7_roc_pr.png)

### What the models learned

1. **Age and self-rated health drive the predictions**, followed by BMI and high blood pressure.
   Gradient boosting and logistic regression agree on these top four (figure 10).
2. **Adjusted odds ratios** from logistic regression: ages 70–74 have 8.8 times the odds of ages 18–24,
   "poor" self-rated health 5.7 times the odds of "excellent", high blood pressure 2.1 times, and each
   5 points of BMI 1.35 times (figure 11).
3. **One threshold does not work equally well for everyone.** It catches 39% of cases among ages 18–44
   against 91% at 65 and older, and 71% at household incomes of $100k or more against 91% under $35k.
   Results by race and ethnicity are more even: 80–87% of cases caught, ROC-AUC 0.80–0.86 (figure 12).
4. **Missed cases look healthy on paper.** Of the 1,808 cases missed in the test set, 28% have high
   blood pressure (against 81% of caught cases) and 30% are under 45 (against 3%). The survey answers
   cannot see diabetes that comes without its usual companion conditions (figure 13).

Associations are cross-sectional, not causal. Two odds ratios most likely reflect reverse causation:
heavy drinking looks protective (0.48) and a recent cholesterol check looks like a risk (3.4), because
people diagnosed with diabetes are told to cut down on alcohol and see doctors more often.

All figures are in [`figures/`](figures/), with draft captions in `figures/captions*.md`. All numbers
are in [`results/`](results/).

## Data

**Source:** Centers for Disease Control and Prevention. (2024). *Behavioral Risk Factor Surveillance
System survey data, 2023* [Data set]. U.S. Department of Health and Human Services.
https://www.cdc.gov/brfss/annual_data/annual_2023.html

- **File:** `LLCP2023XPT.zip` (SAS transport, 93.2 MB; SHA-256
  `d1ab80e4806a1d07bd3e40ec78c971ad9ff920f3ea5f6049780aeaa41ff31f43`). It is public but too large for
  this repository; `run_all.sh` downloads it.
- **Why the raw CDC file:** the widely shared "CDC Diabetes Health Indicators" table (UCI, Kaggle) is a
  pre-cleaned 2015 extract. Starting from the raw file keeps every cleaning decision visible.
- **Why 2023:** BRFSS asks about blood pressure and cholesterol only in odd years, and both are strong
  predictors. The 2024 file does not have them.
- **Target:** "Has a doctor ever told you that you have diabetes?" (`DIABETE4`). Yes = 1; no,
  prediabetes, and diabetes only during pregnancy = 0; "don't know" and "refused" are dropped. That
  leaves 432,339 respondents, 13.8% with diabetes (12.1% using the survey weights).
- **Features (19):** BMI, high blood pressure, high cholesterol, cholesterol check, smoking, physical
  activity, heavy drinking, heart disease, stroke, difficulty walking, self-rated health, poor physical-
  and mental-health days, age group, sex, income, education, health insurance and cost as a barrier to
  care. Race and ethnicity are kept only for the fairness check, not as a model input.
  `results/data_dictionary.csv` lists the source variable and missing share for each.

## How to run

Python 3.13. From the repository folder:

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
# or, with uv:  uv venv --python 3.13 && uv pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` downloads the CDC file if `data/raw/` doesn't have it, then runs the five steps in
order. It takes about 25 minutes on a 10-core laptop. If CDC refuses the download, save the file from
the link above into `data/raw/` and rerun. Each step can also be run on its own:

| Step | Script | Produces |
|---|---|---|
| 1. Load and clean | `src/01_load_clean.py` | cleaned data, data dictionary, cleaning report |
| 2. Explore | `src/02_eda.py` | figures 1–5 |
| 3. Tune and cross-validate | `src/03_train.py` | train/test split, `results/cv_results.csv`, fitted models |
| 4. Evaluate on the test set | `src/04_evaluate.py` | `results/test_metrics.csv`, thresholds, figures 6–9 |
| 5. Interpret | `src/05_interpret.py` | importance, odds ratios, subgroups, missed cases, figures 10–13 |

The cleaned data, the fitted models and the cached predictions are not committed; the scripts rebuild
them. All randomness is seeded, so a rerun reproduces the committed tables.

## Method

- **Cleaning.** 22 of the file's 350 columns are read. BRFSS codes for "don't know" and "refused"
  become missing, "none" becomes 0, and BMI is converted from CDC's ×100 storage.
- **Split.** A stratified 80/20 train/test split with a fixed seed. All preprocessing sits inside a
  scikit-learn `Pipeline`, so in cross-validation it is fitted on the training folds only.
- **Preprocessing.** For logistic regression and the MLP, a missing answer becomes its own category,
  categories are one-hot encoded against a fixed reference group, and numeric features are
  median-imputed (with a missing flag) and standardised. Tree models use the original codes with
  missing set to −1.
- **Class imbalance.** Every model weights classes inversely to their frequency (balanced sample
  weights for the MLP).
- **Model selection.** A small grid search per model, scored by 5-fold stratified cross-validation
  on ROC-AUC. For logistic regression, random forest, gradient boosting and the MLP, every setting tried
  came within 0.003 of the best; only the decision tree was sensitive to its settings (depth and leaf
  size moved it by 0.013). Every search is in `results/search/`.
- **Threshold.** Chosen per model on out-of-fold predictions for the training set: the highest
  threshold that still catches 85% of cases.
- **Evaluation.** Test-set ROC-AUC with 1,000-resample bootstrap confidence intervals, plus PR-AUC,
  confusion matrices and calibration.
- **Interpretation.** Permutation importance, logistic-regression odds ratios with robust (sandwich)
  standard errors for the weighted fit, subgroup metrics with bootstrap intervals, and a profile of
  missed cases.

## Limitations

- **Self-reported data.** Diagnoses, height and weight are as respondents report them, and
  undiagnosed diabetes is counted as "no diabetes".
- **Cross-sectional.** Answers describe people after diagnosis, so some features are partly effects of
  diabetes (see the odds-ratio note above). The model flags people who resemble current patients; it
  does not forecast who will develop diabetes.
- **Survey weights are not used in training.** Results describe the sample, not the U.S. population.
- **One threshold for all.** Age-specific thresholds would catch more young cases.

## Repository layout

```
run_all.sh          rebuild everything from the CDC file
requirements.txt    pinned package versions
src/                one script per step, plus plot_style.py (shared figure style)
figures/            figures 1-13 and draft APA captions
results/            every table behind the figures and text
report/             the final report (PDF)
data/raw/           the CDC file goes here (not committed)
```
