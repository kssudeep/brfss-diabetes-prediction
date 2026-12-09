# Draft figure captions (APA 7): interpretation

All results use the held-out test set (N = 86,468) and the screening threshold fixed in Step 6
(gradient boosting: 0.441), except the odds ratios, which come from the logistic regression fitted
on the training set.

**Figure 10**
*Permutation Feature Importance on the Test Set*
*Note.* Each feature was shuffled 10 times; dots give the mean drop in test ROC-AUC and lines one standard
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
*Note.* Gradient boosting at the screening threshold. Lines are 95% bootstrap confidence intervals (500
resamples); vertical lines mark the value for all test respondents. ROC-AUC within an age band is lower than
overall because the band removes most of the age differences the model relies on. Race and ethnicity were not
model inputs.

**Figure 13**
*Traits of Diabetes Cases the Screening Threshold Catches and Misses*
*Note.* Test-set respondents with diabetes, split by whether gradient boosting flagged them at the screening
threshold. Shares are among respondents who answered the question.
