# Draft figure captions (APA 7)

Numbers come from `results/eda_summary.json`. All rates are unweighted shares of the
432,339 BRFSS 2023 respondents with a usable diabetes answer; survey-weighted rates are in
`results/eda_rates.csv`.

**Figure 1**
*Diabetes Status of BRFSS 2023 Respondents*
*Note.* N = 432,339. "No diabetes" includes diabetes during pregnancy only. Prediabetes
(2.5%) is grouped with "no diabetes" in the binary target, which leaves
13.8% positive cases (survey-weighted 12.1%).

**Figure 2**
*Share of Respondents With Diabetes by Age, Body Mass Index, Income and Self-Rated Health*
*Note.* Labels mark the lowest and highest group in each panel. BMI bands follow the WHO cut-offs
(healthy weight 18.5–25; obesity classes I–III from 30).

**Figure 3**
*Share With Diabetes Among Respondents With and Without Each Risk Factor*
*Note.* The vertical line is the rate across all respondents (13.8%). Labels give the
rate among respondents with the factor. These are crude rates, not adjusted for age or other factors.

**Figure 4**
*Spearman Rank Correlation of Each Feature With Diabetes*
*Note.* Ordered features are coded so that a positive value means the diabetes rate rises as the
feature increases. The strongest correlation between two features is
*r* = .44 (Self-rated general health and poor physical-health days); the full
matrix is in `results/eda_correlations.csv`.

**Figure 5**
*Share of Respondents With No Usable Answer, by Feature*
*Note.* "Don't know" and "refused" count as missing. High cholesterol is not asked of respondents
whose cholesterol was never checked. Sex has no missing values and is not shown.
60.5% of respondents answered every feature.
