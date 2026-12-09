# Draft figure captions (APA 7): evaluation

All numbers are for the held-out test set (N = 86,468; 13.8% with diabetes), which was
not used for training, tuning or choosing thresholds.

**Figure 6**
*Test-Set and Cross-Validated ROC-AUC for Each Model*
*Note.* Light dots give the mean 5-fold cross-validated ROC-AUC on the training set; dark dots give the
test-set ROC-AUC with a 95% bootstrap confidence interval (1,000 resamples). The majority-class baseline
(ROC-AUC = .500) is not shown. The largest gap between test and cross-validated ROC-AUC is 0.002.

**Figure 7**
*ROC and Precision-Recall Curves on the Test Set*
*Note.* Gradient boosting (highest cross-validated ROC-AUC) and logistic regression are highlighted; the other
models are grey. Dots mark each highlighted model's screening threshold, set on the training data to catch
85% of diabetes cases. At that threshold gradient boosting catches 84.9% of
cases on the test set with precision 27.6%; logistic regression catches 85.1%
with precision 27.2%.

**Figure 8**
*Confusion Matrices at the Screening Threshold*
*Note.* Thresholds were chosen on the training data to catch 85% of diabetes cases.
Shading shows each cell's share of its row. Gradient boosting flags 42.5% of respondents.

**Figure 9**
*Calibration of Predicted Probabilities on the Test Set*
*Note.* Respondents are grouped into tenths by predicted probability; each point is a group's mean
predicted probability against its observed diabetes rate. Models were trained with balanced class weights,
which raises predicted probabilities above the true rate; ranking (ROC-AUC) and threshold-based screening
are unaffected, but the probabilities would need recalibration before being read as individual risk.
