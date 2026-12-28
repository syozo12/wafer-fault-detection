# EXPERIMENTS.md

Follow AGENTS.md. Experiments 1-4 compare options using train CV and validation only. Test is used once, at the end.

## E1: Split and baselines
- Split: stratified 70/15/15. Also run a chronological split by timestamp as a separate robustness check.
- Models: Logistic Regression, Random Forest, XGBoost or LightGBM, SVM (linear, RBF), MLP (256-128-64, regularized, early stopping).
- Same splits, folds and base preprocessing (drop high-missing, median impute, drop constants, scale). Include a dummy "always pass" baseline.
- Selection: 5-fold stratified CV PR-AUC on train, confirmed on validation.
- Output: `results/metrics/e1_models.csv`, PR curves.

## E2: Imputation and imbalance
- Imputation: median vs KNN.
- Imbalance: none, class weights (or cost-sensitive boosting), SMOTE, each at threshold 0.50 and tuned.
- Question: does SMOTE catch more fails without too many false alarms?
- Output: `results/metrics/e2_imbalance.csv` with recall, precision, PR-AUC, MCC, false positives.

## E3: Feature selection and cost
- All cleaned features vs Top 50 vs Top 100.
- Rankers: mutual information, L1, RF importance (RFE optional), fitted inside each training fold.
- Also record fit time, inference time per wafer and model size.
- Output: `results/metrics/e3_features.csv`.

## E4: Threshold optimization
- Use the chosen pipeline, fitted on train. Sweep thresholds on validation only.
- Rule (fix before running): target fail recall >= 0.80, then take the highest precision. The target is a project assumption.
- Report if precision becomes too low to be useful.
- Output: `results/metrics/e4_thresholds.csv`, precision-recall trade-off plot, chosen threshold in JSON.

## E5: SHAP stability
- Run SHAP on the one best model only. Start with 3 seeds (0, 1, 42) x 3 folds; explain held-out fold rows.
- Time one run first. Expand to 5 x 5 only if runtime allows. If the best model is an MLP, use a small background sample.
- Measure top-10 overlap (Jaccard), how often each sensor appears in the top 10, and Spearman rank correlation.
- Flag uncertain wafers: scores near the threshold or high disagreement across runs.
- SHAP shows what the model used. Correlation is not physical root cause. Correlated sensors can swap ranks.
- Output: `results/metrics/e5_stability.csv`, summary plot, stability chart.

## Final test
Freeze pipeline and threshold in `configs/final.yaml`, run test once, save `results/metrics/final_test.json` with confidence intervals.
