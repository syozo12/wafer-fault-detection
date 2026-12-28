# Wafer Audit Skill

## Purpose and scope

Build and assess a wafer-failure risk model from the UCI SECOM sensor dataset.
The model captures historical associations; it does not inspect a wafer or establish
physical root cause. Fail (`1`) is the positive class and pass (`0`) is the negative
class. Convert source labels `-1` to `0` and `1` to `1`.

## Data handling

- Keep `data/raw/secom.data` and `data/raw/secom_labels.data` read-only.
- Verify feature and label row counts before splitting.
- Parse label-file timestamps day-first. Timestamps are never model features; use
  them only for a separately identified chronological robustness split.
- Create stratified 70/15/15 train/validation/test row indices once, persist them,
  validate/reuse the saved indices, and keep the three partitions disjoint.
- Keep notebooks for EDA and viewing saved results, not as the source of experiment
  logic or manually entered results.

## Anti-leakage requirements

- Split rows before fitting any preprocessing or model-selection step.
- Put high-missingness filtering, imputation, constant-feature removal, scaling,
  feature selection, optional SMOTE, and estimator in one `imblearn.pipeline.Pipeline`.
- Drop features with more than the configured 50% missingness, using the current
  training fold's missingness only and before imputation.
- Fit every transformer, selector, and resampler only on the training partition or
  the training rows of each CV fold. SMOTE must never receive validation or test rows.
- Use five-fold stratified CV on training rows. Select models and hyperparameters
  using training CV and confirm choices on validation only.
- Tune thresholds on validation only: require fail recall at least 0.80, then choose
  the eligible threshold with highest precision. Report when the target is unreachable.
- Freeze the complete final pipeline and threshold before any one-time final test
  evaluation. Do not tune, select, or change anything after inspecting test results.

## Seeds and audit logging

- Read seeds from `configs/config.yaml`. Default seed is 42; begin stability runs with
  seeds 0, 1, and 42, then add 2 and 3 only if runtime permits.
- Seed Python, NumPy, and model estimators (and any deep-learning library if one is
  introduced).
- Append rather than replace experiment output. Each run records run ID, timestamp,
  git commit, experiment/model, seed, fold, split, preprocessing, parameters,
  threshold, PR-AUC, recall, precision, F1, MCC, false-negative rate, TP/FP/TN/FN,
  fit time, and inference time.
- Never create or report experimental numbers that were not produced by a run.

## Reporting

- Report PR-AUC, fail recall, precision, F1, MCC, false-negative rate, and confusion
  counts; never use accuracy alone.
- Summarize mean and standard deviation across folds/seeds. Add bootstrap 95%
  confidence intervals for validation and final test metrics.
- Generate figures and tables from saved CSV/JSON outputs. PR curves include the
  no-skill baseline derived from the observed fail rate and identify the experiment.
- Validation and test partitions contain few fails, so disclose uncertainty and avoid
  overstating estimates.
- SHAP describes features used by the fitted model, not causal mechanisms. Assess
  explanation stability with held-out fold rows using top-10 Jaccard overlap,
  appearance frequency, and Spearman rank correlation; flag near-threshold or
  disagreement-prone wafers.

## Experiment sequence

Follow the E1-E5 plan and final-test freeze described in [`EXPERIMENTS.md`](../../../EXPERIMENTS.md).
