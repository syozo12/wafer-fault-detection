"""Run E2 imputation and imbalance comparisons on saved stratified train/validation rows."""

from __future__ import annotations

import csv
import json
import subprocess
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.data import REPO_ROOT, load_config, load_secom, load_split_indices
from src.features import DropConstantFeatures, DropHighMissingness
from src.train import CSV_COLUMNS, make_pipeline_factory, run_experiment


MODEL_KEYS = (
    "random_forest",
    "lightgbm",
    "logistic_regression",
    "svm_rbf",
)
IMPUTATION_METHODS = ("median", "knn")
IMBALANCE_STRATEGIES = ("none", "class_weight", "smote")


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _condition_config(
    config: dict[str, Any],
    model_key: str,
    imputation: str,
    imbalance_strategy: str,
) -> dict[str, Any]:
    condition = deepcopy(config)
    condition["preprocessing"]["imputation"] = imputation
    condition["preprocessing"]["smote"]["enabled"] = imbalance_strategy == "smote"
    model_params = condition["models"][model_key].setdefault("params", {})
    if "class_weight" in model_params:
        model_params["class_weight"] = (
            "balanced" if imbalance_strategy == "class_weight" else None
        )
    return condition


def pre_run_audit() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.Series,
    dict[str, list[int]],
    pd.DataFrame,
]:
    """Validate saved stratified rows and all E2 pipeline combinations before fitting."""
    config = load_config()
    features, labels = load_secom(config["paths"]["features"], config["paths"]["labels"])
    if features.shape != (1567, 590) or len(labels) != 1567:
        raise ValueError(f"Expected 1,567 rows and 590 sensors; got {features.shape}.")
    if set(labels.unique()) != {0, 1} or int((labels == 1).sum()) != 104:
        raise ValueError("Expected labels mapped to pass=0 and fail=1.")
    if not all(name.startswith("sensor_") for name in features.columns):
        raise ValueError("A label, timestamp, or other non-sensor column is in model features.")

    seed = int(config["seeds"]["default_seed"])
    if seed != 42 or int(config["training"]["cv_folds"]) != 5:
        raise ValueError("E2 requires seed 42 and five-fold stratified CV.")
    if (
        float(config["preprocessing"]["high_missingness_threshold"]) != 0.50
        or config["preprocessing"]["scaling"] != "standard"
        or config["preprocessing"]["feature_selection"]["method"] != "none"
    ):
        raise ValueError("E2 base preprocessing settings do not match E1.")
    if float(config["threshold"]["default"]) != 0.50:
        raise ValueError("E2 fixed-threshold runs require threshold 0.50.")
    target_recall = float(config["threshold"]["target_fail_recall"])
    if target_recall != 0.80:
        raise ValueError("E2 tuned thresholds require the configured 0.80 recall target.")

    splits = load_split_indices(
        config["paths"]["split_indices"],
        n_rows=len(labels),
    )
    if len(splits["train"]) != 1096 or len(splits["validation"]) != 235:
        raise ValueError("Saved stratified train/validation indices have unexpected sizes.")
    train_labels = labels.iloc[splits["train"]]
    validation_labels = labels.iloc[splits["validation"]]
    if min(train_labels.value_counts().values) < 5:
        raise ValueError("Saved training rows cannot support five stratified folds.")
    print(
        f"Saved stratified train: pass={(train_labels == 0).sum()}, "
        f"fail={(train_labels == 1).sum()}; validation: "
        f"pass={(validation_labels == 0).sum()}, fail={(validation_labels == 1).sum()}"
    )

    e1_path = REPO_ROOT / config["paths"]["metrics"] / "e1_models.csv"
    e1 = pd.read_csv(e1_path)
    e1_cv = e1.loc[
        (e1["experiment"] == "e1_stratified") & (e1["split"] == "train_cv")
    ]
    e1_ranking = (
        e1_cv.groupby("model")["pr_auc"].mean().sort_values(ascending=False)
    )
    if not set(MODEL_KEYS).issubset(set(e1_ranking.index)):
        raise ValueError("Missing selected model families in the saved E1 baseline.")
    print("Selected E1 families by saved train-CV PR-AUC:")
    print(e1_ranking.loc[list(MODEL_KEYS)].to_string(float_format=lambda value: f"{value:.4f}"))

    for imputation in IMPUTATION_METHODS:
        for strategy in IMBALANCE_STRATEGIES:
            for model_key in MODEL_KEYS:
                condition = _condition_config(config, model_key, imputation, strategy)
                pipeline = make_pipeline_factory(model_key, condition)(seed)
                if not isinstance(pipeline, Pipeline):
                    raise TypeError(f"{model_key} is not inside one imblearn Pipeline.")
                steps = pipeline.named_steps
                expected_imputer = (
                    SimpleImputer if imputation == "median" else KNNImputer
                )
                if (
                    not isinstance(steps["high_missingness"], DropHighMissingness)
                    or steps["high_missingness"].threshold != 0.50
                    or not isinstance(steps["imputer"], expected_imputer)
                    or not isinstance(steps["constant_features"], DropConstantFeatures)
                    or not isinstance(steps["scaler"], StandardScaler)
                ):
                    raise ValueError(
                        f"Required train-fold preprocessing missing for "
                        f"{model_key}/{imputation}/{strategy}."
                    )
                if strategy == "smote" and not isinstance(steps["smote"], SMOTE):
                    raise ValueError("SMOTE must be inside the training pipeline.")
                if strategy != "smote" and steps["smote"] != "passthrough":
                    raise ValueError("SMOTE must be disabled for non-SMOTE conditions.")
                expected_weight = "balanced" if strategy == "class_weight" else None
                params = condition["models"][model_key].get("params", {})
                if params.get("class_weight") != expected_weight:
                    raise ValueError(
                        f"Unexpected class-weight setting for {model_key}/{strategy}."
                    )

    metrics_path = REPO_ROOT / config["paths"]["metrics"] / "e2_imputation_imbalance.csv"
    if metrics_path.exists() and metrics_path.stat().st_size:
        with metrics_path.open("r", newline="", encoding="utf-8") as stream:
            existing_columns = set(next(csv.reader(stream)))
        required_columns = set(CSV_COLUMNS)
        if not required_columns.issubset(existing_columns):
            raise ValueError(
                "Existing E2 CSV schema is incompatible; refusing to append malformed rows."
            )

    print(
        "PRE-RUN AUDIT PASS: saved stratified indices reused; only train/validation "
        "rows will be sliced; same seed-42 five-fold CV; 24 pipelines verified; "
        "median/KNN and none/class-weight/SMOTE all remain inside imblearn Pipeline; "
        "validation-only threshold target is 0.80."
    )
    return config, features, labels, splits, e1_ranking


def _save_run_config(config: dict[str, Any], timestamp: str) -> Path:
    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    conditions = []
    for imputation in IMPUTATION_METHODS:
        for strategy in IMBALANCE_STRATEGIES:
            conditions.append(
                {
                    "imputation": imputation,
                    "imbalance_strategy": strategy,
                    "models": {
                        key: _condition_config(config, key, imputation, strategy)["models"][key]
                        for key in MODEL_KEYS
                    },
                }
            )
    snapshot = {
        "experiment": "E2 - Imputation and Imbalance",
        "created_at": timestamp,
        "git_commit": _git_commit(),
        "seed": config["seeds"]["default_seed"],
        "cv_folds": config["training"]["cv_folds"],
        "fixed_threshold": config["threshold"]["default"],
        "validation_tuned_target_recall": config["threshold"]["target_fail_recall"],
        "models": list(MODEL_KEYS),
        "conditions": conditions,
        "base_preprocessing": {
            key: value
            for key, value in config["preprocessing"].items()
            if key not in {"imputation", "smote"}
        },
        "saved_stratified_indices": config["paths"]["split_indices"],
        "modeling_splits": ["train", "validation"],
        "test_rows_used_for_modeling": False,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = metrics_dir / f"e2_config_seed42_{stamp}_{uuid.uuid4().hex[:8]}.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return destination


def _condition_name(imputation: str, strategy: str) -> str:
    return f"{imputation} / {strategy.replace('_', ' ')}"


def _plot_saved_comparison(
    metrics_csv: Path,
    current_run_ids: set[str],
    figures_dir: Path,
) -> Path:
    """Plot CV and fixed-validation PR-AUC using only saved E2 CSV rows."""
    saved = pd.read_csv(metrics_csv)
    saved = saved.loc[saved["run_id"].isin(current_run_ids)]
    cv = saved.loc[
        (saved["split"] == "train_cv")
        & (saved["threshold_variant"] == "fixed")
    ]
    validation = saved.loc[
        (saved["split"] == "validation")
        & (saved["threshold_variant"] == "fixed")
    ]
    figure, axes = plt.subplots(2, 2, figsize=(15, 11), sharex=True)
    for model_key, axis in zip(MODEL_KEYS, axes.flat):
        model_cv = cv.loc[cv["model"] == model_key]
        model_validation = validation.loc[validation["model"] == model_key]
        conditions = sorted(
            {
                (str(row.imputation), str(row.imbalance_strategy))
                for row in model_cv.itertuples()
            }
        )
        positions = np.arange(len(conditions))
        for index, (imputation, strategy) in enumerate(conditions):
            cv_rows = model_cv.loc[
                (model_cv["imputation"] == imputation)
                & (model_cv["imbalance_strategy"] == strategy)
            ]
            val_row = model_validation.loc[
                (model_validation["imputation"] == imputation)
                & (model_validation["imbalance_strategy"] == strategy)
            ].iloc[0]
            axis.errorbar(
                cv_rows["pr_auc"].mean(),
                positions[index] - 0.10,
                xerr=cv_rows["pr_auc"].std(),
                fmt="o",
                color="#4C78A8",
                capsize=3,
                label="Train CV mean ± std" if index == 0 else None,
            )
            axis.scatter(
                val_row["pr_auc"],
                positions[index] + 0.10,
                color="#E45756",
                marker="D",
                label="Validation at threshold 0.50" if index == 0 else None,
            )
        axis.set_yticks(
            positions,
            [_condition_name(imputation, strategy) for imputation, strategy in conditions],
        )
        axis.set_title(model_key.replace("_", " ").title())
        axis.grid(axis="x", alpha=0.25)
    for axis in axes[-1, :]:
        axis.set_xlabel("PR-AUC (fail is the positive class)")
    axes[0, 0].legend(fontsize="small")
    figure.suptitle("E2: imputation and imbalance comparison (saved CSV results)")
    figure.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = figures_dir / "e2_imputation_imbalance_pr_auc.png"
    if output.exists():
        output = figures_dir / f"e2_imputation_imbalance_pr_auc_{stamp}.png"
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


def _print_saved_summary(
    metrics_csv: Path,
    metrics_jsonl: Path,
    current_run_ids: set[str],
) -> pd.DataFrame:
    saved = pd.read_csv(metrics_csv)
    saved = saved.loc[saved["run_id"].isin(current_run_ids)]
    json_records = [
        json.loads(line)
        for line in metrics_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    intervals = {
        (record["run_id"], record["threshold_variant"]): record.get("bootstrap_95", {})
        for record in json_records
        if record["run_id"] in current_run_ids
        and record["split"] == "validation"
    }
    summary_rows: list[dict[str, Any]] = []
    for model_key in MODEL_KEYS:
        for imputation in IMPUTATION_METHODS:
            for strategy in IMBALANCE_STRATEGIES:
                condition_rows = saved.loc[
                    (saved["model"] == model_key)
                    & (saved["imputation"] == imputation)
                    & (saved["imbalance_strategy"] == strategy)
                ]
                cv_rows = condition_rows.loc[
                    (condition_rows["split"] == "train_cv")
                    & (condition_rows["threshold_variant"] == "fixed")
                ]
                validation_fixed = condition_rows.loc[
                    (condition_rows["split"] == "validation")
                    & (condition_rows["threshold_variant"] == "fixed")
                ]
                validation_tuned = condition_rows.loc[
                    (condition_rows["split"] == "validation")
                    & (condition_rows["threshold_variant"] == "tuned")
                ]
                if len(cv_rows) != 5 or len(validation_fixed) != 1 or len(validation_tuned) != 1:
                    raise ValueError(
                        f"Incomplete saved E2 records for {model_key}/{imputation}/{strategy}."
                    )
                fixed = validation_fixed.iloc[0]
                tuned = validation_tuned.iloc[0]
                ci = intervals.get((str(fixed["run_id"]), "fixed"), {}).get(
                    "pr_auc", {}
                )
                ci_text = (
                    f"[{ci['lower']:.4f}, {ci['upper']:.4f}]"
                    if ci
                    else "unavailable"
                )
                summary_rows.append(
                    {
                        "model": model_key,
                        "imputation": imputation,
                        "imbalance_strategy": strategy,
                        "CV PR-AUC mean": float(cv_rows["pr_auc"].mean()),
                        "CV PR-AUC std": float(cv_rows["pr_auc"].std()),
                        "Validation PR-AUC @0.50": float(fixed["pr_auc"]),
                        "Validation PR-AUC 95% CI": ci_text,
                        "Tuned threshold": float(tuned["threshold"]),
                        "Tuned fail recall": float(tuned["fail_recall"]),
                        "Tuned precision": float(tuned["precision"]),
                        "Tuned F1": float(tuned["f1"]),
                        "Tuned MCC": float(tuned["mcc"]),
                        "Tuned FNR": float(tuned["fnr"]),
                        "Tuned TP/FP/TN/FN": (
                            f"{int(tuned['tp'])}/{int(tuned['fp'])}/"
                            f"{int(tuned['tn'])}/{int(tuned['fn'])}"
                        ),
                    }
                )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["CV PR-AUC mean", "Validation PR-AUC @0.50"],
        ascending=False,
    )
    print("\nE2 summary (computed from saved CSV/JSON):")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    winner = summary.iloc[0]
    print(
        "\nE2 winner by highest mean train-CV PR-AUC (validation PR-AUC as tiebreaker): "
        f"{winner['model']} / {winner['imputation']} / "
        f"{winner['imbalance_strategy']}; train-CV PR-AUC="
        f"{winner['CV PR-AUC mean']:.4f} ± {winner['CV PR-AUC std']:.4f}; "
        f"validation PR-AUC={winner['Validation PR-AUC @0.50']:.4f}."
    )
    return summary


def run_e2() -> None:
    config, features, labels, splits, _e1_ranking = pre_run_audit()
    timestamp = datetime.now(timezone.utc).isoformat()
    config_path = _save_run_config(config, timestamp)
    print(f"Saved E2 run configuration: {config_path}")

    train_rows = splits["train"]
    validation_rows = splits["validation"]
    X_train = features.iloc[train_rows]
    y_train = labels.iloc[train_rows]
    X_validation = features.iloc[validation_rows]
    y_validation = labels.iloc[validation_rows]
    seed = int(config["seeds"]["default_seed"])
    current_run_ids: set[str] = set()

    for imputation in IMPUTATION_METHODS:
        for strategy in IMBALANCE_STRATEGIES:
            for model_key in MODEL_KEYS:
                condition = _condition_config(config, model_key, imputation, strategy)
                params = dict(condition["models"][model_key].get("params", {}))
                print(
                    f"\nRunning E2: {model_key}, imputation={imputation}, "
                    f"imbalance={strategy}, seed={seed}"
                )
                records = run_experiment(
                    X_train,
                    y_train,
                    X_validation,
                    y_validation,
                    make_pipeline_factory(model_key, condition),
                    experiment="e2_imputation_imbalance",
                    model_name=model_key,
                    seed=seed,
                    preprocessing=condition["preprocessing"],
                    params=params,
                    threshold=float(config["threshold"]["default"]),
                    output_prefix="e2_imputation_imbalance",
                    validation_target_recall=float(
                        config["threshold"]["target_fail_recall"]
                    ),
                    run_metadata={
                        "imputation": imputation,
                        "imbalance_strategy": strategy,
                    },
                )
                current_run_ids.add(records[0]["run_id"])

    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    figures_dir = REPO_ROOT / config["paths"]["figures"]
    metrics_csv = metrics_dir / "e2_imputation_imbalance.csv"
    metrics_jsonl = metrics_dir / "e2_imputation_imbalance.jsonl"
    figure_path = _plot_saved_comparison(
        metrics_csv,
        current_run_ids,
        figures_dir,
    )
    print(f"Saved E2 comparison figure: {figure_path}")
    _print_saved_summary(metrics_csv, metrics_jsonl, current_run_ids)


if __name__ == "__main__":
    run_e2()
