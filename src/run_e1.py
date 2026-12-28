"""Run E1 only: baseline models on saved splits, with train-only CV."""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.data import (
    REPO_ROOT,
    load_config,
    load_secom,
    load_split_indices,
    load_timestamps,
    make_chronological_split_indices,
)
from src.evaluate import plot_pr_curves
from src.features import DropConstantFeatures, DropHighMissingness
from src.train import make_pipeline_factory, run_experiment


MODEL_KEYS = (
    "dummy",
    "logistic_regression",
    "random_forest",
    "lightgbm",
    "svm_linear",
    "svm_rbf",
    "mlp",
)


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _class_counts(y: pd.Series) -> tuple[int, int]:
    counts = y.value_counts()
    return int(counts.get(0, 0)), int(counts.get(1, 0))


def pre_run_audit() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.Series,
    dict[str, dict[str, list[int]]],
]:
    """Validate saved data/splits and every configured E1 pipeline before fitting."""
    config = load_config()
    features, labels = load_secom(config["paths"]["features"], config["paths"]["labels"])
    if features.shape != (1567, 590) or len(labels) != 1567:
        raise ValueError(
            f"Expected 1,567 rows and 590 sensors; got {features.shape}."
        )
    if set(labels.unique()) != {0, 1} or int((labels == 1).sum()) != 104:
        raise ValueError("Expected labels mapped to pass=0 and fail=1 (104 fails).")
    if not all(name.startswith("sensor_") for name in features.columns):
        raise ValueError("Model features contain a non-sensor column.")
    if config["seeds"]["default_seed"] != 42:
        raise ValueError("E1 requires the configured default seed 42.")
    if config["training"]["cv_folds"] != 5:
        raise ValueError("E1 requires five-fold stratified CV.")
    if config["threshold"]["default"] != 0.50:
        raise ValueError("E1 requires the fixed default threshold 0.50.")

    preprocessing = config["preprocessing"]
    if (
        preprocessing["high_missingness_threshold"] != 0.50
        or preprocessing["imputation"] != "median"
        or preprocessing["scaling"] != "standard"
        or preprocessing["feature_selection"]["method"] != "none"
        or preprocessing["smote"]["enabled"]
    ):
        raise ValueError("E1 base preprocessing settings do not match the experiment plan.")

    stratified = load_split_indices(
        config["paths"]["split_indices"],
        n_rows=len(labels),
    )
    timestamps = load_timestamps(
        config["paths"]["labels"],
        expected_rows=len(features),
    )
    chronological = load_split_indices(
        config["paths"]["chronological_split_indices"],
        n_rows=len(labels),
    )
    expected_chronological = make_chronological_split_indices(
        timestamps,
        train_fraction=config["split"]["train"],
        validation_fraction=config["split"]["validation"],
        test_fraction=config["split"]["test"],
    )
    if chronological != expected_chronological:
        raise ValueError("Saved chronological split does not match day-first timestamps.")
    splits = {
        "e1_stratified": stratified,
        "e1_chronological": chronological,
    }

    expected_sizes = {"train": 1096, "validation": 235, "test": 236}
    for split_name, row_indices in splits.items():
        if {name: len(rows) for name, rows in row_indices.items()} != expected_sizes:
            raise ValueError(f"{split_name} indices do not match the 70/15/15 split.")
        training_labels = labels.iloc[row_indices["train"]]
        validation_labels = labels.iloc[row_indices["validation"]]
        if min(_class_counts(training_labels)) < config["training"]["cv_folds"]:
            raise ValueError(f"{split_name} training rows cannot support five folds.")
        train_pass, train_fail = _class_counts(training_labels)
        val_pass, val_fail = _class_counts(validation_labels)
        print(
            f"{split_name} train: pass={train_pass}, fail={train_fail}; "
            f"validation: pass={val_pass}, fail={val_fail}"
        )

    seed = int(config["seeds"]["default_seed"])
    for model_key in MODEL_KEYS:
        pipeline = make_pipeline_factory(model_key, config)(seed)
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"{model_key} is not inside one imblearn Pipeline.")
        steps = pipeline.named_steps
        if (
            not isinstance(steps["high_missingness"], DropHighMissingness)
            or steps["high_missingness"].threshold != 0.50
            or not isinstance(steps["imputer"], SimpleImputer)
            or steps["imputer"].strategy != "median"
            or not isinstance(steps["constant_features"], DropConstantFeatures)
            or not isinstance(steps["scaler"], StandardScaler)
        ):
            raise ValueError(f"{model_key} pipeline is missing required base preprocessing.")
    logistic = make_pipeline_factory("logistic_regression", config)(seed).named_steps["model"]
    if logistic.get_params()["l1_ratio"] != 0.0 or logistic.get_params()["alpha"] != 1.0:
        raise ValueError("Logistic Regression must use L2 regularization (l1_ratio=0).")

    print(
        "PRE-RUN AUDIT PASS: saved splits reused; timestamps excluded from features; "
        "features/labels validated; all E1 pipelines instantiate with train-fold "
        "preprocessing; seed=42; five stratified folds; threshold fixed at 0.50."
    )
    return config, features, labels, splits


def _save_run_config(config: dict[str, Any], timestamp: str) -> Path:
    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "experiment": "E1 - Split and Baselines",
        "created_at": timestamp,
        "git_commit": _git_commit(),
        "seed": config["seeds"]["default_seed"],
        "cv_folds": config["training"]["cv_folds"],
        "threshold": config["threshold"]["default"],
        "models": {key: config["models"][key] for key in MODEL_KEYS},
        "preprocessing": config["preprocessing"],
        "split": config["split"],
        "saved_indices": {
            "stratified": config["paths"]["split_indices"],
            "chronological": config["paths"]["chronological_split_indices"],
        },
        "test_rows_used_for_modeling": False,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = metrics_dir / f"e1_config_seed42_{stamp}_{uuid.uuid4().hex[:8]}.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return destination


def _model_params(config: dict[str, Any], model_key: str) -> dict[str, Any]:
    model_config = config["models"][model_key]
    params = dict(model_config.get("params", {}))
    if model_key == "dummy":
        params["strategy"] = model_config.get("strategy", "most_frequent")
    return params


def _print_saved_summary(
    metrics_csv: Path,
    metrics_jsonl: Path,
    current_run_ids: set[str],
) -> None:
    saved_csv = pd.read_csv(metrics_csv)
    current_rows = saved_csv.loc[saved_csv["run_id"].isin(current_run_ids)]
    json_records = [
        json.loads(line)
        for line in metrics_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ci_by_run = {
        record["run_id"]: record.get("bootstrap_95", {})
        for record in json_records
        if record["run_id"] in current_run_ids and record["split"] == "validation"
    }
    rows: list[dict[str, Any]] = []
    for experiment in ("e1_stratified", "e1_chronological"):
        for model in MODEL_KEYS:
            selected = current_rows.loc[
                (current_rows["experiment"] == experiment)
                & (current_rows["model"] == model)
            ]
            cv_rows = selected.loc[selected["split"] == "train_cv"]
            validation_rows = selected.loc[selected["split"] == "validation"]
            if len(cv_rows) != 5 or len(validation_rows) != 1:
                raise ValueError(
                    f"Incomplete saved E1 results for {experiment}/{model}: "
                    f"{len(cv_rows)} CV rows, {len(validation_rows)} validation rows."
                )
            validation = validation_rows.iloc[0]
            ci = ci_by_run.get(str(validation["run_id"]), {}).get("pr_auc", {})
            ci_text = (
                f"[{ci['lower']:.4f}, {ci['upper']:.4f}]"
                if ci
                else "unavailable"
            )
            rows.append(
                {
                    "split": experiment.removeprefix("e1_"),
                    "model": model,
                    "CV PR-AUC mean": float(cv_rows["pr_auc"].mean()),
                    "CV PR-AUC std": float(cv_rows["pr_auc"].std()),
                    "Validation PR-AUC": float(validation["pr_auc"]),
                    "Validation PR-AUC 95% CI": ci_text,
                    "Validation fail recall": float(validation["fail_recall"]),
                    "Validation precision": float(validation["precision"]),
                    "Validation F1": float(validation["f1"]),
                    "Validation MCC": float(validation["mcc"]),
                }
            )
    summary = pd.DataFrame(rows)
    print("\nE1 summary (read from saved CSV/JSON):")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def run_e1() -> None:
    config, features, labels, splits = pre_run_audit()
    started_at = datetime.now(timezone.utc).isoformat()
    config_path = _save_run_config(config, started_at)
    print(f"Saved E1 run configuration: {config_path}")

    seed = int(config["seeds"]["default_seed"])
    preprocessing = config["preprocessing"]
    current_run_ids: set[str] = set()
    for experiment, row_indices in splits.items():
        train_rows = row_indices["train"]
        validation_rows = row_indices["validation"]
        X_train = features.iloc[train_rows]
        y_train = labels.iloc[train_rows]
        X_validation = features.iloc[validation_rows]
        y_validation = labels.iloc[validation_rows]
        for model_key in MODEL_KEYS:
            print(f"\nRunning {experiment}: {model_key}, seed={seed}")
            records = run_experiment(
                X_train,
                y_train,
                X_validation,
                y_validation,
                make_pipeline_factory(model_key, config),
                experiment=experiment,
                model_name=model_key,
                seed=seed,
                preprocessing=preprocessing,
                params=_model_params(config, model_key),
                threshold=float(config["threshold"]["default"]),
                output_prefix="e1_models",
            )
            current_run_ids.add(records[0]["run_id"])

    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    figures_dir = REPO_ROOT / config["paths"]["figures"]
    metrics_jsonl = metrics_dir / "e1_models.jsonl"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for experiment in splits:
        base_name = f"{experiment}_pr_curves.png"
        output_name = base_name
        if (figures_dir / output_name).exists():
            output_name = f"{experiment}_pr_curves_{stamp}.png"
        figure_path = plot_pr_curves(
            metrics_jsonl,
            experiment,
            figures_dir=config["paths"]["figures"],
            output_name=output_name,
        )
        print(f"Saved PR curves: {figure_path}")

    _print_saved_summary(
        metrics_dir / "e1_models.csv",
        metrics_jsonl,
        current_run_ids,
    )


if __name__ == "__main__":
    run_e1()
