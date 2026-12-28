"""Run E3 feature-selection comparisons on saved stratified train/validation rows."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import subprocess
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import REPO_ROOT, load_config, load_secom, load_split_indices
from src.features import (
    DropConstantFeatures,
    DropHighMissingness,
)
from src.train import CSV_COLUMNS, make_pipeline_factory, run_experiment


MODEL_KEY = "random_forest"
SELECTIONS = (
    ("none", None),
    ("mutual_information", 50),
    ("mutual_information", 100),
    ("l1", 50),
    ("l1", 100),
    ("rf_importance", 50),
    ("rf_importance", 100),
)
EXPERIMENT = "e3_feature_selection"
OUTPUT_PREFIX = "e3_feature_selection"


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _condition_config(
    config: dict[str, Any],
    method: str,
    k: int | None,
) -> dict[str, Any]:
    condition = deepcopy(config)
    condition["preprocessing"]["imputation"] = "median"
    condition["preprocessing"]["scaling"] = "standard"
    condition["preprocessing"]["smote"]["enabled"] = False
    condition["preprocessing"]["feature_selection"] = {
        "method": method,
        "k": k if k is not None else config["preprocessing"]["feature_selection"]["k"],
    }
    condition["models"][MODEL_KEY]["params"]["class_weight"] = "balanced"
    return condition


def _selection_label(method: str, k: int | None) -> str:
    return "all cleaned features" if method == "none" else f"{method} top {k}"


def _selection_rows(
    saved: pd.DataFrame,
    method: str,
    k: int | None,
) -> pd.DataFrame:
    rows = saved.loc[saved["selection_method"] == method]
    return rows.loc[rows["selection_k"].isna()] if k is None else rows.loc[
        rows["selection_k"] == k
    ]


def _validate_pipeline(
    pipeline: Any,
    method: str,
    k: int | None,
) -> None:
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Every E3 transformer and estimator must be in one imblearn Pipeline.")
    steps = pipeline.named_steps
    if (
        not isinstance(steps["high_missingness"], DropHighMissingness)
        or steps["high_missingness"].threshold != 0.50
        or not isinstance(steps["imputer"], SimpleImputer)
        or steps["imputer"].strategy != "median"
        or not isinstance(steps["constant_features"], DropConstantFeatures)
        or not isinstance(steps["scaler"], StandardScaler)
        or steps["smote"] != "passthrough"
        or not isinstance(steps["model"], RandomForestClassifier)
        or steps["model"].class_weight != "balanced"
    ):
        raise ValueError(f"Required E3 preprocessing is missing for {method}/{k}.")

    selector = steps["feature_selection"]
    if method == "none":
        if selector != "passthrough":
            raise ValueError("The no-selection baseline must pass through cleaned features.")
    elif method == "mutual_information":
        if not isinstance(selector, SelectKBest) or selector.k != k:
            raise ValueError(f"Mutual-information top-{k} selector is misconfigured.")
    elif method in {"l1", "rf_importance"}:
        if not isinstance(selector, SelectFromModel) or selector.max_features != k:
            raise ValueError(f"{method} top-{k} selector is misconfigured.")
        ranker = selector.estimator
        if method == "l1":
            if not isinstance(ranker, LogisticRegression):
                raise ValueError("L1 selection must use LogisticRegression.")
            ranker_params = ranker.get_params()
            if (
                ranker_params.get("alpha") != 1.0
                or ranker_params.get("l1_ratio") != 1.0
                or ranker_params.get("solver") != "saga"
                or ranker_params.get("max_iter") != 10000
                or "penalty" in ranker_params
            ):
                raise ValueError("L1 selector does not use the compatible sklearn API.")
        elif not isinstance(ranker, RandomForestClassifier):
            raise ValueError("RF-importance selection must use RandomForestClassifier.")
    else:
        raise ValueError(f"Unknown E3 selection method: {method}")


def pre_run_audit() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.Series,
    dict[str, list[int]],
    dict[str, float],
    dict[str, str],
]:
    """Validate E2 winner, saved splits, settings, and pipelines without fitting."""
    config = load_config()
    feature_path = REPO_ROOT / config["paths"]["features"]
    label_path = REPO_ROOT / config["paths"]["labels"]
    raw_hashes = {
        feature_path.name: _sha256(feature_path),
        label_path.name: _sha256(label_path),
    }
    features, labels = load_secom(config["paths"]["features"], config["paths"]["labels"])
    if features.shape != (1567, 590) or len(labels) != 1567:
        raise ValueError(f"Expected 1,567 rows and 590 sensors; got {features.shape}.")
    if set(labels.unique()) != {0, 1} or int((labels == 1).sum()) != 104:
        raise ValueError("Expected labels mapped to pass=0 and fail=1.")
    if not all(name.startswith("sensor_") for name in features.columns):
        raise ValueError("A label, timestamp, or other non-sensor column is in model features.")

    seed = int(config["seeds"]["default_seed"])
    if seed != 42 or int(config["training"]["cv_folds"]) != 5:
        raise ValueError("E3 requires seed 42 and five-fold stratified CV.")
    preprocessing = config["preprocessing"]
    if (
        float(preprocessing["high_missingness_threshold"]) != 0.50
        or preprocessing["high_missingness_comparison"] != ">"
        or preprocessing["imputation"] != "median"
        or preprocessing["scaling"] != "standard"
        or bool(preprocessing["smote"]["enabled"])
        or float(config["threshold"]["default"]) != 0.50
    ):
        raise ValueError("E3 base preprocessing or fixed threshold differs from the plan.")
    if config["models"][MODEL_KEY]["params"].get("class_weight") != "balanced":
        raise ValueError("E3 requires the E2 Random Forest class-weight setting.")

    splits = load_split_indices(config["paths"]["split_indices"], n_rows=len(labels))
    if (
        len(splits["train"]) != 1096
        or len(splits["validation"]) != 235
        or len(splits["test"]) != 236
    ):
        raise ValueError("Saved stratified split sizes do not match the audited split.")
    train_labels = labels.iloc[splits["train"]]
    validation_labels = labels.iloc[splits["validation"]]
    if min(train_labels.value_counts().values) < 5:
        raise ValueError("Saved training rows cannot support five stratified folds.")
    print(
        f"Saved stratified train: pass={(train_labels == 0).sum()}, "
        f"fail={(train_labels == 1).sum()}; validation: "
        f"pass={(validation_labels == 0).sum()}, fail={(validation_labels == 1).sum()}"
    )

    e2_path = REPO_ROOT / config["paths"]["metrics"] / "e2_imputation_imbalance.csv"
    e2 = pd.read_csv(e2_path)
    e2_cv = e2.loc[
        (e2["experiment"] == "e2_imputation_imbalance")
        & (e2["split"] == "train_cv")
        & (e2["threshold_variant"] == "fixed")
    ]
    e2_ranking = (
        e2_cv.groupby(["model", "imputation", "imbalance_strategy"])["pr_auc"]
        .mean()
        .sort_values(ascending=False)
    )
    if e2_ranking.empty:
        raise ValueError("Saved E2 training-CV results are missing.")
    winner = e2_ranking.index[0]
    expected_winner = (MODEL_KEY, "median", "class_weight")
    if winner != expected_winner:
        raise ValueError(
            f"Saved E2 CV winner is {winner}, not the requested {expected_winner}."
        )
    e2_cv_winner = float(e2_ranking.iloc[0])
    print(
        f"Verified saved E2 CV winner: {winner}; mean train-CV PR-AUC="
        f"{e2_cv_winner:.4f}."
    )

    for method, k in SELECTIONS:
        condition = _condition_config(config, method, k)
        pipeline = make_pipeline_factory(MODEL_KEY, condition)(seed)
        _validate_pipeline(pipeline, method, k)

    output_path = REPO_ROOT / config["paths"]["metrics"] / f"{OUTPUT_PREFIX}.csv"
    if output_path.exists() and output_path.stat().st_size:
        with output_path.open("r", newline="", encoding="utf-8") as stream:
            existing_columns = set(next(csv.reader(stream)))
        required = set(CSV_COLUMNS) | {
            "selection_method",
            "selection_k",
            "features_kept",
            "model_size_bytes",
        }
        if not required.issubset(existing_columns):
            raise ValueError(
                "Existing E3 CSV schema is incompatible; refusing malformed append."
            )

    print(
        "PRE-RUN AUDIT PASS: saved stratified indices and E2 CV winner verified; "
        "only train/validation data will be modeled; seed-42 five-fold CV; "
        "all seven feature-selection pipelines use in-pipeline train-fold fitting; "
        "no test rows are used."
    )
    return config, features, labels, splits, {"e2_cv_winner": e2_cv_winner}, raw_hashes


def _fit_metadata(fitted_pipeline: Any) -> dict[str, Any]:
    selector = fitted_pipeline.named_steps["feature_selection"]
    if selector == "passthrough":
        kept = int(fitted_pipeline.named_steps["constant_features"].keep_mask_.sum())
    else:
        kept = int(np.asarray(selector.get_support(), dtype=bool).sum())
    estimator_size = len(
        pickle.dumps(
            fitted_pipeline.named_steps["model"],
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    )
    return {
        "features_kept": kept,
        "model_size_bytes": estimator_size,
    }


def _save_run_config(
    config: dict[str, Any],
    timestamp: str,
    e2_cv_winner: dict[str, float],
    raw_hashes: dict[str, str],
) -> Path:
    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "experiment": "E3 - Feature Selection",
        "created_at": timestamp,
        "git_commit": _git_commit(),
        "seed": config["seeds"]["default_seed"],
        "cv_folds": config["training"]["cv_folds"],
        "fixed_threshold": config["threshold"]["default"],
        "model": MODEL_KEY,
        "model_params": config["models"][MODEL_KEY]["params"],
        "imputation": "median",
        "imbalance_strategy": "class_weight",
        "high_missingness_threshold": config["preprocessing"]["high_missingness_threshold"],
        "selections": [
            {"method": method, "k": k} for method, k in SELECTIONS
        ],
        "l1_selector_params": {
            "alpha": 1.0,
            "l1_ratio": 1.0,
            "solver": "saga",
            "max_iter": 10000,
        },
        "e2_cv_winner_mean_pr_auc": e2_cv_winner["e2_cv_winner"],
        "saved_stratified_indices": config["paths"]["split_indices"],
        "modeling_splits": ["train", "validation"],
        "test_rows_used_for_modeling": False,
        "model_size_definition": (
            "Serialized fitted Random Forest estimator bytes; excludes preprocessing "
            "and selector objects."
        ),
        "raw_data_sha256": raw_hashes,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = metrics_dir / f"e3_config_seed42_{stamp}_{uuid.uuid4().hex[:8]}.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return destination


def _plot_saved_comparison(
    metrics_csv: Path,
    current_run_ids: set[str],
    figures_dir: Path,
) -> Path:
    """Plot saved train-CV and validation PR-AUC rows for this E3 run."""
    saved = pd.read_csv(metrics_csv)
    saved = saved.loc[saved["run_id"].isin(current_run_ids)]
    labels: list[str] = []
    cv_means: list[float] = []
    cv_stds: list[float] = []
    validation_scores: list[float] = []
    for method, k in SELECTIONS:
        condition = _selection_rows(saved, method, k)
        cv = condition.loc[
            (condition["split"] == "train_cv")
            & (condition["threshold_variant"] == "fixed")
        ]
        validation = condition.loc[
            (condition["split"] == "validation")
            & (condition["threshold_variant"] == "fixed")
        ]
        if len(cv) != 5 or len(validation) != 1:
            raise ValueError(f"Saved E3 rows are incomplete for {method}/{k}.")
        labels.append(_selection_label(method, k))
        cv_means.append(float(cv["pr_auc"].mean()))
        cv_stds.append(float(cv["pr_auc"].std()))
        validation_scores.append(float(validation.iloc[0]["pr_auc"]))

    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.errorbar(
        cv_means,
        positions - 0.10,
        xerr=cv_stds,
        fmt="o",
        capsize=3,
        label="Train CV mean ± std",
        color="#4C78A8",
    )
    axis.scatter(
        validation_scores,
        positions + 0.10,
        marker="D",
        label="Validation PR-AUC",
        color="#E45756",
    )
    axis.set_yticks(positions, labels)
    axis.set_xlabel("PR-AUC (fail is the positive class)")
    axis.set_title("E3: feature selection | seed 42 | 5-fold train CV + validation")
    axis.grid(axis="x", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    output = figures_dir / "e3_feature_selection_comparison.png"
    if output.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = figures_dir / f"e3_feature_selection_comparison_{stamp}.png"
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
    validation_intervals = {
        record["run_id"]: record.get("bootstrap_95", {}).get("pr_auc")
        for record in json_records
        if record.get("run_id") in current_run_ids
        and record.get("split") == "validation"
        and record.get("threshold_variant") == "fixed"
    }

    rows: list[dict[str, Any]] = []
    for method, k in SELECTIONS:
        condition = _selection_rows(saved, method, k)
        cv = condition.loc[
            (condition["split"] == "train_cv")
            & (condition["threshold_variant"] == "fixed")
        ]
        validation = condition.loc[
            (condition["split"] == "validation")
            & (condition["threshold_variant"] == "fixed")
        ]
        if len(cv) != 5 or len(validation) != 1:
            raise ValueError(f"Saved E3 rows are incomplete for {method}/{k}.")
        val = validation.iloc[0]
        interval = validation_intervals.get(str(val["run_id"]))
        ci_text = (
            f"[{interval['lower']:.4f}, {interval['upper']:.4f}]"
            if interval
            else "unavailable"
        )
        rows.append(
            {
                "method": _selection_label(method, k),
                "features kept (CV mean ± std; val)": (
                    f"{cv['features_kept'].mean():.1f} ± "
                    f"{cv['features_kept'].std():.1f}; "
                    f"{int(val['features_kept'])}"
                ),
                "CV PR-AUC mean": float(cv["pr_auc"].mean()),
                "CV PR-AUC std": float(cv["pr_auc"].std()),
                "Validation PR-AUC": float(val["pr_auc"]),
                "Validation PR-AUC 95% CI": ci_text,
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        ["CV PR-AUC mean", "Validation PR-AUC"],
        ascending=False,
    )
    print("\nE3 summary (computed from saved CSV/JSON):")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    winner = summary.iloc[0]
    print(
        "\nE3 CV winner: "
        f"{winner['method']}; CV PR-AUC="
        f"{winner['CV PR-AUC mean']:.4f} ± {winner['CV PR-AUC std']:.4f}; "
        f"validation PR-AUC={winner['Validation PR-AUC']:.4f}."
    )
    return summary


def run_e3() -> None:
    config, features, labels, splits, e2_cv_winner, raw_hashes = pre_run_audit()
    timestamp = datetime.now(timezone.utc).isoformat()
    config_path = _save_run_config(config, timestamp, e2_cv_winner, raw_hashes)
    print(f"Saved E3 run configuration: {config_path}")

    train_rows = splits["train"]
    validation_rows = splits["validation"]
    X_train = features.iloc[train_rows]
    y_train = labels.iloc[train_rows]
    X_validation = features.iloc[validation_rows]
    y_validation = labels.iloc[validation_rows]
    seed = int(config["seeds"]["default_seed"])
    current_run_ids: set[str] = set()

    for method, k in SELECTIONS:
        condition = _condition_config(config, method, k)
        params = dict(condition["models"][MODEL_KEY]["params"])
        print(f"\nRunning E3: {_selection_label(method, k)}, seed={seed}")
        records = run_experiment(
            X_train,
            y_train,
            X_validation,
            y_validation,
            make_pipeline_factory(MODEL_KEY, condition),
            experiment=EXPERIMENT,
            model_name=MODEL_KEY,
            seed=seed,
            preprocessing=condition["preprocessing"],
            params=params,
            threshold=float(config["threshold"]["default"]),
            output_prefix=OUTPUT_PREFIX,
            run_metadata={
                "imputation": "median",
                "imbalance_strategy": "class_weight",
                "selection_method": method,
                "selection_k": k,
            },
            fit_metadata_factory=_fit_metadata,
        )
        current_run_ids.add(records[0]["run_id"])

    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    figures_dir = REPO_ROOT / config["paths"]["figures"]
    metrics_csv = metrics_dir / f"{OUTPUT_PREFIX}.csv"
    metrics_jsonl = metrics_dir / f"{OUTPUT_PREFIX}.jsonl"
    figure_path = _plot_saved_comparison(
        metrics_csv,
        current_run_ids,
        figures_dir,
    )
    print(f"Saved E3 comparison figure: {figure_path}")
    _print_saved_summary(metrics_csv, metrics_jsonl, current_run_ids)


if __name__ == "__main__":
    run_e3()
