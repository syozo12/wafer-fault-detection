"""Run E5 TreeSHAP stability on held-out training folds and validation rows."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.pipeline import Pipeline
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data import REPO_ROOT, load_config, load_secom, load_split_indices
from src.evaluate import bootstrap_confidence_intervals
from src.features import DropConstantFeatures, DropHighMissingness
from src.train import (
    calculate_metrics,
    make_pipeline_factory,
    set_estimator_seed,
    set_global_seed,
    _positive_scores,
)


EXPERIMENT = "e5_shap_stability"
MODEL_KEY = "random_forest"
SELECTION_METHOD = "l1"
SELECTION_K = 50
FOLDS_PER_SEED = 3
OUTPUT_PREFIX = "e5_shap_stability"
TOP_K = 10
NEAR_THRESHOLD_MARGIN = 0.05
DISAGREEMENT_STD_THRESHOLD = 0.10
CSV_COLUMNS = [
    "record_type",
    "run_id",
    "date",
    "git_commit",
    "experiment",
    "model",
    "seed",
    "fold",
    "split",
    "preprocessing",
    "params",
    "threshold",
    "pr_auc",
    "fail_recall",
    "precision",
    "f1",
    "mcc",
    "fnr",
    "tp",
    "fp",
    "tn",
    "fn",
    "fit_time",
    "inference_time",
    "explanation_time",
    "feature",
    "mean_abs_shap",
    "importance_rank",
    "top10",
    "top10_appearance_count",
    "top10_appearance_frequency",
    "top10_jaccard_mean",
    "top10_jaccard_std",
    "spearman_rank_corr_mean",
    "spearman_rank_corr_std",
    "stability_pair_count",
    "wafer_row_index",
    "mean_score",
    "score_std",
    "uncertain_reason",
]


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


def _latest_snapshot(metrics_dir: Path, pattern: str) -> dict[str, Any]:
    snapshots = sorted(metrics_dir.glob(pattern))
    if not snapshots:
        raise FileNotFoundError(f"No saved configuration matching {pattern}.")
    snapshot_path = max(snapshots, key=lambda path: path.name)
    return json.loads(snapshot_path.read_text(encoding="utf-8"))


def _configure_winner(config: dict[str, Any]) -> dict[str, Any]:
    condition = json.loads(json.dumps(config))
    condition["preprocessing"].update(
        {
            "imputation": "median",
            "scaling": "standard",
            "feature_selection": {"method": SELECTION_METHOD, "k": SELECTION_K},
        }
    )
    condition["preprocessing"]["smote"]["enabled"] = False
    condition["models"][MODEL_KEY]["params"]["class_weight"] = "balanced"
    return condition


def pre_run_audit() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.Series,
    dict[str, list[int]],
    dict[str, Any],
    dict[str, str],
]:
    """Verify E3/E4 choices, row splits, SHAP availability, and pipeline without fitting."""
    config = load_config()
    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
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

    seeds = [int(seed) for seed in config["seeds"]["stability_seeds"]]
    if seeds != [0, 1, 42]:
        raise ValueError("E5 must begin with configured stability seeds 0, 1, and 42.")
    if int(config["training"]["cv_folds"]) != 5:
        raise ValueError("E5 held-out rows must use the configured five-fold stratification.")

    splits = load_split_indices(config["paths"]["split_indices"], n_rows=len(labels))
    if (
        len(splits["train"]) != 1096
        or len(splits["validation"]) != 235
        or len(splits["test"]) != 236
    ):
        raise ValueError("Saved stratified split sizes do not match the audited split.")
    train_labels = labels.iloc[splits["train"]]
    validation_labels = labels.iloc[splits["validation"]]
    print(
        f"Saved stratified train: pass={(train_labels == 0).sum()}, "
        f"fail={(train_labels == 1).sum()}; validation: "
        f"pass={(validation_labels == 0).sum()}, fail={(validation_labels == 1).sum()}"
    )

    e3_snapshot = _latest_snapshot(metrics_dir, "e3_config_seed42_*.json")
    expected_l1 = {
        "alpha": 1.0,
        "l1_ratio": 1.0,
        "solver": "saga",
        "max_iter": 10000,
    }
    if (
        e3_snapshot.get("model") != MODEL_KEY
        or e3_snapshot.get("imputation") != "median"
        or e3_snapshot.get("imbalance_strategy") != "class_weight"
        or e3_snapshot.get("l1_selector_params") != expected_l1
    ):
        raise ValueError("Latest E3 configuration is not the requested winner pipeline.")
    e3_results = pd.read_csv(metrics_dir / "e3_feature_selection.csv")
    e3_rows = e3_results.loc[
        pd.to_datetime(e3_results["date"], utc=True)
        >= pd.Timestamp(e3_snapshot["created_at"])
    ]
    e3_cv = e3_rows.loc[
        (e3_rows["split"] == "train_cv")
        & (e3_rows["selection_method"] == SELECTION_METHOD)
        & (e3_rows["selection_k"] == SELECTION_K)
    ]
    if len(e3_cv) != 5:
        raise ValueError("Latest E3 L1 top-50 CV run is missing or incomplete.")
    e3_rankings = (
        e3_rows.loc[
            (e3_rows["split"] == "train_cv")
            & (e3_rows["threshold_variant"] == "fixed")
        ]
        .groupby(["selection_method", "selection_k"])["pr_auc"]
        .mean()
        .sort_values(ascending=False)
    )
    if e3_rankings.empty or e3_rankings.index[0] != (SELECTION_METHOD, SELECTION_K):
        raise ValueError("Latest E3 CV winner is not L1 top 50.")

    e4_selection = _latest_snapshot(
        metrics_dir,
        "e4_threshold_selection_seed42_*.json",
    )
    if (
        e4_selection.get("threshold_selection_source") != "validation only"
        or e4_selection.get("test_rows_used") is not False
        or not e4_selection.get("target_reachable")
        or e4_selection.get("recommended_threshold") is None
    ):
        raise ValueError("Saved E4 validation-selected threshold is unavailable.")
    threshold = float(e4_selection["recommended_threshold"])

    condition = _configure_winner(config)
    pipeline = make_pipeline_factory(MODEL_KEY, condition)(42)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("E5 preprocessing and estimator must use one imblearn Pipeline.")
    steps = pipeline.named_steps
    selector = steps["feature_selection"]
    if (
        not isinstance(steps["high_missingness"], DropHighMissingness)
        or steps["high_missingness"].threshold != 0.50
        or not isinstance(steps["imputer"], SimpleImputer)
        or steps["imputer"].strategy != "median"
        or not isinstance(steps["constant_features"], DropConstantFeatures)
        or not isinstance(steps["scaler"], StandardScaler)
        or not isinstance(selector, SelectFromModel)
        or selector.max_features != SELECTION_K
        or steps["smote"] != "passthrough"
        or not isinstance(steps["model"], RandomForestClassifier)
        or steps["model"].class_weight != "balanced"
    ):
        raise ValueError("E5 pipeline differs from the saved E3 winner.")
    ranker = selector.estimator
    if not isinstance(ranker, LogisticRegression):
        raise ValueError("E5 feature selector must be the E3 L1 Logistic Regression.")
    ranker_params = ranker.get_params()
    if (
        ranker_params.get("alpha") != 1.0
        or ranker_params.get("l1_ratio") != 1.0
        or ranker_params.get("solver") != "saga"
        or ranker_params.get("max_iter") != 10000
    ):
        raise ValueError("E5 L1 selector settings differ from the saved E3 winner.")

    output_path = metrics_dir / f"{OUTPUT_PREFIX}.csv"
    if output_path.exists() and output_path.stat().st_size:
        with output_path.open("r", newline="", encoding="utf-8") as stream:
            existing_columns = set(next(csv.reader(stream)))
        if not set(CSV_COLUMNS).issubset(existing_columns):
            raise ValueError("Existing E5 CSV schema is incompatible; refusing append.")
    print(
        f"Verified saved E3 CV winner: {SELECTION_METHOD} top {SELECTION_K}; "
        f"saved E4 threshold={threshold:.4f}."
    )
    print(
        "PRE-RUN AUDIT PASS: saved stratified indices and E3/E4 choices verified; "
        "only train-fold held-out and validation rows will be explained; "
        "seeds 0/1/42 with the first three of five stratified folds; "
        "test rows are excluded."
    )
    return (
        config,
        features,
        labels,
        splits,
        {
            "condition": condition,
            "seeds": seeds,
            "threshold": threshold,
            "e3_cv_winner_mean_pr_auc": float(e3_cv["pr_auc"].mean()),
            "shap_version": shap.__version__,
        },
        raw_hashes,
    )


def _selected_feature_names(model: Any, input_names: list[str]) -> np.ndarray:
    after_missingness = np.asarray(input_names, dtype=object)[
        model.named_steps["high_missingness"].keep_mask_
    ]
    after_constants = after_missingness[
        model.named_steps["constant_features"].keep_mask_
    ]
    selected = model.named_steps["feature_selection"].get_support()
    names = after_constants[selected]
    if len(names) != model.named_steps["model"].n_features_in_:
        raise ValueError("Selected sensor names do not match transformed feature width.")
    return names


def _positive_class_shap_values(explainer: Any, transformed: np.ndarray) -> np.ndarray:
    values = explainer.shap_values(transformed, check_additivity=False)
    if isinstance(values, list):
        if len(values) != 2:
            raise ValueError("Expected two-class SHAP values for fail-positive output.")
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        if values.shape[-1] != 2:
            raise ValueError(f"Unexpected SHAP output shape: {values.shape}.")
        values = values[:, :, 1]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}.")
    return values


def _metrics_row(
    *,
    y_true: Any,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    metrics = calculate_metrics(y_true, scores, threshold)
    return {
        "pr_auc": metrics["pr_auc"],
        "fail_recall": metrics["recall"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "mcc": metrics["mcc"],
        "fnr": metrics["fnr"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "tn": metrics["tn"],
        "fn": metrics["fn"],
    }


def _common_record(
    *,
    record_type: str,
    run_id: str,
    timestamp: str,
    commit: str,
    seed: int | str,
    fold: int | str,
    split: str,
    preprocessing: dict[str, Any],
    params: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    return {
        "record_type": record_type,
        "run_id": run_id,
        "date": timestamp,
        "git_commit": commit,
        "experiment": EXPERIMENT,
        "model": MODEL_KEY,
        "seed": seed,
        "fold": fold,
        "split": split,
        "preprocessing": json.dumps(preprocessing, sort_keys=True),
        "params": json.dumps(params, sort_keys=True),
        "threshold": threshold,
    }


def _append_outputs(
    records: list[dict[str, Any]],
    json_records: list[dict[str, Any]],
    metrics_dir: Path,
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / f"{OUTPUT_PREFIX}.csv"
    jsonl_path = metrics_dir / f"{OUTPUT_PREFIX}.jsonl"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    fieldnames = CSV_COLUMNS
    if not write_header:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            fieldnames = next(csv.reader(stream))
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(records)
    with jsonl_path.open("a", encoding="utf-8") as stream:
        for record in json_records:
            json.dump(record, stream, allow_nan=False)
            stream.write("\n")


def _save_run_config(
    config: dict[str, Any],
    details: dict[str, Any],
    raw_hashes: dict[str, str],
    run_id: str,
    timestamp: str,
) -> Path:
    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "experiment": "E5 - SHAP Stability",
        "run_id": run_id,
        "created_at": timestamp,
        "git_commit": _git_commit(),
        "model": MODEL_KEY,
        "model_params": details["condition"]["models"][MODEL_KEY]["params"],
        "preprocessing": details["condition"]["preprocessing"],
        "l1_selector_params": {
            "alpha": 1.0,
            "l1_ratio": 1.0,
            "solver": "saga",
            "max_iter": 10000,
        },
        "seeds": details["seeds"],
        "cv_splits_per_seed": int(config["training"]["cv_folds"]),
        "explained_folds_per_seed": FOLDS_PER_SEED,
        "fold_selection": "first three held-out folds per configured five-fold split",
        "threshold_for_metrics_only": details["threshold"],
        "threshold_source": "saved validation-only E4 selection",
        "top_k": TOP_K,
        "near_threshold_margin": NEAR_THRESHOLD_MARGIN,
        "disagreement_std_threshold": DISAGREEMENT_STD_THRESHOLD,
        "shap_version": details["shap_version"],
        "saved_stratified_indices": config["paths"]["split_indices"],
        "explained_splits": ["train_holdout", "validation"],
        "test_rows_used": False,
        "raw_data_sha256": raw_hashes,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = metrics_dir / f"e5_config_seed42_{stamp}_{uuid.uuid4().hex[:8]}.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return destination


def _compute_stability(
    importance_by_run: dict[str, dict[int, dict[int, np.ndarray]]],
    feature_names: list[str],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    aggregate_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    name_array = np.asarray(feature_names, dtype=object)

    for split, by_seed in importance_by_run.items():
        seed_vectors = {
            seed: np.mean(np.stack(list(by_seed[seed].values())), axis=0)
            for seed in seeds
        }
        seed_top_sets: dict[int, set[int]] = {}
        for seed, vector in seed_vectors.items():
            top_indices = np.argsort(-vector, kind="stable")[:TOP_K]
            seed_top_sets[seed] = set(int(index) for index in top_indices)

        jaccards = [
            len(seed_top_sets[left] & seed_top_sets[right])
            / len(seed_top_sets[left] | seed_top_sets[right])
            for left, right in combinations(seeds, 2)
            if seed_top_sets[left] | seed_top_sets[right]
        ]
        correlations = [
            float(spearmanr(seed_vectors[left], seed_vectors[right]).statistic)
            for left, right in combinations(seeds, 2)
        ]
        correlations = [value for value in correlations if np.isfinite(value)]
        aggregate_mean = np.mean(np.stack(list(seed_vectors.values())), axis=0)
        order = np.argsort(-aggregate_mean, kind="stable")
        ranks = np.empty(len(feature_names), dtype=int)
        ranks[order] = np.arange(1, len(feature_names) + 1)
        appearance_count = np.zeros(len(feature_names), dtype=int)
        for top_set in seed_top_sets.values():
            appearance_count[list(top_set)] += 1

        summaries[split] = {
            "top10_jaccard_mean": float(np.mean(jaccards)) if jaccards else 1.0,
            "top10_jaccard_std": float(np.std(jaccards, ddof=1)) if len(jaccards) > 1 else 0.0,
            "spearman_rank_corr_mean": (
                float(np.mean(correlations)) if correlations else 1.0
            ),
            "spearman_rank_corr_std": (
                float(np.std(correlations, ddof=1)) if len(correlations) > 1 else 0.0
            ),
            "stability_pair_count": len(jaccards),
            "seed_top10": {
                str(seed): [str(name_array[index]) for index in sorted(
                    seed_top_sets[seed],
                    key=lambda index: -seed_vectors[seed][index],
                )]
                for seed in seeds
            },
        }
        for index, name in enumerate(name_array):
            aggregate_rows.append(
                {
                    "split": split,
                    "feature": str(name),
                    "mean_abs_shap": float(aggregate_mean[index]),
                    "importance_rank": int(ranks[index]),
                    "top10_appearance_count": int(appearance_count[index]),
                    "top10_appearance_frequency": float(appearance_count[index] / len(seeds)),
                }
            )
        stability_rows.append({"split": split, **summaries[split]})
    return aggregate_rows, stability_rows, summaries


def _save_figures(
    metrics_csv: Path,
    run_id: str,
    figures_dir: Path,
) -> list[Path]:
    saved = pd.read_csv(metrics_csv)
    current = saved.loc[saved["run_id"] == run_id]
    aggregate = current.loc[current["record_type"] == "aggregate_importance"]
    stability = current.loc[current["record_type"] == "stability"]
    validation_top = aggregate.loc[aggregate["split"] == "validation"].nsmallest(
        15,
        "importance_rank",
    )
    if validation_top.empty or stability.empty:
        raise ValueError("Saved E5 CSV is missing aggregate importance or stability rows.")

    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.barh(
        validation_top["feature"][::-1],
        validation_top["mean_abs_shap"][::-1],
        color="#4C78A8",
    )
    axis.set(
        xlabel="Mean absolute SHAP value",
        ylabel="Sensor",
        title="E5: validation global SHAP importance (saved CSV, top 15)",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    summary_path = figures_dir / "e5_shap_summary_bar.png"
    if summary_path.exists():
        summary_path = figures_dir / (
            f"e5_shap_summary_bar_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.png"
        )
    figure.savefig(summary_path, dpi=160)
    plt.close(figure)
    paths.append(summary_path)

    figure, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].barh(
        validation_top["feature"][::-1],
        validation_top["top10_appearance_frequency"][::-1],
        color="#F58518",
    )
    axes[0].set(
        xlabel="Fraction of seed-level top-10 lists",
        ylabel="Sensor",
        title="Validation top-10 appearance frequency",
        xlim=(0, 1),
    )
    axes[0].grid(axis="x", alpha=0.25)
    stability_plot = stability.set_index("split")
    positions = np.arange(len(stability_plot))
    axes[1].bar(
        positions - 0.18,
        stability_plot["top10_jaccard_mean"],
        width=0.36,
        label="Top-10 Jaccard",
        color="#54A24B",
    )
    axes[1].bar(
        positions + 0.18,
        stability_plot["spearman_rank_corr_mean"],
        width=0.36,
        label="Spearman rank correlation",
        color="#B279A2",
    )
    axes[1].set_xticks(positions, stability_plot.index)
    axes[1].set(
        ylabel="Mean across seed pairs",
        title="Stability across seeds",
        ylim=(0, 1),
    )
    axes[1].legend(fontsize="small")
    axes[1].grid(axis="y", alpha=0.25)
    figure.suptitle("E5: SHAP stability (saved CSV)")
    figure.tight_layout()
    stability_path = figures_dir / "e5_shap_stability.png"
    if stability_path.exists():
        stability_path = figures_dir / (
            f"e5_shap_stability_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.png"
        )
    figure.savefig(stability_path, dpi=160)
    plt.close(figure)
    paths.append(stability_path)
    return paths


def _print_saved_summary(
    metrics_csv: Path,
    run_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    saved = pd.read_csv(metrics_csv)
    current = saved.loc[saved["run_id"] == run_id]
    aggregate = current.loc[current["record_type"] == "aggregate_importance"]
    top_sensors = aggregate.loc[
        aggregate["split"] == "validation"
    ].nsmallest(10, "importance_rank")
    stability = current.loc[current["record_type"] == "stability"]
    uncertain = current.loc[current["record_type"] == "uncertain_wafer"]
    print("\nTop validation sensors (mean |SHAP| aggregated across seed/fold runs):")
    print(
        top_sensors[
            [
                "feature",
                "mean_abs_shap",
                "top10_appearance_count",
                "top10_appearance_frequency",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\nStability across seed pairs:")
    print(
        stability[
            [
                "split",
                "top10_jaccard_mean",
                "top10_jaccard_std",
                "spearman_rank_corr_mean",
                "spearman_rank_corr_std",
                "stability_pair_count",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print("\nUncertain wafer flags:")
    if uncertain.empty:
        print("None")
    else:
        print(
            uncertain[
                [
                    "split",
                    "wafer_row_index",
                    "mean_score",
                    "score_std",
                    "uncertain_reason",
                ]
            ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
        )
    return top_sensors, stability, uncertain


def run_e5() -> None:
    config, features, labels, splits, details, raw_hashes = pre_run_audit()
    condition = details["condition"]
    seed_values = details["seeds"]
    threshold = details["threshold"]
    X_train = features.iloc[splits["train"]]
    y_train = labels.iloc[splits["train"]]
    X_validation = features.iloc[splits["validation"]]
    y_validation = labels.iloc[splits["validation"]]
    sensor_names = [str(name) for name in X_train.columns]
    sensor_to_index = {name: index for index, name in enumerate(sensor_names)}
    pipeline_factory = make_pipeline_factory(MODEL_KEY, condition)

    run_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()
    commit = _git_commit()
    config_path = _save_run_config(
        config,
        details,
        raw_hashes,
        run_id,
        timestamp,
    )
    print(f"Saved E5 run configuration: {config_path}")

    preprocessing = condition["preprocessing"]
    params = condition["models"][MODEL_KEY]["params"]
    records: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []
    importance_by_run: dict[str, dict[int, dict[int, np.ndarray]]] = {
        "train_holdout": defaultdict(dict),
        "validation": defaultdict(dict),
    }
    probability_runs: dict[str, dict[int, list[float]]] = {
        "train_holdout": defaultdict(list),
        "validation": defaultdict(list),
    }
    pilot_elapsed: float | None = None
    fit_folds = int(config["training"]["cv_folds"])

    for seed in seed_values:
        fold_splits = list(
            StratifiedKFold(
                n_splits=fit_folds,
                shuffle=True,
                random_state=seed,
            ).split(np.zeros(len(y_train)), np.asarray(y_train))
        )
        for fold, (fit_rows, heldout_rows) in enumerate(
            fold_splits[:FOLDS_PER_SEED],
            start=1,
        ):
            fold_started = time.perf_counter()
            set_global_seed(seed)
            model = set_estimator_seed(pipeline_factory(seed), seed)
            fit_started = time.perf_counter()
            model.fit(X_train.iloc[fit_rows], np.asarray(y_train)[fit_rows])
            fit_time = time.perf_counter() - fit_started
            selected_names = _selected_feature_names(model, sensor_names)
            explainer = shap.TreeExplainer(model.named_steps["model"])
            fold_json: dict[str, Any] = {
                "run_id": run_id,
                "seed": seed,
                "fold": fold,
                "fit_time": fit_time,
                "split_results": {},
            }

            heldout_ids = X_train.iloc[heldout_rows].index.to_numpy(dtype=int)
            requested_splits = [
                (
                    "train_holdout",
                    X_train.iloc[heldout_rows],
                    np.asarray(y_train)[heldout_rows],
                    heldout_ids,
                ),
                (
                    "validation",
                    X_validation,
                    np.asarray(y_validation),
                    X_validation.index.to_numpy(dtype=int),
                ),
            ]
            for split, explain_X, explain_y, row_ids in requested_splits:
                inference_started = time.perf_counter()
                scores = _positive_scores(model, explain_X)
                inference_seconds = time.perf_counter() - inference_started
                inference_per_row = inference_seconds / len(explain_y)

                explanation_started = time.perf_counter()
                transformed = np.asarray(model[:-1].transform(explain_X))
                shap_values = _positive_class_shap_values(explainer, transformed)
                explanation_seconds = time.perf_counter() - explanation_started
                if shap_values.shape != transformed.shape:
                    raise ValueError(
                        f"SHAP dimensions {shap_values.shape} do not match "
                        f"transformed inputs {transformed.shape}."
                    )

                local_importance = np.mean(np.abs(shap_values), axis=0)
                order = np.argsort(-local_importance, kind="stable")
                rank_by_column = np.empty(len(selected_names), dtype=int)
                rank_by_column[order] = np.arange(1, len(selected_names) + 1)
                full_importance = np.zeros(len(sensor_names), dtype=float)
                for column, name in enumerate(selected_names):
                    full_importance[sensor_to_index[str(name)]] = float(
                        local_importance[column]
                    )
                importance_by_run[split][seed][fold] = full_importance
                for row_id, score in zip(row_ids, scores):
                    probability_runs[split][int(row_id)].append(float(score))

                metrics = _metrics_row(
                    y_true=explain_y,
                    scores=scores,
                    threshold=threshold,
                )
                top_local = set(order[: min(TOP_K, len(order))].tolist())
                common = _common_record(
                    record_type="run_importance",
                    run_id=run_id,
                    timestamp=timestamp,
                    commit=commit,
                    seed=seed,
                    fold=fold,
                    split=split,
                    preprocessing=preprocessing,
                    params=params,
                    threshold=threshold,
                )
                for column, name in enumerate(selected_names):
                    records.append(
                        {
                            **common,
                            **metrics,
                            "fit_time": fit_time,
                            "inference_time": inference_per_row,
                            "explanation_time": explanation_seconds,
                            "feature": str(name),
                            "mean_abs_shap": float(local_importance[column]),
                            "importance_rank": int(rank_by_column[column]),
                            "top10": bool(column in top_local),
                        }
                    )
                split_result = {
                    **metrics,
                    "n_rows_explained": int(len(explain_y)),
                    "inference_time_per_row": inference_per_row,
                    "explanation_time": explanation_seconds,
                    "selected_features": [str(name) for name in selected_names],
                    "top10": [
                        str(selected_names[index]) for index in order[:TOP_K]
                    ],
                    "mean_abs_shap": {
                        str(name): float(local_importance[index])
                        for index, name in enumerate(selected_names)
                    },
                }
                if split == "validation":
                    split_result["bootstrap_95"] = bootstrap_confidence_intervals(
                        explain_y,
                        scores,
                        threshold=threshold,
                        seed=seed,
                    )
                fold_json["split_results"][split] = split_result
            json_records.append(fold_json)
            elapsed = time.perf_counter() - fold_started
            if pilot_elapsed is None:
                pilot_elapsed = elapsed
                print(
                    f"Timed first E5 run (seed={seed}, fold={fold}): "
                    f"{pilot_elapsed:.2f}s including fit and both explanations; "
                    f"continuing with the specified 3-seed x 3-fold design."
                )
            else:
                print(
                    f"Completed E5 seed={seed}, fold={fold} "
                    f"(fit={fit_time:.2f}s; total={elapsed:.2f}s)."
                )

    aggregate_rows, stability_rows, stability_summaries = _compute_stability(
        importance_by_run,
        sensor_names,
        seed_values,
    )
    for row in aggregate_rows:
        records.append(
            {
                **_common_record(
                    record_type="aggregate_importance",
                    run_id=run_id,
                    timestamp=timestamp,
                    commit=commit,
                    seed="0,1,42",
                    fold="all_seeds",
                    split=row["split"],
                    preprocessing=preprocessing,
                    params=params,
                    threshold=threshold,
                ),
                "feature": row["feature"],
                "mean_abs_shap": row["mean_abs_shap"],
                "importance_rank": row["importance_rank"],
                "top10_appearance_count": row["top10_appearance_count"],
                "top10_appearance_frequency": row["top10_appearance_frequency"],
            }
        )
    for row in stability_rows:
        records.append(
            {
                **_common_record(
                    record_type="stability",
                    run_id=run_id,
                    timestamp=timestamp,
                    commit=commit,
                    seed="0,1,42",
                    fold="all_seeds",
                    split=row["split"],
                    preprocessing=preprocessing,
                    params=params,
                    threshold=threshold,
                ),
                "top10_jaccard_mean": row["top10_jaccard_mean"],
                "top10_jaccard_std": row["top10_jaccard_std"],
                "spearman_rank_corr_mean": row["spearman_rank_corr_mean"],
                "spearman_rank_corr_std": row["spearman_rank_corr_std"],
                "stability_pair_count": row["stability_pair_count"],
            }
        )
        json_records.append(
            {
                "run_id": run_id,
                "record_type": "stability",
                "split": row["split"],
                **row,
            }
        )

    uncertain_count = 0
    for split, row_scores in probability_runs.items():
        for row_id, scores in row_scores.items():
            score_mean = float(np.mean(scores))
            score_std = float(np.std(scores))
            reasons = []
            if abs(score_mean - threshold) <= NEAR_THRESHOLD_MARGIN:
                reasons.append("near_threshold")
            if score_std >= DISAGREEMENT_STD_THRESHOLD:
                reasons.append("high_seed_fold_disagreement")
            if not reasons:
                continue
            uncertain_count += 1
            records.append(
                {
                    **_common_record(
                        record_type="uncertain_wafer",
                        run_id=run_id,
                        timestamp=timestamp,
                        commit=commit,
                        seed="0,1,42",
                        fold="all_explaining_folds",
                        split=split,
                        preprocessing=preprocessing,
                        params=params,
                        threshold=threshold,
                    ),
                    "wafer_row_index": int(row_id),
                    "mean_score": score_mean,
                    "score_std": score_std,
                    "uncertain_reason": "|".join(reasons),
                }
            )
    for split, row_scores in probability_runs.items():
        json_records.append(
            {
                "run_id": run_id,
                "record_type": "uncertainty_summary",
                "split": split,
                "flagged_row_count": sum(
                    1
                    for scores in row_scores.values()
                    if abs(float(np.mean(scores)) - threshold) <= NEAR_THRESHOLD_MARGIN
                    or float(np.std(scores)) >= DISAGREEMENT_STD_THRESHOLD
                ),
                "threshold": threshold,
                "near_threshold_margin": NEAR_THRESHOLD_MARGIN,
                "disagreement_std_threshold": DISAGREEMENT_STD_THRESHOLD,
            }
        )

    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    _append_outputs(records, json_records, metrics_dir)
    print(
        f"Appended {len(records)} E5 CSV rows from {len(seed_values)} seeds x "
        f"{FOLDS_PER_SEED} held-out folds; uncertain rows flagged={uncertain_count}."
    )
    csv_path = metrics_dir / f"{OUTPUT_PREFIX}.csv"
    figure_paths = _save_figures(
        csv_path,
        run_id,
        REPO_ROOT / config["paths"]["figures"],
    )
    for figure_path in figure_paths:
        print(f"Saved E5 figure: {figure_path}")
    _print_saved_summary(csv_path, run_id)
    print(
        "\nMean validation top-10 Jaccard="
        f"{stability_summaries['validation']['top10_jaccard_mean']:.4f}; "
        "mean validation Spearman="
        f"{stability_summaries['validation']['spearman_rank_corr_mean']:.4f}."
    )


if __name__ == "__main__":
    run_e5()
