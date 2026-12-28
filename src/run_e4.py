"""Run validation-only threshold optimization for the frozen E3 pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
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


EXPERIMENT = "e4_threshold_optimization"
MODEL_KEY = "random_forest"
SELECTION_METHOD = "l1"
SELECTION_K = 50
OUTPUT_PREFIX = "e4_thresholds"
CSV_COLUMNS = [
    "run_id",
    "date",
    "git_commit",
    "experiment",
    "model",
    "seed",
    "fold",
    "split",
    "operating_point",
    "threshold_source",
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


def _latest_e3_snapshot(metrics_dir: Path) -> dict[str, Any]:
    snapshots = sorted(metrics_dir.glob("e3_config_seed42_*.json"))
    if not snapshots:
        raise FileNotFoundError("No saved E3 configuration snapshot was found.")
    snapshot_path = max(
        snapshots,
        key=lambda path: json.loads(path.read_text(encoding="utf-8"))["created_at"],
    )
    return json.loads(snapshot_path.read_text(encoding="utf-8"))


def _configure_e3_winner(config: dict[str, Any]) -> dict[str, Any]:
    condition = deepcopy(config)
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
    """Audit the saved E3 winner, split reuse, and pipeline without fitting."""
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

    seed = int(config["seeds"]["default_seed"])
    if seed != 42 or int(config["training"]["cv_folds"]) != 5:
        raise ValueError("E4 requires seed 42 and five-fold stratified CV.")
    if float(config["threshold"]["target_fail_recall"]) != 0.80:
        raise ValueError("E4 recall target must remain the configured 0.80.")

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

    e3_snapshot = _latest_e3_snapshot(metrics_dir)
    expected_selector = {
        "alpha": 1.0,
        "l1_ratio": 1.0,
        "solver": "saga",
        "max_iter": 10000,
    }
    if (
        e3_snapshot.get("model") != MODEL_KEY
        or e3_snapshot.get("imputation") != "median"
        or e3_snapshot.get("imbalance_strategy") != "class_weight"
        or e3_snapshot.get("l1_selector_params") != expected_selector
    ):
        raise ValueError("Latest saved E3 configuration is not the requested pipeline.")

    e3_path = metrics_dir / "e3_feature_selection.csv"
    e3 = pd.read_csv(e3_path)
    e3_after_snapshot = e3.loc[
        pd.to_datetime(e3["date"], utc=True)
        >= pd.Timestamp(e3_snapshot["created_at"])
    ]
    e3_cv = e3_after_snapshot.loc[
        (e3_after_snapshot["experiment"] == "e3_feature_selection")
        & (e3_after_snapshot["model"] == MODEL_KEY)
        & (e3_after_snapshot["split"] == "train_cv")
        & (e3_after_snapshot["selection_method"] == SELECTION_METHOD)
        & (e3_after_snapshot["selection_k"] == SELECTION_K)
    ]
    if len(e3_cv) != 5:
        raise ValueError("Latest E3 L1 top-50 CV records are missing or incomplete.")
    e3_winner_score = float(e3_cv["pr_auc"].mean())
    e3_rankings = (
        e3_after_snapshot.loc[
            (e3_after_snapshot["split"] == "train_cv")
            & (e3_after_snapshot["threshold_variant"] == "fixed")
        ]
        .groupby(["selection_method", "selection_k"])["pr_auc"]
        .mean()
        .sort_values(ascending=False)
    )
    if e3_rankings.empty or e3_rankings.index[0] != (SELECTION_METHOD, SELECTION_K):
        raise ValueError("Latest saved E3 CV winner is not L1 top 50.")
    print(
        f"Verified saved E3 CV winner: {SELECTION_METHOD} top {SELECTION_K}; "
        f"mean train-CV PR-AUC={e3_winner_score:.4f}."
    )

    condition = _configure_e3_winner(config)
    pipeline = make_pipeline_factory(MODEL_KEY, condition)(seed)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("E4 preprocessing and estimator must be in one imblearn Pipeline.")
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
        raise ValueError("E4 winner pipeline differs from saved E3 configuration.")
    ranker = selector.estimator
    if not isinstance(ranker, LogisticRegression):
        raise ValueError("E4 L1 selector must use LogisticRegression.")
    ranker_params = ranker.get_params()
    if (
        ranker_params.get("alpha") != 1.0
        or ranker_params.get("l1_ratio") != 1.0
        or ranker_params.get("solver") != "saga"
        or ranker_params.get("max_iter") != 10000
    ):
        raise ValueError("E4 L1 selector does not match the converged E3 settings.")

    output_path = metrics_dir / f"{OUTPUT_PREFIX}.csv"
    if output_path.exists() and output_path.stat().st_size:
        with output_path.open("r", newline="", encoding="utf-8") as stream:
            existing_columns = set(next(csv.reader(stream)))
        if not set(CSV_COLUMNS).issubset(existing_columns):
            raise ValueError("Existing E4 CSV schema is incompatible; refusing append.")
    print(
        "PRE-RUN AUDIT PASS: saved stratified indices and latest E3 CV winner "
        "verified; only train/validation rows will be modeled; seed-42 five-fold "
        "CV; threshold selection will use validation only; test rows are excluded."
    )
    return (
        config,
        features,
        labels,
        splits,
        {"condition": condition, "e3_cv_winner_mean_pr_auc": e3_winner_score},
        raw_hashes,
    )


def _threshold_sweep(y_true: Any, scores: np.ndarray) -> list[dict[str, Any]]:
    grid = np.arange(0.05, 0.951, 0.01)
    candidates = np.unique(
        np.concatenate((grid, np.asarray(scores, dtype=float), np.array([0.50])))
    )
    return [
        {"threshold": float(threshold), **calculate_metrics(y_true, scores, float(threshold))}
        for threshold in candidates
    ]


def _best_metric_threshold(
    sweep: list[dict[str, Any]],
    metric: str,
    operating_point: str,
) -> dict[str, Any]:
    best_value = max(float(row[metric]) for row in sweep)
    tied = [row for row in sweep if float(row[metric]) == best_value]
    chosen = max(tied, key=lambda row: float(row["threshold"]))
    return {**chosen, "operating_point": operating_point, "target_reachable": True}


def _select_operating_points(
    sweep: list[dict[str, Any]],
    *,
    target_recall: float,
) -> list[dict[str, Any]]:
    default = next(row for row in sweep if row["threshold"] == 0.50)
    points = [
        {**default, "operating_point": "default_0.50", "target_reachable": True},
        _best_metric_threshold(sweep, "f1", "best_validation_f1"),
        _best_metric_threshold(sweep, "mcc", "best_validation_mcc"),
    ]
    eligible = [
        row for row in sweep if float(row["recall"]) >= target_recall
    ]
    if eligible:
        best_precision = max(float(row["precision"]) for row in eligible)
        best = max(
            (row for row in eligible if float(row["precision"]) == best_precision),
            key=lambda row: float(row["threshold"]),
        )
        points.append(
            {
                **best,
                "operating_point": "high_recall_precision",
                "target_reachable": True,
            }
        )
    else:
        best_recall = max(float(row["recall"]) for row in sweep)
        best = max(
            (row for row in sweep if float(row["recall"]) == best_recall),
            key=lambda row: (float(row["precision"]), float(row["threshold"])),
        )
        points.append(
            {
                **best,
                "operating_point": "high_recall_target_unreachable",
                "target_reachable": False,
            }
        )
    return points


def _append_rows(
    records: list[dict[str, Any]],
    json_details: dict[tuple[str, str], dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{OUTPUT_PREFIX}.csv"
    jsonl_path = output_dir / f"{OUTPUT_PREFIX}.jsonl"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if write_header:
        fieldnames = CSV_COLUMNS
    else:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            fieldnames = next(csv.reader(stream))
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(records)
    with jsonl_path.open("a", encoding="utf-8") as stream:
        for record in records:
            details = json_details.get(
                (str(record["split"]), str(record["operating_point"])),
                {},
            )
            json.dump({**record, **details}, stream, allow_nan=False)
            stream.write("\n")


def _record(
    *,
    run_id: str,
    timestamp: str,
    commit: str,
    seed: int,
    fold: str,
    split: str,
    operating_point: str,
    threshold_source: str,
    threshold: float,
    y_true: Any,
    scores: np.ndarray,
    preprocessing: dict[str, Any],
    params: dict[str, Any],
    fit_time: float,
    inference_time: float,
) -> dict[str, Any]:
    metrics = calculate_metrics(y_true, scores, threshold)
    return {
        "run_id": run_id,
        "date": timestamp,
        "git_commit": commit,
        "experiment": EXPERIMENT,
        "model": MODEL_KEY,
        "seed": seed,
        "fold": fold,
        "split": split,
        "operating_point": operating_point,
        "threshold_source": threshold_source,
        "preprocessing": json.dumps(preprocessing, sort_keys=True),
        "params": json.dumps(params, sort_keys=True),
        "threshold": threshold,
        **metrics,
        "fail_recall": metrics["recall"],
        "fit_time": fit_time,
        "inference_time": inference_time,
    }


def _save_run_config(
    config: dict[str, Any],
    e3_details: dict[str, Any],
    raw_hashes: dict[str, str],
    run_id: str,
    timestamp: str,
) -> Path:
    destination_dir = REPO_ROOT / config["paths"]["metrics"]
    destination_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "experiment": "E4 - Threshold Optimization",
        "run_id": run_id,
        "created_at": timestamp,
        "git_commit": _git_commit(),
        "seed": config["seeds"]["default_seed"],
        "cv_folds": config["training"]["cv_folds"],
        "model": MODEL_KEY,
        "imputation": "median",
        "imbalance_strategy": "class_weight",
        "feature_selection": {"method": SELECTION_METHOD, "k": SELECTION_K},
        "l1_selector_params": {
            "alpha": 1.0,
            "l1_ratio": 1.0,
            "solver": "saga",
            "max_iter": 10000,
        },
        "model_params": e3_details["condition"]["models"][MODEL_KEY]["params"],
        "high_missingness_threshold": config["preprocessing"]["high_missingness_threshold"],
        "threshold_candidates": "validation unique scores plus 0.05 to 0.95 by 0.01 and 0.50",
        "threshold_selection_source": "validation only",
        "target_fail_recall": config["threshold"]["target_fail_recall"],
        "operating_points": [
            "default_0.50",
            "best_validation_f1",
            "best_validation_mcc",
            "high_recall_precision",
        ],
        "e3_cv_winner_mean_pr_auc": e3_details["e3_cv_winner_mean_pr_auc"],
        "saved_stratified_indices": config["paths"]["split_indices"],
        "modeling_splits": ["train", "validation"],
        "test_rows_used_for_modeling_or_threshold_choice": False,
        "raw_data_sha256": raw_hashes,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = destination_dir / f"e4_config_seed42_{stamp}_{uuid.uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return path


def _plot_saved_results(
    csv_path: Path,
    run_id: str,
    figures_dir: Path,
) -> list[Path]:
    saved = pd.read_csv(csv_path)
    saved = saved.loc[saved["run_id"] == run_id]
    sweep = saved.loc[saved["split"] == "validation_sweep"].sort_values("threshold")
    operating = saved.loc[
        (saved["split"] == "validation")
        & (saved["threshold_source"] == "validation")
    ]
    if sweep.empty or operating.empty:
        raise ValueError("Saved E4 CSV is missing validation threshold results.")

    figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    for metric in ("precision", "fail_recall", "f1", "mcc"):
        axis.plot(sweep["threshold"], sweep[metric], label=metric.replace("_", " "))
    for row in operating.itertuples():
        if row.operating_point != "default_0.50":
            axis.axvline(
                row.threshold,
                linestyle=":",
                alpha=0.5,
                label=f"{row.operating_point} ({row.threshold:.3f})",
            )
    axis.set(
        xlabel="Decision threshold",
        ylabel="Metric value",
        title="E4: validation threshold trade-off (saved CSV; no test data)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small", ncol=2)
    figure.tight_layout()
    paths: list[Path] = []
    tradeoff = figures_dir / "e4_threshold_tradeoff.png"
    if tradeoff.exists():
        tradeoff = figures_dir / (
            f"e4_threshold_tradeoff_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.png"
        )
    figure.savefig(tradeoff, dpi=160)
    plt.close(figure)
    paths.append(tradeoff)

    figure, axes = plt.subplots(1, len(operating), figsize=(4 * len(operating), 4))
    for axis, row in zip(axes, operating.itertuples()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        axis.imshow(matrix, cmap="Blues")
        axis.set_xticks([0, 1], ["Pass", "Fail"])
        axis.set_yticks([0, 1], ["Pass", "Fail"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(f"{row.operating_point}\nt={row.threshold:.3f}")
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, str(value), ha="center", va="center")
    figure.suptitle("E4: validation confusion counts at selected operating points")
    figure.tight_layout()
    confusion = figures_dir / "e4_validation_confusion_matrices.png"
    if confusion.exists():
        confusion = figures_dir / (
            f"e4_validation_confusion_matrices_"
            f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.png"
        )
    figure.savefig(confusion, dpi=160)
    plt.close(figure)
    paths.append(confusion)
    return paths


def _save_selection_json(
    csv_path: Path,
    jsonl_path: Path,
    run_id: str,
    output_dir: Path,
) -> Path:
    saved = pd.read_csv(csv_path)
    current = saved.loc[saved["run_id"] == run_id]
    validation = current.loc[
        (current["split"] == "validation")
        & (current["threshold_source"] == "validation")
    ]
    oof = current.loc[
        (current["split"] == "train_oof")
        & (current["threshold_source"] == "validation")
    ]
    details = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("run_id") == run_id
    ]
    intervals = {
        row["operating_point"]: row.get("bootstrap_95", {}).get("pr_auc")
        for row in details
        if row.get("split") == "validation"
    }
    high_recall = validation.loc[
        validation["operating_point"].str.startswith("high_recall")
    ]
    if len(high_recall) != 1:
        raise ValueError("Saved E4 high-recall operating point is missing.")
    chosen = high_recall.iloc[0]
    target_reachable = chosen["operating_point"] == "high_recall_precision"
    payload = {
        "run_id": run_id,
        "threshold_selection_source": "validation only",
        "recommended_threshold": (
            float(chosen["threshold"]) if target_reachable else None
        ),
        "recommendation_rule": (
            "Configured fail recall target first, then highest validation precision."
        ),
        "target_fail_recall": 0.80,
        "target_reachable": target_reachable,
        "validation_operating_points": validation.to_dict(orient="records"),
        "train_oof_confirmation_at_validation_thresholds": oof.to_dict(orient="records"),
        "validation_pr_auc_bootstrap_95": intervals,
        "test_rows_used": False,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = output_dir / f"e4_threshold_selection_seed42_{stamp}_{uuid.uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return path


def _print_saved_summary(
    csv_path: Path,
    jsonl_path: Path,
    run_id: str,
) -> pd.DataFrame:
    saved = pd.read_csv(csv_path)
    current = saved.loc[saved["run_id"] == run_id]
    validation = current.loc[
        (current["split"] == "validation")
        & (current["threshold_source"] == "validation")
    ]
    oof = current.loc[
        (current["split"] == "train_oof")
        & (current["threshold_source"] == "validation")
    ]
    json_records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("run_id") == run_id
    ]
    intervals = {
        row["operating_point"]: row.get("bootstrap_95", {})
        for row in json_records
        if row.get("split") == "validation"
    }
    rows: list[dict[str, Any]] = []
    for val_row in validation.itertuples():
        oof_row = oof.loc[oof["operating_point"] == val_row.operating_point].iloc[0]
        validation_ci = intervals.get(val_row.operating_point, {})
        pr_auc_ci = validation_ci.get("pr_auc")
        pr_auc_ci_text = (
            f"[{pr_auc_ci['lower']:.4f}, {pr_auc_ci['upper']:.4f}]"
            if pr_auc_ci
            else "unavailable"
        )
        rows.append(
            {
                "Operating point": val_row.operating_point,
                "Threshold (validation)": float(val_row.threshold),
                "OOF PR-AUC": float(oof_row.pr_auc),
                "OOF recall": float(oof_row.fail_recall),
                "OOF precision": float(oof_row.precision),
                "OOF F1": float(oof_row.f1),
                "OOF MCC": float(oof_row.mcc),
                "OOF FNR": float(oof_row.fnr),
                "Validation PR-AUC": float(val_row.pr_auc),
                "Validation PR-AUC 95% CI": pr_auc_ci_text,
                "Validation recall": float(val_row.fail_recall),
                "Validation precision": float(val_row.precision),
                "Validation F1": float(val_row.f1),
                "Validation MCC": float(val_row.mcc),
                "Validation FNR": float(val_row.fnr),
                "Validation TP/FP/TN/FN": (
                    f"{int(val_row.tp)}/{int(val_row.fp)}/"
                    f"{int(val_row.tn)}/{int(val_row.fn)}"
                ),
            }
        )
    summary = pd.DataFrame(rows)
    print("\nE4 operating points (thresholds selected on validation; OOF is confirmation):")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    high_recall = validation.loc[
        validation["operating_point"].str.startswith("high_recall")
    ].iloc[0]
    if high_recall["operating_point"] == "high_recall_precision":
        print(
            "\nRecommended threshold to freeze under the project rule: "
            f"{high_recall['threshold']:.4f} "
            f"(validation recall={high_recall['fail_recall']:.4f}, "
            f"precision={high_recall['precision']:.4f})."
        )
    else:
        print(
            "\nThe configured validation recall target was unreachable; "
            "there is no threshold to recommend under the project rule."
        )
    return summary


def run_e4() -> None:
    config, features, labels, splits, e3_details, raw_hashes = pre_run_audit()
    condition = e3_details["condition"]
    seed = int(config["seeds"]["default_seed"])
    X_train = features.iloc[splits["train"]]
    y_train = labels.iloc[splits["train"]]
    X_validation = features.iloc[splits["validation"]]
    y_validation = labels.iloc[splits["validation"]]
    pipeline_factory = make_pipeline_factory(MODEL_KEY, condition)
    run_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()
    commit = _git_commit()
    config_path = _save_run_config(
        config,
        e3_details,
        raw_hashes,
        run_id,
        timestamp,
    )
    print(f"Saved E4 run configuration: {config_path}")

    splitter = StratifiedKFold(
        n_splits=int(config["training"]["cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    oof_scores = np.full(len(y_train), np.nan, dtype=float)
    oof_fit_time = 0.0
    oof_inference_time = 0.0
    y_train_array = np.asarray(y_train, dtype=int)
    for fold, (fit_rows, held_out_rows) in enumerate(
        splitter.split(np.zeros(len(y_train_array)), y_train_array),
        start=1,
    ):
        set_global_seed(seed)
        model = set_estimator_seed(pipeline_factory(seed), seed)
        started = time.perf_counter()
        model.fit(X_train.iloc[fit_rows], y_train_array[fit_rows])
        fit_time = time.perf_counter() - started
        started = time.perf_counter()
        fold_scores = _positive_scores(model, X_train.iloc[held_out_rows])
        inference_seconds = time.perf_counter() - started
        oof_scores[held_out_rows] = fold_scores
        oof_fit_time += fit_time
        oof_inference_time += inference_seconds
        print(
            f"Completed E4 train OOF fold {fold}/5 "
            f"(fit={fit_time:.2f}s, inference={inference_seconds:.3f}s)."
        )
    if np.isnan(oof_scores).any():
        raise RuntimeError("Not every training row received an out-of-fold score.")

    set_global_seed(seed)
    validation_model = set_estimator_seed(pipeline_factory(seed), seed)
    started = time.perf_counter()
    validation_model.fit(X_train, y_train)
    validation_fit_time = time.perf_counter() - started
    started = time.perf_counter()
    validation_scores = _positive_scores(validation_model, X_validation)
    validation_inference_time = (
        time.perf_counter() - started
    ) / len(y_validation)

    validation_sweep = _threshold_sweep(y_validation, validation_scores)
    operating_points = _select_operating_points(
        validation_sweep,
        target_recall=float(config["threshold"]["target_fail_recall"]),
    )
    preprocessing = condition["preprocessing"]
    params = condition["models"][MODEL_KEY]["params"]
    records: list[dict[str, Any]] = []
    json_details: dict[tuple[str, str], dict[str, Any]] = {}

    for row in validation_sweep:
        records.append(
            _record(
                run_id=run_id,
                timestamp=timestamp,
                commit=commit,
                seed=seed,
                fold="final_train_fit",
                split="validation_sweep",
                operating_point="threshold_sweep",
                threshold_source="validation",
                threshold=float(row["threshold"]),
                y_true=y_validation,
                scores=validation_scores,
                preprocessing=preprocessing,
                params=params,
                fit_time=validation_fit_time,
                inference_time=validation_inference_time,
            )
        )

    for point in operating_points:
        threshold = float(point["threshold"])
        point_name = str(point["operating_point"])
        oof_record = _record(
            run_id=run_id,
            timestamp=timestamp,
            commit=commit,
            seed=seed,
            fold="all_oof",
            split="train_oof",
            operating_point=point_name,
            threshold_source="validation",
            threshold=threshold,
            y_true=y_train_array,
            scores=oof_scores,
            preprocessing=preprocessing,
            params=params,
            fit_time=oof_fit_time,
            inference_time=oof_inference_time / len(y_train_array),
        )
        val_record = _record(
            run_id=run_id,
            timestamp=timestamp,
            commit=commit,
            seed=seed,
            fold="final_train_fit",
            split="validation",
            operating_point=point_name,
            threshold_source="validation",
            threshold=threshold,
            y_true=y_validation,
            scores=validation_scores,
            preprocessing=preprocessing,
            params=params,
            fit_time=validation_fit_time,
            inference_time=validation_inference_time,
        )
        records.extend((oof_record, val_record))
        json_details[("validation", point_name)] = {
            "bootstrap_95": bootstrap_confidence_intervals(
                y_validation,
                validation_scores,
                threshold=threshold,
                seed=seed,
            ),
            "target_reachable": bool(point["target_reachable"]),
        }

    metrics_dir = REPO_ROOT / config["paths"]["metrics"]
    _append_rows(records, json_details, metrics_dir)
    print(
        f"Appended {len(records)} E4 rows: {len(validation_sweep)} validation "
        f"threshold-sweep points plus {len(operating_points)} OOF/validation "
        "operating-point pairs."
    )

    csv_path = metrics_dir / f"{OUTPUT_PREFIX}.csv"
    jsonl_path = metrics_dir / f"{OUTPUT_PREFIX}.jsonl"
    figure_paths = _plot_saved_results(
        csv_path,
        run_id,
        REPO_ROOT / config["paths"]["figures"],
    )
    for figure_path in figure_paths:
        print(f"Saved E4 figure: {figure_path}")
    selection_path = _save_selection_json(
        csv_path,
        jsonl_path,
        run_id,
        metrics_dir,
    )
    print(f"Saved E4 threshold selection: {selection_path}")
    _print_saved_summary(csv_path, jsonl_path, run_id)


if __name__ == "__main__":
    run_e4()
