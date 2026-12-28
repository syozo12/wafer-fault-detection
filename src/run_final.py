"""Execute the frozen, one-time final test run."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
)

from src.data import REPO_ROOT, load_secom, load_split_indices, resolve_path
from src.features import make_pipeline
from src.train import calculate_metrics


FINAL_CSV = "results/metrics/final_test_metrics.csv"
FINAL_JSON = "results/metrics/final_test.json"
FINAL_PR_PNG = "results/figures/final_test_pr_curve.png"
FINAL_CM_PNG = "results/figures/final_test_confusion_matrices.png"
FINAL_LOG = "results/logs/final_test_run.log"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def bootstrap_pr_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y_true), len(y_true))
        if np.unique(y_true[indices]).size < 2:
            continue
        estimates.append(
            float(average_precision_score(y_true[indices], scores[indices]))
        )
    if not estimates:
        raise RuntimeError("Bootstrap produced no stratified estimable samples.")
    return {
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
    }


def main() -> None:
    config_path = REPO_ROOT / "configs/final.yaml"
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    frozen_paths = [*[
        REPO_ROOT / FINAL_CSV,
        REPO_ROOT / FINAL_JSON,
        REPO_ROOT / FINAL_PR_PNG,
        REPO_ROOT / FINAL_CM_PNG,
    ]]
    existing = [str(path.relative_to(REPO_ROOT)) for path in frozen_paths if path.exists()]
    if existing:
        raise RuntimeError(
            "Refusing to rerun: final test output already exists: "
            + ", ".join(existing)
        )

    features, labels = load_secom(
        config["paths"]["features"],
        config["paths"]["labels"],
    )
    if features.shape != (1567, 590):
        raise ValueError(f"Expected (1567, 590), got {features.shape}.")
    if len(labels) != 1567 or set(labels.unique()) != {0, 1}:
        raise ValueError("Unexpected SECOM label shape or values.")
    if int((labels == 1).sum()) != 104:
        raise ValueError("Unexpected fail count; expected 104.")

    raw_hashes = {
        "secom.data": sha256(REPO_ROOT / "data/raw/secom.data"),
        "secom_labels.data": sha256(REPO_ROOT / "data/raw/secom_labels.data"),
    }
    if raw_hashes != config["raw_data_sha256"]:
        raise RuntimeError(
            "Raw-data hash mismatch: "
            f"actual={raw_hashes}; frozen={config['raw_data_sha256']}"
        )

    splits = load_split_indices(config["paths"]["split_indices"], n_rows=len(labels))
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Final run requires train, validation, and test indices.")
    if (
        len(splits["train"]),
        len(splits["validation"]),
        len(splits["test"]),
    ) != (1096, 235, 236):
        raise ValueError("Saved split sizes do not match the locked 70/15/15 split.")

    train_indices = np.asarray(splits["train"], dtype=int)
    test_indices = np.asarray(splits["test"], dtype=int)
    X_train = features.iloc[train_indices]
    y_train = labels.iloc[train_indices]
    X_test = features.iloc[test_indices]
    y_test = labels.iloc[test_indices]

    seed = int(config["seed"])
    np.random.seed(seed)
    pipeline_config = config["pipeline"]
    selector_config = pipeline_config["feature_selection"]
    model_config = pipeline_config["model"]
    estimator = RandomForestClassifier(
        n_estimators=int(model_config["n_estimators"]),
        max_features=model_config["max_features"],
        class_weight=model_config["class_weight"],
        n_jobs=int(model_config["n_jobs"]),
        random_state=seed,
    )
    pipeline = make_pipeline(
        estimator,
        missingness_threshold=float(pipeline_config["high_missingness_threshold"]),
        imputation=pipeline_config["imputation"],
        scaling=pipeline_config["scaling"],
        feature_selection=selector_config["method"],
        n_features=int(selector_config["k"]),
        smote_enabled=False,
        seed=seed,
    )
    pipeline.named_steps["feature_selection"].estimator.set_params(
        alpha=float(selector_config["alpha"]),
        l1_ratio=float(selector_config["l1_ratio"]),
        solver=selector_config["solver"],
        max_iter=int(selector_config["max_iter"]),
        random_state=seed,
    )

    fit_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - fit_start
    inference_start = time.perf_counter()
    scores = pipeline.predict_proba(X_test)[:, 1]
    inference_time = time.perf_counter() - inference_start

    thresholds = config["operating_thresholds"]
    threshold_rows: list[dict[str, Any]] = []
    for role, threshold_key in (
        ("frozen_recall", "frozen_recall"),
        ("reference_best_f1_mcc", "reference_best_f1_mcc"),
        ("reference_default", "reference_default"),
    ):
        threshold = float(thresholds[threshold_key])
        metrics = calculate_metrics(y_test.to_numpy(), scores, threshold)
        threshold_rows.append({
            "run_id": str(uuid.uuid4()),
            "date": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit(),
            "experiment": "final_locked_test",
            "model": "random_forest",
            "seed": seed,
            "fold": "none",
            "split": "test",
            "operating_point": role,
            "threshold_source": (
                "validation_only" if role == "frozen_recall"
                else "reference_only"
            ),
            "threshold": threshold,
            **metrics,
            "fit_time": fit_time,
            "inference_time": inference_time,
        })

    pr_auc_ci = bootstrap_pr_auc_ci(
        y_test.to_numpy(dtype=int),
        scores,
        n_bootstrap=2000,
        seed=seed,
    )

    metrics_dir = REPO_ROOT / "results/metrics"
    figures_dir = REPO_ROOT / "results/figures"
    logs_dir = REPO_ROOT / "results/logs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    csv_columns = [
        "run_id", "date", "git_commit", "experiment", "model", "seed",
        "fold", "split", "operating_point", "threshold_source", "threshold",
        "pr_auc", "recall", "precision", "f1", "mcc", "fnr",
        "tp", "fp", "tn", "fn", "fit_time", "inference_time",
    ]
    with (REPO_ROOT / FINAL_CSV).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_columns)
        writer.writeheader()
        for row in threshold_rows:
            writer.writerow({column: row[column] for column in csv_columns})

    precision, recall, _ = precision_recall_curve(y_test, scores)
    fail_rate = float((y_test == 1).mean())
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(recall, precision, color="#4C78A8", linewidth=2, label="Final test")
    axis.axhline(
        fail_rate,
        color="gray",
        linestyle=":",
        label=f"No-skill fail-rate baseline ({fail_rate:.4f})",
    )
    axis.set(
        xlabel="Fail recall",
        ylabel="Precision",
        title="final_locked_test: final test PR curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(REPO_ROOT / FINAL_PR_PNG, dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, row in zip(axes, threshold_rows):
        cm = np.array(
            [[int(row["tn"]), int(row["fp"])],
             [int(row["fn"]), int(row["tp"])]],
            dtype=int,
        )
        ConfusionMatrixDisplay(cm, display_labels=[0, 1]).plot(
            ax=axis,
            cmap="Blues",
            colorbar=False,
        )
        axis.set_title(
            f"{row['operating_point']}\nthreshold={row['threshold']:.4f}"
        )
    figure.suptitle("final_locked_test: final test confusion matrices")
    figure.tight_layout()
    figure.savefig(REPO_ROOT / FINAL_CM_PNG, dpi=160)
    plt.close(figure)

    summary = {
        "experiment": "final_locked_test",
        "run_id": threshold_rows[0]["run_id"],
        "created_at": threshold_rows[0]["date"],
        "git_commit": threshold_rows[0]["git_commit"],
        "seed": seed,
        "test_rows_used": True,
        "test_row_counts": {
            "total": int(len(test_indices)),
            "pass": int((y_test == 0).sum()),
            "fail": int((y_test == 1).sum()),
        },
        "config": config,
        "raw_data_sha256": raw_hashes,
        "freeze_audit": {
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(splits["validation"])),
            "test_rows": int(len(test_indices)),
            "test_seen_before_fit": False,
            "thresholds_frozen_before_test": True,
            "test_evaluated_once": True,
        },
        "pr_auc_95_bootstrap": pr_auc_ci,
        "operating_points": threshold_rows,
        "fit_time_seconds": fit_time,
        "inference_time_seconds": inference_time,
        "saved_files": {
            "metrics_csv": FINAL_CSV,
            "pr_curve": FINAL_PR_PNG,
            "confusion_matrices": FINAL_CM_PNG,
        },
    }
    with (REPO_ROOT / FINAL_JSON).open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")

    log_line = (
        f"{threshold_rows[0]['date']} run_id={threshold_rows[0]['run_id']} "
        f"experiment=final_locked_test seed={seed} split=test "
        f"git_commit={threshold_rows[0]['git_commit']} raw_hashes={json.dumps(raw_hashes, sort_keys=True)} "
        f"pr_auc_ci={pr_auc_ci}\n"
    )
    with (REPO_ROOT / FINAL_LOG).open("a", encoding="utf-8") as stream:
        stream.write(log_line)

    print("\nFINAL LOCKED TEST SUMMARY")
    table = pd.DataFrame([
        {
            "Threshold": row["threshold"],
            "Role": row["operating_point"],
            "PR-AUC": row["pr_auc"],
            "PR-AUC 95% CI": f"[{pr_auc_ci['lower']:.4f}, {pr_auc_ci['upper']:.4f}]",
            "Recall": row["recall"],
            "Precision": row["precision"],
            "F1": row["f1"],
            "MCC": row["mcc"],
            "FNR": row["fnr"],
            "TP": row["tp"],
            "FP": row["fp"],
            "TN": row["tn"],
            "FN": row["fn"],
        }
        for row in threshold_rows
    ])
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nRaw data hashes: {json.dumps(raw_hashes, sort_keys=True)}")
    print(f"Saved: {FINAL_CSV}")
    print(f"Saved: {FINAL_JSON}")
    print(f"Saved: {FINAL_PR_PNG}")
    print(f"Saved: {FINAL_CM_PNG}")


if __name__ == "__main__":
    main()
