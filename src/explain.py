"""SHAP stability analysis for the selected model using held-out CV fold rows."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Callable, Iterable

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

from src.train import _positive_scores, set_estimator_seed, set_global_seed


def _take_rows(data: Any, rows: np.ndarray) -> Any:
    return data.iloc[rows] if hasattr(data, "iloc") else np.asarray(data)[rows]


def run_shap_stability(
    X: Any,
    y: Any,
    pipeline_factory: Callable[[int], Any],
    *,
    seeds: Iterable[int] = (0, 1, 42),
    folds: Iterable[tuple[np.ndarray, np.ndarray]] | None = None,
    n_splits: int = 3,
    threshold: float = 0.50,
    near_threshold_margin: float = 0.05,
    disagreement_std_threshold: float = 0.10,
    background_size: int = 20,
    explanation_row_limit: int | None = None,
    max_evals: int | None = None,
) -> dict[str, Any]:
    """Explain held-out CV rows across seeds and summarize ranking stability.

    This function accepts only the rows supplied for CV and has no test-set argument.
    Generic permutation explanations can be expensive for hundreds of features; callers
    may cap rows/background or supply a lower max_evals value for a pilot.
    """
    import shap

    labels = np.asarray(y, dtype=int)
    if len(labels) != len(X):
        raise ValueError("X and y row counts differ.")
    if folds is None:
        fold_indices = list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(
                np.zeros(len(labels)), labels
            )
        )
    else:
        fold_indices = list(folds)
    if not fold_indices:
        raise ValueError("At least one held-out fold is required.")

    ranking_vectors: list[np.ndarray] = []
    top_feature_sets: list[set[int]] = []
    appearances: Counter[int] = Counter()
    probability_runs: dict[int, list[float]] = defaultdict(list)
    feature_count = X.shape[1]
    actual_max_evals = max_evals or (2 * feature_count + 1)

    for seed in seeds:
        for train_rows, heldout_rows in fold_indices:
            set_global_seed(int(seed))
            model = set_estimator_seed(pipeline_factory(int(seed)), int(seed))
            model.fit(_take_rows(X, train_rows), labels[train_rows])
            heldout_X = _take_rows(X, heldout_rows)
            scores = _positive_scores(model, heldout_X)
            for row, score in zip(heldout_rows, scores):
                probability_runs[int(row)].append(float(score))

            explained_rows = np.asarray(heldout_rows)
            if explanation_row_limit is not None:
                explained_rows = explained_rows[:explanation_row_limit]
            explain_X = _take_rows(X, explained_rows)
            background_pool = np.asarray(train_rows)
            background_count = min(background_size, len(background_pool))
            background_rows = np.random.choice(
                background_pool,
                size=background_count,
                replace=False,
            )
            background = _take_rows(X, background_rows)
            masker = shap.maskers.Independent(background)
            explainer = shap.Explainer(
                model.predict_proba,
                masker,
                algorithm="permutation",
                feature_names=list(getattr(X, "columns", range(feature_count))),
            )
            explanation = explainer(explain_X, max_evals=actual_max_evals)
            values = np.asarray(explanation.values)
            if values.ndim == 3:
                values = values[:, :, 1]
            importance = np.mean(np.abs(values), axis=0)
            order = np.argsort(-importance, kind="stable")
            ranking = np.empty(feature_count, dtype=float)
            ranking[order] = np.arange(1, feature_count + 1)
            ranking_vectors.append(ranking)
            top_features = set(order[: min(10, feature_count)].tolist())
            top_feature_sets.append(top_features)
            appearances.update(top_features)

    if not ranking_vectors:
        raise ValueError("No SHAP rankings were produced.")
    pair_jaccards = [
        len(left & right) / len(left | right)
        for index, left in enumerate(top_feature_sets)
        for right in top_feature_sets[index + 1 :]
        if left | right
    ]
    pair_correlations = [
        float(spearmanr(left, right).statistic)
        for index, left in enumerate(ranking_vectors)
        for right in ranking_vectors[index + 1 :]
    ]
    probability_summary = {
        row: {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
        }
        for row, scores in probability_runs.items()
    }
    uncertain_rows = [
        row
        for row, summary in probability_summary.items()
        if abs(summary["mean"] - threshold) <= near_threshold_margin
        or summary["std"] >= disagreement_std_threshold
    ]
    names = list(getattr(X, "columns", [f"sensor_{i}" for i in range(feature_count)]))
    return {
        "top10_jaccard_mean": float(np.mean(pair_jaccards)) if pair_jaccards else 1.0,
        "spearman_rank_correlation_mean": (
            float(np.nanmean(pair_correlations)) if pair_correlations else 1.0
        ),
        "appearance_frequency": {
            str(names[index]): appearances[index] / len(top_feature_sets)
            for index in range(feature_count)
            if appearances[index]
        },
        "uncertain_rows": uncertain_rows,
        "prediction_summary": probability_summary,
        "n_explanations": len(ranking_vectors),
    }
