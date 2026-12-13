"""L2-regularised logistic regression as a stacking meta-model over base-model stand features.

The features are standardised (fitted on the training stands only) before the regression, so one
alpha penalises every feature alike. ``alpha`` is the inverse of sklearn's ``C``: sklearn minimises

    sum over stands of log-loss  +  alpha / 2 * ||w||^2

so the penalty is weighed against the *sum* of the stand losses: the same alpha regularises less
when there are more training stands. select_alpha chooses alpha from a grid by stratified k-fold
cross-validation on the training stands.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def make_meta_model(alpha: float = 1.0, class_weight: str | None = None) -> Pipeline:
    """StandardScaler + multinomial logistic regression with L2 penalty ``alpha`` (C = 1/alpha)."""
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    # scikit-learn 1.10 replaced C by alpha = 1 / C (same model); older versions only know C
    strength = {"alpha": alpha} if "alpha" in LogisticRegression().get_params() else {"C": 1 / alpha}
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(**strength, class_weight=class_weight, max_iter=5000),
    )


def fit_meta_model(
    features: np.ndarray, labels: np.ndarray, alpha: float = 1.0, class_weight: str | None = None
) -> Pipeline:
    return make_meta_model(alpha, class_weight).fit(features, labels)


def stratified_folds(labels: np.ndarray, folds: int = 5, seed: int = 0
                     ) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train rows, held-out rows) of stratified folds; fewer folds if a class has fewer stands."""
    labels = np.asarray(labels)
    smallest = min(np.sum(labels == c) for c in np.unique(labels))
    splitter = StratifiedKFold(n_splits=min(folds, max(2, smallest)), shuffle=True,
                               random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def _fold_proba(features: np.ndarray, labels: np.ndarray, train: np.ndarray,
                held_out: np.ndarray, alpha: float, class_weight: str | None,
                classes: np.ndarray) -> np.ndarray:
    """Probabilities of the held-out rows (columns in ``classes`` order) from a fit on train."""
    model = fit_meta_model(features[train], labels[train], alpha, class_weight)
    proba = np.zeros((len(held_out), len(classes)))
    proba[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(features[held_out])
    return proba


def out_of_fold_proba(
    features: np.ndarray,
    labels: np.ndarray,
    alpha: float = 1.0,
    class_weight: str | None = None,
    folds: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities of every stand from a model fitted on the other folds.

    Returns (probabilities (N, n_classes), classes). A fold whose training part lacks a class
    gets probability 0 for it.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    proba = np.zeros((len(labels), len(classes)))
    for train, held_out in stratified_folds(labels, folds, seed):
        proba[held_out] = _fold_proba(features, labels, train, held_out, alpha, class_weight,
                                      classes)
    return proba, classes


def select_alpha(
    features: np.ndarray,
    labels: np.ndarray,
    alphas: list[float],
    score: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    class_weight: str | None = None,
    folds: int = 5,
    seed: int = 0,
    n_jobs: int = 1,
) -> tuple[float, pd.DataFrame, np.ndarray, np.ndarray]:
    """Choose alpha by stratified k-fold cross-validation on (features, labels).

    Every alpha is scored on the same folds. ``score(y_true, proba, classes)`` (higher is
    better) is computed once on the out-of-fold predictions of all rows pooled, which is steadier
    than averaging folds when a class has only a few rows; the per-fold mean and std are reported
    beside it. A tie goes to the larger alpha (the simpler model).

    Returns (best alpha, table of every alpha's scores, out-of-fold probabilities at the best
    alpha, classes).
    """
    from joblib import Parallel, delayed

    labels = np.asarray(labels)
    classes = np.unique(labels)
    alphas = sorted({float(a) for a in alphas})
    if not alphas or min(alphas) <= 0:
        raise ValueError(f"alphas must be positive, got {alphas}")
    splits = stratified_folds(labels, folds, seed)
    tasks = [(a, train, held_out) for a in alphas for train, held_out in splits]
    fold_probas = Parallel(n_jobs=n_jobs)(
        delayed(_fold_proba)(features, labels, train, held_out, a, class_weight, classes)
        for a, train, held_out in tasks
    )
    oof = {a: np.zeros((len(labels), len(classes))) for a in alphas}
    for (a, _, held_out), proba in zip(tasks, fold_probas, strict=True):
        oof[a][held_out] = proba

    rows = []
    for a in alphas:
        per_fold = [score(labels[h], oof[a][h], classes) for _, h in splits]
        rows.append({"alpha": a, "score": score(labels, oof[a], classes),
                     "fold_mean": float(np.mean(per_fold)), "fold_std": float(np.std(per_fold)),
                     **{f"fold_{i + 1}": s for i, s in enumerate(per_fold)}})
    table = pd.DataFrame(rows)
    best = float(table.loc[table["score"] >= table["score"].max() - 1e-12, "alpha"].max())
    table["chosen"] = table["alpha"] == best
    return best, table, oof[best], classes


# Older interface, used by notebooks/test_ensambling.ipynb


def scale_training_data(predictions: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    return scaler.fit_transform(predictions), scaler


def train_model(predictions: np.ndarray, labels: np.ndarray, alpha: float = 1.0
                ) -> tuple[LogisticRegression, StandardScaler]:
    model = fit_meta_model(predictions, labels, alpha)
    return model[-1], model[0]


def get_test_results(lr: LogisticRegression, scaler: StandardScaler,
                     test_predictions: np.ndarray, test_labels: np.ndarray) -> dict[str, Any]:
    pred_classes = lr.predict(scaler.transform(test_predictions))
    # sklearn takes (y_true, y_pred); the other order swaps precision and recall
    report = classification_report(test_labels, pred_classes, output_dict=True, zero_division=0)
    report["kappa"] = cohen_kappa_score(test_labels, pred_classes)
    return report
