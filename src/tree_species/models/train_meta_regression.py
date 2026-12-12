"""L2-regularised logistic regression as a stacking meta-model over base-model stand features.

The features are standardised (fitted on the training stands only) before the regression, so one
alpha penalises every feature alike. ``alpha`` is the inverse of sklearn's ``C``: sklearn minimises

    sum over stands of log-loss  +  alpha / 2 * ||w||^2

so the penalty is weighed against the *sum* of the stand losses: the same alpha regularises less
when there are more training stands.
"""

from typing import Any

import numpy as np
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


def out_of_fold_proba(
    features: np.ndarray,
    labels: np.ndarray,
    alpha: float = 1.0,
    class_weight: str | None = None,
    folds: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities of every stand from a model fitted on the other folds (no tuning).

    Returns (probabilities (N, n_classes), classes). A fold whose training part lacks a class
    gets probability 0 for it.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    smallest = min(np.sum(labels == c) for c in classes)
    splitter = StratifiedKFold(n_splits=min(folds, max(2, smallest)), shuffle=True,
                               random_state=seed)
    proba = np.zeros((len(labels), len(classes)))
    for train, held_out in splitter.split(features, labels):
        model = fit_meta_model(features[train], labels[train], alpha, class_weight)
        columns = np.searchsorted(classes, model.classes_)
        proba[np.ix_(held_out, columns)] = model.predict_proba(features[held_out])
    return proba, classes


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
