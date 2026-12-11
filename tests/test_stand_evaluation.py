import numpy as np
import pandas as pd
import pytest

from tree_species.evaluation.stand_evaluation import (
    STAND_METRICS_DIR,
    aggregate_to_stands,
    default_output_dir,
    stand_metrics,
)
from tree_species.features.pixels import CLASSES


def _proba(*rows: dict[str, float]) -> np.ndarray:
    out = np.zeros((len(rows), len(CLASSES)))
    for i, row in enumerate(rows):
        for name, value in row.items():
            out[i, CLASSES.index(name)] = value
    return out


def test_mean_proba_and_majority_can_disagree():
    labels = pd.DataFrame({"id": [1, 1, 1, 2], "target": ["MA", "MA", "MA", "KS"]})
    probabilities = _proba(
        {"MA": 0.4, "KS": 0.6},
        {"MA": 0.4, "KS": 0.6},
        {"MA": 1.0},
        {"KS": 0.9, "MA": 0.1},
    )

    soft = aggregate_to_stands(labels, probabilities, "mean_proba").set_index("id")
    hard = aggregate_to_stands(labels, probabilities, "majority").set_index("id")

    assert soft.loc[1, "predicted"] == "MA"  # mean MA 0.6 > KS 0.4
    assert hard.loc[1, "predicted"] == "KS"  # two of three pixels vote KS
    assert soft.loc[1, "n_pixels"] == 3
    assert list(soft["target"]) == ["MA", "KS"]
    assert (soft["predicted"] == hard["predicted"]).loc[2]


def test_majority_tie_goes_to_higher_mean_probability():
    labels = pd.DataFrame({"id": [1, 1], "target": ["MA", "MA"]})
    probabilities = _proba({"KS": 0.55, "MA": 0.45}, {"MA": 0.9, "KS": 0.1})

    stands = aggregate_to_stands(labels, probabilities, "majority")

    assert stands.loc[0, "predicted"] == "MA"


def test_aggregate_rejects_stand_with_mixed_targets():
    labels = pd.DataFrame({"id": [1, 1], "target": ["MA", "KS"]})
    with pytest.raises(ValueError, match="different targets"):
        aggregate_to_stands(labels, _proba({"MA": 1}, {"MA": 1}))


def test_stand_metrics_ignores_absent_classes_in_macro_average():
    y_true = ["MA", "MA", "KS", "KS"]
    y_pred = ["MA", "KS", "KS", "KS"]

    summary, per_class, matrix = stand_metrics(y_true, y_pred)

    assert summary["accuracy"] == pytest.approx(0.75)
    ma_f1 = 2 * 1.0 * 0.5 / 1.5
    ks_f1 = 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0)
    assert summary["macro_f1"] == pytest.approx((ma_f1 + ks_f1) / 2)
    assert list(per_class.index) == list(CLASSES)
    assert per_class.loc["MUU", "support"] == 0
    assert per_class.loc["KS", "predicted"] == 3
    assert matrix.loc["MA", "KS"] == 1


def test_stand_metrics_reports_cohens_kappa():
    y_true = ["MA", "MA", "KS", "KS"]
    y_pred = ["MA", "KS", "KS", "KS"]

    summary, _, _ = stand_metrics(y_true, y_pred)

    # observed agreement 0.75, chance agreement (2*1 + 2*3) / 16 = 0.5
    assert summary["kappa"] == pytest.approx((0.75 - 0.5) / (1 - 0.5))


def test_default_output_dir_is_one_folder_per_model():
    path = default_output_dir("outputs/models/tempcnn_20261208T101010_abcd1234.keras")

    assert path == STAND_METRICS_DIR / "tempcnn_20261208T101010_abcd1234"


def test_stand_metrics_macro_f1_without_muu_still_counts_muu_errors():
    y_true = ["MA", "MA", "KS", "MUU"]
    y_pred = ["MA", "MA", "KS", "MA"]

    summary, _, _ = stand_metrics(y_true, y_pred)

    ma_f1 = 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0)  # the MUU stand is a false positive for MA
    assert summary["macro_f1_no_muu"] == pytest.approx((ma_f1 + 1.0) / 2)
    assert summary["macro_f1"] == pytest.approx((ma_f1 + 1.0 + 0.0) / 3)
