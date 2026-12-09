import numpy as np
import pytest

from tree_species.evaluation.predict_estonia_stands import (
    PREDICTION_COLUMNS,
    _accumulate,
    _stand_table,
    output_path,
)
from tree_species.features.pixels import CLASSES


def test_stand_predictions_average_probabilities_across_batches():
    totals = {}
    _accumulate(
        totals,
        np.array([10, 10, 20]),
        np.array(
            [
                [0.8, 0.2, 0, 0, 0, 0, 0],
                [0.2, 0.8, 0, 0, 0, 0, 0],
                [0, 0.9, 0.1, 0, 0, 0, 0],
            ]
        ),
    )
    _accumulate(
        totals,
        np.array([10]),
        np.array([[0.7, 0.3, 0, 0, 0, 0, 0]]),
    )

    stands = _stand_table(totals).set_index("id")

    assert list(stands.columns) == list(PREDICTION_COLUMNS[1:])
    assert stands.loc[10, "n_pixels"] == 3
    assert stands.loc[10, "predicted"] == CLASSES[0]
    assert stands.loc[10, "score_MA"] == pytest.approx(0.5666667)
    assert stands.loc[20, "n_pixels"] == 1
    assert stands.loc[20, "predicted"] == CLASSES[1]


def test_accumulate_rejects_non_probability_outputs():
    with pytest.raises(ValueError, match="sum to 1"):
        _accumulate({}, np.array([1]), np.array([[0.5] * len(CLASSES)]))


def test_prediction_filename_uses_model_stem_and_estonia_suffix(tmp_path):
    model_path = tmp_path / "pseudo_image_estonia_20261207T010237_c763c0dd.keras"

    assert output_path(model_path, tmp_path).name == (
        "pseudo_image_estonia_20261207T010237_c763c0dd_"
        "mean_proba_stand_predictions_estonia.csv"
    )
