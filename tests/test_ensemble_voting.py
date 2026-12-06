import pandas as pd
import pytest

from tree_species.evaluation.ensemble_voting import (
    compare,
    ensemble,
    format_comparison,
    model_name,
    read_predictions,
)
from tree_species.features.pixels import CLASSES


def _write(path, rows):
    """rows: (id, target, {class: probability}) -> a stand_evaluation mean_proba CSV."""
    records = []
    for stand_id, target, probs in rows:
        scores = {f"score_{c}": probs.get(c, 0.0) for c in CLASSES}
        predicted = max(probs, key=probs.get)
        records.append({"id": stand_id, "target": target, "n_pixels": 5, "predicted": predicted})
        records[-1].update(scores)
    pd.DataFrame(records).to_csv(path, index=False)
    return path


@pytest.fixture
def three_models(tmp_path):
    # Stand 1 (MA): two models lean KS a little, one is sure of MA
    #   -> hard KS (2 votes), soft MA (mean MA 0.6 > KS 0.4)
    # Stand 2 (KS): everyone says KS
    # Stand 3 (LV): only in models a and b, so it is left out
    a = _write(tmp_path / "a_mean_proba_stand_predictions_val.csv", [
        (1, "MA", {"MA": 0.4, "KS": 0.6}),
        (2, "KS", {"KS": 0.9, "MA": 0.1}),
        (3, "LV", {"LV": 1.0}),
    ])
    b = _write(tmp_path / "b_mean_proba_stand_predictions_val.csv", [
        (1, "MA", {"MA": 0.4, "KS": 0.6}),
        (2, "KS", {"KS": 0.7, "MA": 0.3}),
        (3, "LV", {"LV": 1.0}),
    ])
    c = _write(tmp_path / "c_mean_proba_stand_predictions_val.csv", [
        (2, "KS", {"KS": 0.8, "MA": 0.2}),
        (1, "MA", {"MA": 1.0}),
    ])
    return [a, b, c]


def test_soft_and_hard_ensembles(three_models):
    tables = read_predictions(three_models)
    names = list(tables)

    stands = ensemble(tables).set_index("id")

    assert names == ["a", "b", "c"]
    assert list(stands.index) == [1, 2]
    assert (stands.loc[1, "soft"], stands.loc[1, "hard"]) == ("MA", "KS")
    assert stands.loc[1, "hard_votes"] == 2
    assert stands.loc[1, "soft_probability"] == 0.6
    assert (stands.loc[2, "soft"], stands.loc[2, "hard"]) == ("KS", "KS")

    result = compare(stands.reset_index(), names)
    assert result["summary"]["soft"]["accuracy"] == 1.0
    assert result["summary"]["hard"]["accuracy"] == 0.5
    assert result["summary"]["c"]["accuracy"] == 1.0
    assert result["disagreement"]["disagree_soft_right"] == 1
    assert "soft voting is better" in format_comparison(result, names, "val stands")


def test_hard_tie_goes_to_higher_mean_probability(tmp_path):
    a = _write(
        tmp_path / "a_mean_proba_stand_predictions_val.csv", [(1, "MA", {"KS": 0.55, "MA": 0.45})]
    )
    b = _write(
        tmp_path / "b_mean_proba_stand_predictions_val.csv", [(1, "MA", {"MA": 0.9, "KS": 0.1})]
    )

    stands = ensemble(read_predictions([a, b]))

    assert stands.loc[0, "hard"] == "MA"


def test_rejects_majority_files_and_mismatched_targets(tmp_path, three_models):
    majority = tmp_path / "a_majority_stand_predictions_val.csv"
    majority.write_text(three_models[0].read_text())
    with pytest.raises(ValueError, match="majority"):
        read_predictions([majority, three_models[1]])

    other = _write(tmp_path / "d_mean_proba_stand_predictions_val.csv", [(1, "KU", {"KU": 1.0})])
    with pytest.raises(ValueError, match="different true classes"):
        ensemble(read_predictions([three_models[0], other]))


def test_model_name_strips_the_file_suffix():
    from pathlib import Path

    path = Path("temporal_20261110T195012_9f6280b5_mean_proba_stand_predictions_val.csv")
    assert model_name(path) == "temporal_20261110T195012_9f6280b5"
