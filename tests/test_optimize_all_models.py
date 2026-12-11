import numpy as np
import pandas as pd
import pytest

from tree_species.features.pixels import CLASSES
from tree_species.models import optimize_all_models as oam


def _split(n: int, seed: int = 0) -> oam.Split:
    rng = np.random.default_rng(seed)
    ids = np.arange(n) // 5  # 5 pixels per stand, one class per stand
    y = rng.integers(0, len(CLASSES), ids.max() + 1)[ids]
    labels = pd.DataFrame({"id": ids, "target": np.asarray(CLASSES)[y]})
    return oam.Split(rng.random((n, 4, 3)).astype(np.float32), y, labels)


def test_jobs_cover_every_model_with_both_balancing_modes():
    assert len(oam.JOBS) == 8
    assert {model for model, _ in oam.JOBS} == set(oam.MODELS)
    for model in oam.MODELS:
        assert [b for m, b in oam.JOBS if m == model] == list(oam.BALANCING)


def test_config_defines_every_model():
    for model in oam.MODELS:
        assert set(oam.load_search_space(oam.CONFIG_FILE, model)) == set(oam.TUNED)


@pytest.mark.parametrize("in_memory", [True, False])
def test_shuffled_epoch_uses_every_row_once(in_memory, monkeypatch):
    monkeypatch.setattr(oam, "BLOCK_ROWS", 7)
    monkeypatch.setattr(oam, "BLOCKS_PER_BUFFER", 3)
    split = _split(100)
    rows = []
    for raw, r in oam.train_batches(split, 16, np.random.default_rng(0), None, in_memory):
        np.testing.assert_array_equal(raw, split.X[r])
        rows.append(r)
    rows = np.concatenate(rows)
    assert sorted(rows.tolist()) == list(range(100))
    assert rows.tolist() != list(range(100))


@pytest.mark.parametrize("in_memory", [True, False])
def test_oversampled_epoch_keeps_its_length_and_raw_rows(in_memory, monkeypatch):
    monkeypatch.setattr(oam, "BLOCK_ROWS", 7)
    split = _split(100)
    factors = np.ones(len(CLASSES))
    factors[0] = 4.0
    batches = list(oam.train_batches(split, 16, np.random.default_rng(0), factors, in_memory))
    for raw, r in batches:
        np.testing.assert_array_equal(raw, split.X[r])
    assert sum(len(r) for _, r in batches) == 100


def test_eval_batches_keep_order(monkeypatch):
    monkeypatch.setattr(oam, "EVAL_CHUNK_ROWS", 30)
    split = _split(100)
    rows = np.concatenate([r for _, r in oam.eval_batches(split, 8)])
    np.testing.assert_array_equal(rows, np.arange(100))


def test_score_reports_pixel_and_stand_metrics():
    split = _split(50)
    probabilities = np.eye(len(CLASSES))[split.y].astype(np.float32)

    values, result = oam.score(split, probabilities)

    for metric in oam.METRICS:
        assert values[metric] == pytest.approx(1.0)
    assert values["pixel_n"] == 50
    assert result["summary"]["n_stands"] == split.labels["id"].nunique()
    assert {f"score_{c}" for c in CLASSES} <= set(result["stands"].columns)


def test_check_rejects_bad_arguments():
    oam.main(["--name", "ok", "--check", "--epochs", "1", "--trials", "1"])
    with pytest.raises(SystemExit):
        oam.main(["--name", "bad name", "--check"])
    with pytest.raises(SystemExit):
        oam.main(["--name", "ok", "--check", "--trials", "0"])
    with pytest.raises(SystemExit):
        oam.main(["--name", "ok", "--check", "--metric", "accuracy"])
