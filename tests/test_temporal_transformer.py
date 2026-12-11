import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tree_species.features.pixels import CLASSES  # noqa: E402
from tree_species.models.temporal_transformer import build_temporal_transformer  # noqa: E402


def _encoded(n=5, dates=6, bands=14, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, dates, bands, 3), np.float32)
    x[..., 0] = rng.normal(size=(n, dates, bands))
    x[..., 1] = 1.0
    x[..., 2] = np.linspace(0, 1, dates)[None, :, None]
    return x


def test_output_is_one_logit_per_class():
    model = build_temporal_transformer((6, 14, 3)).eval()

    logits = model(torch.from_numpy(_encoded()))

    assert logits.shape == (5, len(CLASSES))
    assert torch.isfinite(logits).all()


def test_cloudy_dates_do_not_change_the_prediction():
    model = build_temporal_transformer((6, 14, 3)).eval()
    x = _encoded(n=1)
    x[0, [1, 4], :, 0] = 0.0  # cloudy: value 0, mask 0
    x[0, [1, 4], :, 1] = 0.0
    changed = x.copy()
    changed[0, [1, 4], :, 0] = 99.0  # what the cloudy cells hold must not matter

    with torch.no_grad():
        a = model(torch.from_numpy(x))
        b = model(torch.from_numpy(changed))

    torch.testing.assert_close(a, b)


def test_pixel_without_clear_dates_gives_finite_logits():
    model = build_temporal_transformer((6, 14, 3)).eval()
    x = _encoded(n=2)
    x[0, :, :, 0] = 0.0
    x[0, :, :, 1] = 0.0

    with torch.no_grad():
        logits = model(torch.from_numpy(x))

    assert torch.isfinite(logits).all()


def test_rejects_wrong_input_shape():
    with pytest.raises(ValueError, match="dates, bands, 3"):
        build_temporal_transformer((6, 14))


def test_sentinel1_on_cloudy_sentinel2_dates_is_used():
    # 14 Sentinel-2 bands + VV, VH; dates 1 and 4 are cloudy for Sentinel-2 only
    model = build_temporal_transformer((6, 16, 3)).eval()
    x = _encoded(n=1, bands=16)
    x[0, [1, 4], :14, 0] = 0.0
    x[0, [1, 4], :14, 1] = 0.0
    changed = x.copy()
    changed[0, [1, 4], 14:, 0] += 3.0  # different radar values on the cloudy dates

    with torch.no_grad():
        a = model(torch.from_numpy(x))
        b = model(torch.from_numpy(changed))

    assert not torch.allclose(a, b)


def test_missing_bands_do_not_change_the_prediction():
    model = build_temporal_transformer((6, 16, 3)).eval()
    x = _encoded(n=1, bands=16)
    x[0, [1, 4], :14, 0] = 0.0
    x[0, [1, 4], :14, 1] = 0.0
    changed = x.copy()
    changed[0, [1, 4], :14, 0] = 99.0  # what the missing cells hold must not matter

    with torch.no_grad():
        a = model(torch.from_numpy(x))
        b = model(torch.from_numpy(changed))

    torch.testing.assert_close(a, b)


def test_checkpoints_without_band_mask_inputs_still_load():
    from tree_species.models.temporal_transformer import temporal_transformer_from_state_dict

    old = build_temporal_transformer((6, 14, 3), band_mask_input=False).eval()
    new = build_temporal_transformer((6, 14, 3)).eval()
    assert old.embed[0].in_features == 14 and new.embed[0].in_features == 28

    loaded = temporal_transformer_from_state_dict((6, 14, 3), old.state_dict()).eval()
    x = torch.from_numpy(_encoded())
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), old(x))
    assert not loaded.band_mask_input
