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
