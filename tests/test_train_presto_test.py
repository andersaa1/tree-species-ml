import numpy as np
import pytest

from tree_species.data.pixels import BANDS
from tree_species.models.train_presto_test import (
    MISSING_CHANNELS,
    NDVI_CHANNEL,
    S2_CHANNELS,
    fill_missing_months,
    month_axis,
    presto_inputs,
)

DATES = ("2025-01-31", "2025-02-10", "2025-02-20", "2025-04-01", "2025-04-11")


def test_fill_missing_months_interpolates_and_extends_edges():
    x = np.array([np.nan, 1, np.nan, np.nan, 4, np.nan], dtype=np.float32)[None, :, None]

    filled = fill_missing_months(x)

    np.testing.assert_allclose(filled.ravel(), [1, 1, 2, 3, 4, 4])


def test_fill_missing_months_sets_never_observed_values_to_zero():
    filled = fill_missing_months(np.full((1, 3, 1), np.nan, dtype=np.float32))

    np.testing.assert_array_equal(filled.ravel(), [0, 0, 0])


def test_month_axis_fills_months_without_dates():
    months, date_month = month_axis(DATES)

    assert [str(m) for m in months] == ["2025-01", "2025-02", "2025-03", "2025-04"]
    np.testing.assert_array_equal(date_month, [0, 1, 1, 3, 3])


def test_presto_inputs_takes_monthly_medians_and_maps_bands():
    X = np.full((1, len(DATES), len(BANDS)), np.nan, dtype=np.float32)
    X[0, 1] = 0.1  # February: median of 0.1 and 0.3
    X[0, 2] = 0.3
    X[0, 3, :] = 0.5  # April
    X[0, 3, BANDS.index("B8")] = 0.6
    X[0, 3, BANDS.index("B4")] = 0.2

    x, start_month, n_months = presto_inputs(X, DATES, BANDS)

    assert (start_month, n_months, x.shape) == (0, 4, (1, 4, 17))
    b2 = S2_CHANNELS["B2"]
    # January before the first value takes February's; March is halfway to April
    np.testing.assert_allclose(x[0, :, b2], [0.2, 0.2, 0.35, 0.5])
    assert x[0, 3, NDVI_CHANNEL] == pytest.approx((0.6 - 0.2) / (0.6 + 0.2))
    assert not x[:, :, list(MISSING_CHANNELS)].any()
