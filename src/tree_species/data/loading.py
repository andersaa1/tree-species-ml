"""Load the pre-split Sentinel-2 tables and remove clear-cut stands."""

from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")
TIMESERIES_COLUMNS = ("id", "date_from", "target", "split")
CLEARCUT_FILENAME = "stands_overlapping_clearcuts_over20pct.csv"


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...], source: Path) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")


def load_split_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load train/val/test Sentinel-2 tables, excluding clear-cut-overlap stands.

    ``data_dir`` is the ``data/4_feature_tables`` directory containing the
    ``Subregion2_{train,val,test}_sentinel2_10day_timeseries.csv`` files.
    These files already carry the spatially grouped split produced upstream;
    this function preserves that assignment and does not randomly re-split it.
    """
    feature_dir = Path(data_dir)
    clearcut_path = feature_dir / CLEARCUT_FILENAME
    clearcuts = pd.read_csv(clearcut_path, encoding="utf-8-sig")
    _require_columns(clearcuts, ("id",), clearcut_path)
    if clearcuts["id"].isna().any():
        raise ValueError(f"{clearcut_path} contains rows with a missing stand id")
    clearcut_ids = set(pd.to_numeric(clearcuts["id"], errors="raise"))

    loaded: dict[str, pd.DataFrame] = {}
    split_ids: dict[str, set[float]] = {}
    for split_name in SPLITS:
        path = feature_dir / f"Subregion2_{split_name}_sentinel2_10day_timeseries.csv"
        frame = pd.read_csv(path, encoding="utf-8-sig")
        _require_columns(frame, TIMESERIES_COLUMNS, path)
        if frame["id"].isna().any():
            raise ValueError(f"{path} contains rows with a missing stand id")
        if frame["target"].isna().any():
            raise ValueError(f"{path} contains rows with a missing target")
        if frame["split"].isna().any():
            raise ValueError(f"{path} contains rows with a missing split")
        frame["id"] = pd.to_numeric(frame["id"], errors="raise")

        unexpected_splits = set(frame["split"].unique()).difference({split_name})
        if unexpected_splits:
            raise ValueError(
                f"{path} contains split values other than {split_name!r}: "
                f"{sorted(unexpected_splits)}"
            )

        frame_ids = set(frame["id"].unique())
        labels_per_stand = frame.groupby("id", dropna=False)["target"].nunique()
        if labels_per_stand.gt(1).any():
            raise ValueError(f"{path} assigns multiple targets to the same stand")

        clean = frame.loc[~frame["id"].isin(clearcut_ids)].copy()
        if clean.empty:
            raise ValueError(f"No stands remain in {path} after clear-cut removal")
        loaded[split_name] = clean.reset_index(drop=True)
        split_ids[split_name] = frame_ids.difference(clearcut_ids)

    for index, split_name in enumerate(SPLITS):
        for other_split in SPLITS[index + 1 :]:
            overlap = split_ids[split_name].intersection(split_ids[other_split])
            if overlap:
                raise ValueError(
                    f"Stand IDs occur in both {split_name} and {other_split}: {sorted(overlap)[:5]}"
                )

    return loaded


def load_auxiliary_table(data_dir: str | Path) -> pd.DataFrame:
    """Load per-stand height and soil attributes used by feature extraction."""
    path = Path(data_dir) / "subregion2_parcel_height_soil.csv"
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = (
        "id",
        "height_mean",
        "height_median",
        "height_std",
        "height_min",
        "height_max",
        "soil_majority",
    )
    _require_columns(frame, required, path)
    if frame["id"].isna().any():
        raise ValueError(f"{path} contains rows with a missing stand id")
    frame["id"] = pd.to_numeric(frame["id"], errors="raise")
    return frame
