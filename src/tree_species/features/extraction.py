"""Convert Sentinel-2 time series into model-ready stand-level features."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tree_species.data.loading import SPLITS

TIMESERIES_FEATURES = (
    "B2_mean",
    "B3_mean",
    "B4_mean",
    "B5_mean",
    "B6_mean",
    "B7_mean",
    "B8_mean",
    "B8A_mean",
    "B11_mean",
    "B12_mean",
    "NDVI_mean",
    "NDRE_mean",
    "NDMI_mean",
    "NBR_mean",
)
HEIGHT_FEATURES = ("height_mean", "height_median", "height_std", "height_min", "height_max")
AUXILIARY_FEATURES = (*HEIGHT_FEATURES, "soil_majority")
SIGNATURE_FEATURES = (
    "HB_height_index",
    "HB_height_product",
    "HB_structure_ratio",
    "HB_spring_index",
    "HB_autumn_ndre",
    "KS_moisture_index",
    "KU_winter_index",
    "KU_autumn_index",
    "LM_autumn_index",
    "LV_july_index",
    "LV_july_swir_index",
    "MA_spring_nir",
    "NDVI_change_spring",
    "NDVI_change_summer",
    "NDVI_change_autumn",
    "NDRE_change_autumn",
    "NDMI_change_autumn",
    "NBR_change_autumn",
)


@dataclass(frozen=True)
class FeatureSplit:
    """Model inputs, labels, and source stand IDs for one dataset split."""

    features: pd.DataFrame
    target: pd.Series
    ids: pd.Series


def long_to_wide(frame: pd.DataFrame) -> pd.DataFrame:
    """Pivot per-date Sentinel-2 observations into one row per stand."""
    required = {"id", "date_from", "target", *TIMESERIES_FEATURES}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Time-series table is missing required columns: {', '.join(missing)}")
    if frame[["id", "date_from", "target"]].isna().any().any():
        raise ValueError("Time-series table contains missing stand IDs, dates, or targets")
    if frame.groupby("id")["target"].nunique().gt(1).any():
        raise ValueError("Time-series table assigns multiple targets to the same stand")

    normalized = frame.copy()
    normalized["id"] = pd.to_numeric(normalized["id"], errors="raise")
    normalized["date_from"] = pd.to_datetime(
        normalized["date_from"], errors="raise", utc=True
    ).dt.strftime("%Y_%m_%d")
    labels = normalized[["id", "target"]].drop_duplicates("id")
    wide = normalized.pivot_table(
        index="id",
        columns="date_from",
        values=list(TIMESERIES_FEATURES),
        aggfunc="first",
    )
    wide.columns = [f"{feature}_{date}" for feature, date in wide.columns]
    return wide.reset_index().merge(labels, on="id", how="left", validate="one_to_one")


def _safe_mean(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    available = [column for column in columns if column in frame.columns]
    if not available:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return frame[available].mean(axis=1)


def _safe_difference(frame: pd.DataFrame, later: str, earlier: str) -> pd.Series:
    if later not in frame.columns or earlier not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return frame[later] - frame[earlier]


def add_species_signature_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the 18 hand-crafted features documented in the thesis notebook."""
    result = frame.copy()
    result["HB_height_index"] = result["height_max"] + result["height_std"]
    result["HB_height_product"] = result["height_max"] * result["height_std"]
    result["HB_structure_ratio"] = result["height_std"] / (result["height_mean"] + 1)
    result["HB_spring_index"] = _safe_mean(
        result, ["NDVI_mean_2025_05_01", "NDMI_mean_2025_05_01", "NBR_mean_2025_05_01"]
    )
    result["HB_autumn_ndre"] = _safe_mean(
        result, ["NDRE_mean_2025_09_28", "NDRE_mean_2025_10_08", "NDRE_mean_2025_10_18"]
    )
    result["KS_moisture_index"] = _safe_mean(
        result, ["NDMI_mean_2025_09_28", "NDRE_mean_2025_09_28", "B11_mean_2025_09_28"]
    )
    result["KU_winter_index"] = _safe_mean(
        result, ["B11_mean_2025_02_20", "B12_mean_2025_02_20", "NDVI_mean_2025_02_20"]
    )
    result["KU_autumn_index"] = _safe_mean(
        result, ["NDRE_mean_2025_09_28", "NDVI_mean_2025_10_18", "NDMI_mean_2025_09_28"]
    )
    result["LM_autumn_index"] = _safe_mean(
        result,
        [
            "NDRE_mean_2025_09_28",
            "NDVI_mean_2025_09_28",
            "B8_mean_2025_09_28",
            "B7_mean_2025_09_28",
        ],
    )
    result["LV_july_index"] = _safe_mean(
        result,
        ["B6_mean_2025_07_20", "B7_mean_2025_07_20", "B8_mean_2025_07_20", "B8A_mean_2025_07_20"],
    )
    result["LV_july_swir_index"] = _safe_mean(
        result, ["B11_mean_2025_07_20", "B12_mean_2025_07_20"]
    )
    result["MA_spring_nir"] = _safe_mean(
        result,
        ["B8_mean_2025_05_01", "B8A_mean_2025_05_01", "B6_mean_2025_05_01", "NDVI_mean_2025_05_01"],
    )
    result["NDVI_change_spring"] = _safe_difference(
        result, "NDVI_mean_2025_05_21", "NDVI_mean_2025_04_11"
    )
    result["NDVI_change_summer"] = _safe_difference(
        result, "NDVI_mean_2025_07_20", "NDVI_mean_2025_05_21"
    )
    result["NDVI_change_autumn"] = _safe_difference(
        result, "NDVI_mean_2025_10_18", "NDVI_mean_2025_09_08"
    )
    result["NDRE_change_autumn"] = _safe_difference(
        result, "NDRE_mean_2025_10_18", "NDRE_mean_2025_09_08"
    )
    result["NDMI_change_autumn"] = _safe_difference(
        result, "NDMI_mean_2025_10_18", "NDMI_mean_2025_09_08"
    )
    result["NBR_change_autumn"] = _safe_difference(
        result, "NBR_mean_2025_10_18", "NBR_mean_2025_09_08"
    )
    return result


def _prepare_auxiliary_table(auxiliary: pd.DataFrame) -> pd.DataFrame:
    required = {"id", *AUXILIARY_FEATURES}
    missing = sorted(required.difference(auxiliary.columns))
    if missing:
        raise ValueError(f"Auxiliary table is missing required columns: {', '.join(missing)}")
    selected = auxiliary[["id", *AUXILIARY_FEATURES]].copy()
    if selected["id"].isna().any():
        raise ValueError("Auxiliary table contains rows with a missing stand ID")
    selected["id"] = pd.to_numeric(selected["id"], errors="raise")
    duplicate_rows = selected.duplicated("id", keep=False)
    if duplicate_rows.any():
        duplicate_values = selected.loc[duplicate_rows].drop_duplicates()
        if duplicate_values["id"].duplicated().any():
            raise ValueError("Auxiliary table has conflicting rows for a stand ID")
        selected = selected.drop_duplicates("id")
    return selected


def build_feature_splits(
    split_tables: dict[str, pd.DataFrame], auxiliary: pd.DataFrame
) -> dict[str, FeatureSplit]:
    """Create aligned feature matrices and labels for train, validation, and test."""
    missing_splits = set(SPLITS).difference(split_tables)
    if missing_splits:
        raise ValueError(f"Missing dataset splits: {', '.join(sorted(missing_splits))}")

    auxiliary_features = _prepare_auxiliary_table(auxiliary)
    prepared: dict[str, pd.DataFrame] = {}
    for split_name in SPLITS:
        wide = long_to_wide(split_tables[split_name])
        wide = wide.merge(
            auxiliary_features,
            on="id",
            how="left",
            validate="one_to_one",
        )
        prepared[split_name] = add_species_signature_features(wide).assign(__split=split_name)

    combined = pd.concat(prepared.values(), ignore_index=True)
    combined["soil_majority"] = combined["soil_majority"].astype("string").fillna("MISSING")
    combined = pd.get_dummies(
        combined,
        columns=["soil_majority"],
        prefix="soil_majority",
        dtype=float,
    )
    feature_columns = [
        column for column in combined.columns if column not in {"id", "target", "__split"}
    ]

    train_rows = combined["__split"].eq("train")
    all_missing_in_train = combined.loc[train_rows, feature_columns].isna().all()
    feature_columns = [column for column in feature_columns if not all_missing_in_train[column]]

    result: dict[str, FeatureSplit] = {}
    for split_name in SPLITS:
        rows = combined["__split"].eq(split_name)
        section = combined.loc[rows]
        result[split_name] = FeatureSplit(
            features=section[feature_columns].astype(float).reset_index(drop=True),
            target=section["target"].reset_index(drop=True),
            ids=section["id"].reset_index(drop=True),
        )
    return result
