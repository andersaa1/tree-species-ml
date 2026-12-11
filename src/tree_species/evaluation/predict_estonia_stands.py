"""Predict one mean-probability class per stand across all Estonia pixel tiles."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tree_species.data.pixels import (
    BANDS,
    DATES_FILENAME,
    PIXEL_FILENAME,
    _read_tile,
    common_bands,
)
from tree_species.evaluation.stand_evaluation import load_predictor
from tree_species.features.pixels import CLASSES, BandScaler, encode_pixels
from tree_species.models.train_cnn_estonia import ESTONIA_CNN_MODELS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT.parent / "data" / "processed" / "cnn2d_pixels_estonia"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
BATCH_SIZE = 256
LABEL_COLUMNS = ("id", "x", "y")
PREDICTION_COLUMNS = (
    "x",
    "y",
    "n_pixels",
    "predicted",
    *(f"score_{class_name}" for class_name in CLASSES),
)


def _read_model_preprocessing(model_path: Path) -> tuple[dict[str, Any], BandScaler]:
    """Load and validate the date axis, bands, and scaler saved with a trained model."""
    if model_path.suffix.lower() == ".keras":
        metadata_path = model_path.with_name(f"{model_path.stem}_metadata.json")
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Missing training metadata {metadata_path}; inference requires the "
                "metadata saved with the Estonia-wide model"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model_name") not in ESTONIA_CNN_MODELS:
            raise ValueError(
                f"{model_path} is not a supported Estonia CNN model "
                f"(expected one of {ESTONIA_CNN_MODELS})"
            )
    elif model_path.suffix.lower() == ".pt":
        import torch

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        if checkpoint.get("model_name") != "temporal_transformer":
            raise ValueError(
                f"{model_path} is not a temporal_transformer checkpoint "
                "(only this .pt architecture is supported)"
            )
        metadata = checkpoint
    else:
        raise ValueError(f"Expected a .keras or temporal-transformer .pt model, got {model_path}")

    required = ("classes", "dates", "scaler_mean", "scaler_std", "input_shape")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"Model metadata {model_path} is missing: {', '.join(missing)}")
    if tuple(metadata["classes"]) != CLASSES:
        raise ValueError(f"Model classes {metadata['classes']} do not match {CLASSES}")

    if model_path.suffix.lower() == ".keras" and "bands" not in metadata:
        raise ValueError(f"Model metadata {model_path} is missing bands")
    # Temporal-transformer checkpoints from before Sentinel-1 do not list their bands; they
    # were all trained on the 14 Sentinel-2 bands
    bands = tuple(metadata.get("bands", BANDS))

    dates = tuple(str(date) for date in metadata["dates"])
    expected_shape = (len(dates), len(bands), 3)
    if tuple(metadata["input_shape"]) != expected_shape:
        raise ValueError(
            f"Model input shape {metadata['input_shape']} does not match {expected_shape}"
        )

    mean = np.asarray(metadata["scaler_mean"], dtype=np.float32)
    std = np.asarray(metadata["scaler_std"], dtype=np.float32)
    if (
        mean.shape != (len(bands),)
        or std.shape != (len(bands),)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError(f"Model metadata {model_path} has invalid band scaler values")

    return {"dates": dates, "bands": bands}, BandScaler(mean=mean, std=std)


def _tile_directories(processed_dir: Path) -> list[Path]:
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed pixel directory does not exist: {processed_dir}")
    tiles = sorted(
        path
        for path in processed_dir.iterdir()
        if path.is_dir()
        and not path.name.endswith(".partial")
        and (path / PIXEL_FILENAME).is_file()
    )
    if not tiles:
        raise ValueError(f"No tile folders with {PIXEL_FILENAME} found in {processed_dir}")
    return tiles


def _dataset_dates(tile_dirs: list[Path]) -> tuple[str, ...]:
    dates: set[str] = set()
    for tile_dir in tile_dirs:
        path = tile_dir / DATES_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"Missing date file {path}")
        dates.update(pd.read_csv(path, encoding="utf-8-sig")["date"].astype(str))
    return tuple(sorted(dates))


def _accumulate(
    totals: dict[Any, tuple[np.ndarray, float, float, int]],
    stand_ids: np.ndarray,
    coordinates: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.shape != (len(stand_ids), 2) or not np.isfinite(coordinates).all():
        raise ValueError(f"Pixel coordinates must have shape ({len(stand_ids)}, 2) and be finite")
    if probabilities.shape != (len(stand_ids), len(CLASSES)):
        raise ValueError(
            f"Model returned probabilities with shape {probabilities.shape}; "
            f"expected ({len(stand_ids)}, {len(CLASSES)})"
        )
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < -1e-6).any()
        or (probabilities > 1 + 1e-6).any()
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("Model outputs must be finite class probabilities that sum to 1")

    stand_ids_unique, inverse = np.unique(stand_ids, return_inverse=True)
    sums = np.zeros((len(stand_ids_unique), len(CLASSES)), dtype=np.float64)
    np.add.at(sums, inverse, probabilities)
    coordinate_sums = np.zeros((len(stand_ids_unique), 2), dtype=np.float64)
    np.add.at(coordinate_sums, inverse, coordinates)
    counts = np.bincount(inverse)
    for stand_id, score_sum, (x_sum, y_sum), count in zip(
        stand_ids_unique, sums, coordinate_sums, counts, strict=True
    ):
        if stand_id in totals:
            previous_sum, previous_x, previous_y, previous_count = totals[stand_id]
            totals[stand_id] = (
                previous_sum + score_sum,
                previous_x + x_sum,
                previous_y + y_sum,
                previous_count + int(count),
            )
        else:
            totals[stand_id] = (score_sum, x_sum, y_sum, int(count))


def _stand_table(totals: dict[Any, tuple[np.ndarray, float, float, int]]) -> pd.DataFrame:
    rows = []
    for score_sum, x_sum, y_sum, n_pixels in totals.values():
        scores = score_sum / n_pixels
        row = {
            "x": x_sum / n_pixels,
            "y": y_sum / n_pixels,
            "n_pixels": n_pixels,
            "predicted": CLASSES[int(scores.argmax())],
        }
        row.update(
            {
                f"score_{class_name}": score
                for class_name, score in zip(CLASSES, scores, strict=True)
            }
        )
        rows.append(row)
    if not rows:
        raise ValueError("No pixel predictions were produced")
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS).sort_values(
        ["x", "y"]
    ).reset_index(drop=True)


def predict_estonia_stands(
    model_path: str | Path,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    *,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Predict all unique pixels and return one mean-probability row per stand."""
    model_path, processed_dir = Path(model_path), Path(processed_dir)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {model_path}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    preprocessing, scaler = _read_model_preprocessing(model_path)
    tiles = _tile_directories(processed_dir)
    dates = _dataset_dates(tiles)
    if dates != preprocessing["dates"]:
        raise ValueError(
            "Processed tile dates do not match the model metadata; "
            "the model requires its training date axis"
        )
    bands = common_bands(processed_dir, [tile.name for tile in tiles])
    if bands != preprocessing["bands"]:
        raise ValueError(
            f"Processed tile bands {bands} do not match the model's {preprocessing['bands']}; "
            "use the tiles the model was trained on (e.g. cnn2d_pixels_estonia_s1 for Sentinel-1)"
        )

    predict = load_predictor(model_path)
    totals: dict[Any, tuple[np.ndarray, float, float, int]] = {}
    seen_pixels: set[tuple[Any, Any, Any]] = set()
    date_positions = {date: index for index, date in enumerate(dates)}
    predicted_pixels = 0

    for tile_dir in tiles:
        raw_tile, labels, tile_dates = _read_tile(tile_dir)
        missing_columns = sorted(set(LABEL_COLUMNS).difference(labels.columns))
        if missing_columns:
            raise ValueError(
                f"{tile_dir} labels are missing columns: {', '.join(missing_columns)}"
            )
        for column in LABEL_COLUMNS:
            labels[column] = pd.to_numeric(labels[column], errors="raise")
        if labels[list(LABEL_COLUMNS)].isna().any().any():
            raise ValueError(f"{tile_dir} labels contain missing ids or pixel coordinates")

        tile_date_positions = [date_positions[date] for date in tile_dates]
        for start in range(0, len(labels), batch_size):
            stop = min(start + batch_size, len(labels))
            label_batch = labels.iloc[start:stop]
            keep_rows = []
            for offset, (stand_id, x, y) in enumerate(
                label_batch.loc[:, list(LABEL_COLUMNS)].itertuples(index=False, name=None)
            ):
                key = (stand_id, x, y)
                if key not in seen_pixels:
                    seen_pixels.add(key)
                    keep_rows.append(start + offset)
            if not keep_rows:
                continue

            raw_batch = np.full(
                (len(keep_rows), len(dates), len(bands)), np.nan, dtype=np.float32
            )
            raw_batch[:, tile_date_positions, :] = raw_tile[keep_rows]
            encoded = encode_pixels(raw_batch, dates, scaler)
            probabilities = predict(encoded, batch_size)
            predicted_labels = labels.iloc[keep_rows]
            stand_ids = predicted_labels["id"].to_numpy()
            coordinates = predicted_labels[["x", "y"]].to_numpy(dtype=np.float64)
            _accumulate(totals, stand_ids, coordinates, probabilities)
            predicted_pixels += len(keep_rows)

        print(
            f"{tile_dir.name}: processed through {len(labels):,} pixel rows; "
            f"{predicted_pixels:,} unique pixels predicted total",
            flush=True,
        )

    return _stand_table(totals)


def output_path(model_path: str | Path, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Build the standard Estonia-wide prediction filename from the model stem."""
    return Path(output_dir) / (
        f"{Path(model_path).stem}_mean_proba_stand_predictions_estonia.csv"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path", type=Path, required=True, help=".keras or temporal .pt model"
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args(argv)

    predictions = predict_estonia_stands(
        args.model_path,
        args.processed_dir,
        batch_size=args.batch_size,
    )
    destination = output_path(args.model_path, args.output_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as file:
        predictions.to_csv(file, index=False)
    print(f"Saved {len(predictions):,} stand predictions to {destination}")


if __name__ == "__main__":
    main()
