"""Smoke test: fine-tune pretrained Presto on the Subregion 2 pixels and check that it learns.

Presto (https://github.com/nasaharvest/presto, single_file_presto.py) is a small transformer
pretrained on monthly pixel time series of Sentinel-1, Sentinel-2, ERA5 and SRTM. Here it gets
only Sentinel-2:

* data: the Subregion 2 pixel tiles (processed/cnn2d_pixels) with the thesis split
  (final_split_clean.gpkg, Subregion2), the same data as tree_species.models.train;
* time: Presto expects consecutive months (at most 24), so the 10-day windows are combined into
  monthly medians of the clear observations; months without one are linearly interpolated from
  the neighbouring months (Presto needs the same number of tokens for every pixel);
* bands: B2-B8, B8A, B11, B12 are reflectances (0-1), which is Presto's normalised scale
  (DN / 10000); NDVI is recomputed from the monthly B8 and B4. Sentinel-1, ERA5 and SRTM are
  masked out, Dynamic World is set to "missing", and every pixel gets its own latitude/longitude;
* training: a linear head on the pooled encoder output (construct_finetuning_model), the whole
  model fine-tuned with AdamW and plain cross-entropy on class-aware oversampled batches
  (tree_species.data.oversampling, Juhan's sampling) for --epochs epochs (default 1);
* check: pixel and stand metrics on validation, and the training loss of the first and last
  batches. The test split is not touched.

The model and its settings are saved to outputs/models/presto_test_<run>.pt, the stand metrics
to outputs/stand_metrics/presto_test_<run>/.
"""

import argparse
import json
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from tree_species.data.oversampling import (
    DEFAULT_MAX_OVERSAMPLING_FACTOR,
    DEFAULT_OVERSAMPLING_ALPHA,
    class_sampling_factors,
    sample_class_aware_indices,
)
from tree_species.features.pixels import CLASSES, cap_pixels_per_stand, encode_targets

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "cnn2d_pixels"
SPLIT_FILE = DATA_DIR / "5_split" / "final_split_clean.gpkg"
WEIGHTS_FILE = DATA_DIR / "external" / "presto" / "default_model.pt"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"

# Presto's 17 input channels (single_file_presto.BANDS_GROUPS_IDX): 0-1 S1 VV/VH, 2-11 S2 B2, B3,
# B4, B5, B6, B7, B8, B8A, B11, B12, 12-13 ERA5, 14-15 SRTM, 16 NDVI
PRESTO_CHANNELS = 17
S2_CHANNELS = {
    "B2": 2, "B3": 3, "B4": 4, "B5": 5, "B6": 6, "B7": 7,
    "B8": 8, "B8A": 9, "B11": 10, "B12": 11,
}  # fmt: skip
NDVI_CHANNEL = 16
MISSING_CHANNELS = (0, 1, 12, 13, 14, 15)  # S1, ERA5, SRTM: not available
DYNAMIC_WORLD_MISSING = 9  # single_file_presto.NUM_DYNAMIC_WORLD_CLASSES
MAX_MONTHS = 24  # Presto's max_sequence_length
LOG_SECONDS = 30


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def month_axis(dates: tuple[str, ...]) -> tuple[list[pd.Period], np.ndarray]:
    """Consecutive months from the first to the last date, and each date's month index."""
    periods = pd.to_datetime(list(dates)).to_period("M")
    months = list(pd.period_range(periods.min(), periods.max(), freq="M"))
    if len(months) > MAX_MONTHS:
        raise ValueError(f"{len(months)} months; Presto takes at most {MAX_MONTHS}")
    return months, np.array([months.index(p) for p in periods])


def fill_missing_months(X: np.ndarray) -> np.ndarray:
    """Linear interpolation along axis 1 (months) of NaNs; edges take the nearest value.

    A pixel and band with no value in any month becomes 0.
    """
    n_months = X.shape[1]
    valid = ~np.isnan(X)
    idx = np.arange(n_months)[None, :, None]
    prev_i = np.maximum.accumulate(np.where(valid, idx, -1), axis=1)
    next_i = np.flip(
        np.minimum.accumulate(np.flip(np.where(valid, idx, n_months), axis=1), axis=1), axis=1
    )
    prev_v = np.take_along_axis(X, np.clip(prev_i, 0, n_months - 1), axis=1)
    next_v = np.take_along_axis(X, np.clip(next_i, 0, n_months - 1), axis=1)
    has_prev, has_next = prev_i >= 0, next_i < n_months
    span = np.where(has_prev & has_next & (next_i > prev_i), next_i - prev_i, 1)
    weight = np.where(has_prev & has_next, (idx - prev_i) / span, 0.0)
    filled = np.where(has_prev, prev_v, next_v) + weight * (np.nan_to_num(next_v - prev_v))
    filled = np.where(has_prev | has_next, filled, 0.0)
    return np.where(valid, X, filled).astype(np.float32)


def presto_inputs(
    X: np.ndarray, dates: tuple[str, ...], bands: tuple[str, ...]
) -> tuple[np.ndarray, int, int]:
    """(N, T, B) 10-day windows -> (N, months, 17) Presto input, start month (0-11), months."""
    months, date_month = month_axis(dates)
    x = np.zeros((len(X), len(months), PRESTO_CHANNELS), dtype=np.float32)
    band_idx = [bands.index(b) for b in S2_CHANNELS]
    monthly = np.full((len(X), len(months), len(band_idx)), np.nan, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        for m in range(len(months)):
            in_month = np.flatnonzero(date_month == m)
            if len(in_month):
                monthly[:, m] = np.nanmedian(X[:, in_month][:, :, band_idx], axis=1)
    monthly = fill_missing_months(monthly)
    x[:, :, list(S2_CHANNELS.values())] = monthly
    b8, b4 = x[:, :, S2_CHANNELS["B8"]], x[:, :, S2_CHANNELS["B4"]]
    total = b8 + b4
    x[:, :, NDVI_CHANNEL] = np.where(total > 0, (b8 - b4) / np.where(total > 0, total, 1), 0)
    return x, months[0].month - 1, len(months)


def latlons(labels: pd.DataFrame) -> np.ndarray:
    """(N, 2) latitude and longitude of the pixel centres (x, y in EPSG:3301)."""
    from pyproj import Transformer

    lon, lat = Transformer.from_crs(3301, 4326, always_xy=True).transform(
        labels["x"].to_numpy(), labels["y"].to_numpy()
    )
    return np.stack([lat, lon], axis=1).astype(np.float32)


def load_splits(
    processed_dir: Path,
    split_file: Path,
    splits: tuple[str, ...],
    max_pixels_per_stand: int | None,
    seed: int,
) -> tuple[dict[str, dict[str, Any]], int, int]:
    """Presto inputs, latlons, class indices and pixel labels of each requested split."""
    from tree_species.data.pixels import add_reference_split, load_pixel_tiles

    log(f"loading pixel tiles from {processed_dir}")
    pixels = load_pixel_tiles(processed_dir)
    log(f"  {len(pixels.labels):,} pixels, {len(pixels.dates)} dates")
    pixels = add_reference_split(pixels, split_file, subregion="Subregion2")
    out, start_month, n_months = {}, 0, 0
    for split in splits:
        pos = np.flatnonzero(pixels.labels["dataset_split"].eq(split))
        labels = pixels.labels.iloc[pos].reset_index(drop=True)
        if split == "train" and max_pixels_per_stand is not None:
            keep = cap_pixels_per_stand(labels, max_pixels_per_stand, seed)
            pos, labels = pos[keep], labels.iloc[keep].reset_index(drop=True)
        x, start_month, n_months = presto_inputs(pixels.X[pos], pixels.dates, pixels.bands)
        out[split] = {
            "x": x,
            "latlons": latlons(labels),
            "y": encode_targets(labels["target"]),
            "labels": labels,
        }
        log(f"  {split}: {len(labels):,} pixels, {labels['id'].nunique():,} stands")
    log(f"  {n_months} monthly time steps, first month {start_month + 1}")
    return out, start_month, n_months


def load_presto(weights_file: Path, num_classes: int) -> Any:
    """Pretrained Presto encoder with a new linear classification head."""
    import torch

    from tree_species.models.single_file_presto import Presto

    presto = Presto.construct()
    presto.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    return presto.construct_finetuning_model(num_outputs=num_classes)


def train_presto_test(
    processed_dir: Path = PROCESSED_DIR,
    split_file: Path = SPLIT_FILE,
    weights_file: Path = WEIGHTS_FILE,
    *,
    epochs: int = 1,
    batch_size: int = 256,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    max_pixels_per_stand: int | None = None,
    max_batches: int | None = None,
    seed: int = 0,
    model_path: Path | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from tree_species.evaluation.stand_evaluation import (
        aggregate_to_stands,
        default_output_dir,
        format_report,
        save_results,
        stand_metrics,
    )

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_path is None:
        model_path = MODEL_OUTPUT_DIR / (
            f"presto_test_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}.pt"
        )
    if model_path.exists():
        raise FileExistsError(f"{model_path} exists")

    data, start_month, n_months = load_splits(
        processed_dir, split_file, ("train", "val"), max_pixels_per_stand, seed
    )
    train, val = data["train"], data["val"]

    model = load_presto(weights_file, len(CLASSES)).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())
    log(f"Presto loaded from {weights_file} ({n_parameters:,} parameters) on {device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    mask_row = torch.zeros(1, n_months, PRESTO_CHANNELS, device=device)
    mask_row[:, :, list(MISSING_CHANNELS)] = 1

    def forward(x_np: np.ndarray, latlon_np: np.ndarray) -> torch.Tensor:
        n = len(x_np)
        return model(
            torch.from_numpy(x_np).to(device),
            dynamic_world=torch.full((n, n_months), DYNAMIC_WORLD_MISSING, device=device),
            latlons=torch.from_numpy(latlon_np).to(device),
            mask=mask_row.expand(n, -1, -1),
            month=start_month,
        )

    factors = class_sampling_factors(train["y"], num_classes=len(CLASSES))
    log(
        f"class-aware oversampling (alpha {DEFAULT_OVERSAMPLING_ALPHA}, "
        f"cap {DEFAULT_MAX_OVERSAMPLING_FACTOR:g}): "
        + ", ".join(f"{c} {f:.2f}" for c, f in zip(CLASSES, factors, strict=True))
    )

    history = []
    for epoch in range(epochs):
        model.train()
        order = sample_class_aware_indices(train["y"], factors, rng)
        n_batches = -(-len(order) // batch_size)
        if max_batches is not None:
            n_batches = min(n_batches, max_batches)
        losses, correct, seen = [], 0, 0
        start = last = time.monotonic()
        for b in range(n_batches):
            pick = order[b * batch_size : (b + 1) * batch_size]
            y = torch.from_numpy(train["y"][pick]).to(device)
            logits = forward(train["x"][pick], train["latlons"][pick])
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(pick)
            if time.monotonic() - last > LOG_SECONDS or b in (0, n_batches - 1):
                last = time.monotonic()
                log(
                    f"epoch {epoch + 1} batch {b + 1:,}/{n_batches:,} loss {loss.item():.4f} "
                    f"(mean {np.mean(losses):.4f}), acc {correct / seen:.3f}, "
                    f"{seen / (last - start):,.0f} pixels/s"
                )
        k = max(1, len(losses) // 10)
        history.append(
            {
                "epoch": epoch + 1,
                "batches": len(losses),
                "loss": float(np.mean(losses)),
                "loss_first_10pct": float(np.mean(losses[:k])),
                "loss_last_10pct": float(np.mean(losses[-k:])),
                "train_accuracy_resampled": correct / seen,
            }
        )
        log(
            f"epoch {epoch + 1}: loss {history[-1]['loss_first_10pct']:.4f} (first 10% of "
            f"batches) -> {history[-1]['loss_last_10pct']:.4f} (last 10%)"
        )

    model.eval()
    probabilities = []
    with torch.no_grad():
        for b in range(0, len(val["y"]), batch_size * 4):
            rows = slice(b, b + batch_size * 4)
            logits = forward(val["x"][rows], val["latlons"][rows])
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    pixel_summary, _, _ = stand_metrics(
        np.asarray(CLASSES)[val["y"]], np.asarray(CLASSES)[probabilities.argmax(1)]
    )
    log(
        f"val pixels: accuracy {pixel_summary['accuracy']:.3f}, "
        f"macro F1 {pixel_summary['macro_f1']:.3f}, kappa {pixel_summary['kappa']:.3f}"
    )
    stands = aggregate_to_stands(val["labels"], probabilities, "mean_proba")
    summary, per_class, matrix = stand_metrics(stands["target"], stands["predicted"])
    summary["n_pixels"] = int(len(val["y"]))
    print()
    print(format_report("val", summary, per_class))
    print()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        "model_name": "presto",
        "classes": CLASSES,
        "weights_file": str(weights_file),
        "processed_dir": str(processed_dir),
        "split_file": str(split_file),
        "start_month": start_month,
        "n_months": n_months,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_pixels_per_stand": max_pixels_per_stand,
        "max_batches": max_batches,
        "seed": seed,
        "oversampling": {
            "alpha": DEFAULT_OVERSAMPLING_ALPHA,
            "max_oversampling_factor": DEFAULT_MAX_OVERSAMPLING_FACTOR,
        },
        "history": history,
        "val_pixel_summary": pixel_summary,
    }
    torch.save({**settings, "state_dict": model.state_dict()}, model_path)
    log(f"Saved Presto model to {model_path}")
    results = {
        "val": {
            "summary": summary,
            "per_class": per_class,
            "confusion_matrix": matrix,
            "stands": stands,
        }
    }
    output_dir = default_output_dir(model_path)
    for path in save_results(results, output_dir, f"{model_path.stem}_mean_proba"):
        log(f"Saved {path}")
    (output_dir / f"{model_path.stem}_settings.json").write_text(
        json.dumps(settings, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return {"history": history, "val_pixels": pixel_summary, "val_stands": summary}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--split-file", type=Path, default=SPLIT_FILE)
    parser.add_argument(
        "--weights", type=Path, default=WEIGHTS_FILE, help="Presto default_model.pt"
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-pixels-per-stand", type=int, help="cap the training pixels")
    parser.add_argument("--max-batches", type=int, help="stop each epoch after this many batches")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model-path", type=Path, help="default: outputs/models/presto_test_<run>.pt"
    )
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be at least 1")
    if not args.weights.is_file():
        parser.error(f"Presto weights not found: {args.weights}")
    train_presto_test(
        args.processed_dir,
        args.split_file,
        args.weights,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_pixels_per_stand=args.max_pixels_per_stand,
        max_batches=args.max_batches,
        seed=args.seed,
        model_path=args.model_path,
    )


if __name__ == "__main__":
    main()
