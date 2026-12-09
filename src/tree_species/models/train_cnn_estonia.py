"""Train the pseudo-image CNN on the Estonia-wide pixel splits, streaming batches from disk."""

import argparse
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from tree_species.data.oversampling import (
    DEFAULT_MAX_OVERSAMPLING_FACTOR,
    DEFAULT_OVERSAMPLING_ALPHA,
    class_sampling_factors,
    sample_class_aware_indices,
)
from tree_species.data.split_files import SavedSplit, open_split
from tree_species.features.pixels import CLASSES, class_weights, encode_pixels

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLIT_DIR = PROJECT_ROOT.parent / "data" / "processed" / "cnn_splits_estonia"
# Split files a split dir may be built from: the thesis test set (scripts/split_pixels_estonia.sh)
# or a new 80/10/10 split without it (scripts/split_pixels_estonia_new_test.sh)
ACCEPTED_SPLIT_FILES = ("final_split_val10.gpkg", "final_split_new_test.gpkg")
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
ESTONIA_CNN_MODELS = ("pseudo_image", "tempcnn")
BLOCK_ROWS = 2_048
BLOCKS_PER_BUFFER = 64


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def _validate_split_dir(
    split_dir: Path, accepted_split_files: tuple[str, ...]
) -> dict[str, Any]:
    meta = json.loads((split_dir / "meta.json").read_text(encoding="utf-8"))
    split_file = Path(meta["split_file"]).name
    if split_file not in accepted_split_files:
        raise ValueError(
            f"{split_dir} was built from {split_file}, "
            f"expected one of {accepted_split_files}; "
            "rebuild it with scripts/split_pixels_estonia.sh or "
            "scripts/split_pixels_estonia_new_test.sh"
        )
    if tuple(meta["classes"]) != CLASSES:
        raise ValueError(f"{split_dir} has classes {meta['classes']}, expected {CLASSES}")
    return meta


def shuffled_batches(
    split: SavedSplit,
    batch_size: int,
    rng: np.random.Generator,
    sample_weights: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    class_factors: np.ndarray | None = None,
    block_rows: int = BLOCK_ROWS,
    blocks_per_buffer: int = BLOCKS_PER_BUFFER,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield block-shuffled batches, optionally resampling classes within each read buffer."""
    y = split.y if labels is None else labels
    starts = np.arange(0, len(split), block_rows)
    rng.shuffle(starts)
    for i in range(0, len(starts), blocks_per_buffer):
        group = np.sort(starts[i : i + blocks_per_buffer])
        rows = np.concatenate([np.arange(s, min(s + block_rows, len(split))) for s in group])
        raw = np.concatenate(
            [np.asarray(split.X[s : min(s + block_rows, len(split))]) for s in group]
        )
        if class_factors is None:
            order = rng.permutation(len(rows))
        else:
            order = sample_class_aware_indices(y[rows], class_factors, rng)
        for batch_start in range(0, len(order), batch_size):
            pick = order[batch_start : batch_start + batch_size]
            batch_y = y[rows[pick]]
            yield (
                encode_pixels(raw[pick], split.dates, split.scaler),
                batch_y,
                sample_weights[batch_y],
            )


def sequential_batches(
    split: SavedSplit,
    batch_size: int,
    *,
    labels: np.ndarray | None = None,
    chunk_rows: int = 16_384,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield validation batches sequentially, reading bounded chunks from the memory map."""
    y = split.y if labels is None else labels
    for chunk_start in range(0, len(split), chunk_rows):
        chunk_stop = min(chunk_start + chunk_rows, len(split))
        raw = np.asarray(split.X[chunk_start:chunk_stop])
        for batch_start in range(0, len(raw), batch_size):
            batch_stop = batch_start + batch_size
            yield (
                encode_pixels(raw[batch_start:batch_stop], split.dates, split.scaler),
                y[chunk_start + batch_start : min(chunk_start + batch_stop, chunk_stop)],
            )


def _model_paths(
    model_path: str | Path | None,
    history_path: str | Path | None,
    model_name: str = "pseudo_image",
) -> tuple[Path, Path, Path]:
    if model_path is None:
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
        model_path = MODEL_OUTPUT_DIR / f"{model_name}_estonia_{run_id}.keras"
    model_path = Path(model_path)
    history_path = (
        Path(history_path)
        if history_path is not None
        else model_path.with_name(f"{model_path.stem}_history.json")
    )
    metadata_path = model_path.with_name(f"{model_path.stem}_metadata.json")
    if len({model_path.resolve(), history_path.resolve(), metadata_path.resolve()}) != 3:
        raise ValueError("Model, history, and metadata output paths must be different")
    existing = [path for path in (model_path, history_path, metadata_path) if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output file(s): "
            + ", ".join(str(path) for path in existing)
        )
    return model_path, history_path, metadata_path


def train_cnn_estonia(
    split_dir: str | Path = SPLIT_DIR,
    model_path: str | Path | None = None,
    history_path: str | Path | None = None,
    *,
    epochs: int = 20,
    patience: int = 3,
    batch_size: int = 64,
    seed: int = 0,
    accepted_split_files: tuple[str, ...] = ACCEPTED_SPLIT_FILES,
    model_name: str = "pseudo_image",
    oversample: bool = False,
) -> Path:
    """Train an Estonia-wide CNN with optional class-aware sampling and val-loss early stopping."""
    import keras
    import tensorflow as tf

    from tree_species.models.build_model import SparseMacroF1, build_model

    for name, value in (("epochs", epochs), ("patience", patience), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if model_name not in ESTONIA_CNN_MODELS:
        raise ValueError(f"model_name must be one of {ESTONIA_CNN_MODELS}, got {model_name!r}")

    split_dir = Path(split_dir)
    meta = _validate_split_dir(split_dir, accepted_split_files)
    model_path, history_path, metadata_path = _model_paths(model_path, history_path, model_name)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    train = open_split(split_dir, "train")
    val = open_split(split_dir, "val")
    if not len(train) or not len(val):
        raise ValueError("The saved train and validation splits must both contain pixels")
    if train.X.ndim != 3 or train.X.shape[1:] != (len(train.dates), len(train.bands)):
        raise ValueError(f"Unexpected training array shape {train.X.shape}")
    input_shape = (len(train.dates), len(train.bands), 3)
    if tuple(meta["dates"]) != train.dates or tuple(meta["bands"]) != train.bands:
        raise ValueError(f"{split_dir} metadata does not match the saved train split")
    if train.X.shape[1] != len(val.dates) or train.dates != val.dates:
        raise ValueError("Train and validation splits have different date axes")

    train_y = train.y
    val_y = val.y
    class_factors = None
    if oversample:
        class_factors = class_sampling_factors(
            train_y,
            num_classes=len(CLASSES),
            alpha=DEFAULT_OVERSAMPLING_ALPHA,
            max_oversampling_factor=DEFAULT_MAX_OVERSAMPLING_FACTOR,
        )
        weights = np.ones(len(CLASSES), dtype=np.float32)
    else:
        weights = class_weights(train_y)
    log(f"split dir: {split_dir} (split file {Path(meta['split_file']).name})")
    log(f"train: {len(train):,} pixels, {train.labels['id'].nunique():,} stands")
    log(f"val: {len(val):,} pixels, {val.labels['id'].nunique():,} stands")
    log(f"input shape {input_shape}, classes {CLASSES}")
    log(f"training up to {epochs} epochs (patience {patience}), batch size {batch_size}")
    if oversample:
        log(
            "class-aware resampling "
            f"(alpha {DEFAULT_OVERSAMPLING_ALPHA}, cap {DEFAULT_MAX_OVERSAMPLING_FACTOR:g}); "
            "training metrics reflect the resampled batches"
        )
        log(
            "class oversampling factors: "
            + ", ".join(
                f"{c} {factor:.2f}" for c, factor in zip(CLASSES, class_factors, strict=True)
            )
        )
    else:
        log(
            "class weights: "
            + ", ".join(f"{c} {w:.2f}" for c, w in zip(CLASSES, weights, strict=True))
        )

    train_signature = (
        tf.TensorSpec((None, *input_shape), tf.float32),
        tf.TensorSpec((None,), tf.int64),
        tf.TensorSpec((None,), tf.float32),
    )
    val_signature = (
        tf.TensorSpec((None, *input_shape), tf.float32),
        tf.TensorSpec((None,), tf.int64),
    )

    def training_generator() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        epoch = 0
        block_rows = max(batch_size, (BLOCK_ROWS // batch_size) * batch_size)
        blocks_per_buffer = max(1, BLOCK_ROWS * BLOCKS_PER_BUFFER // block_rows)
        while True:
            rng = np.random.default_rng([seed, epoch])
            yield from shuffled_batches(
                train,
                batch_size,
                rng,
                weights,
                labels=train_y,
                class_factors=class_factors,
                block_rows=block_rows,
                blocks_per_buffer=blocks_per_buffer,
            )
            epoch += 1

    def validation_generator() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        while True:
            yield from sequential_batches(val, batch_size, labels=val_y)

    train_data = tf.data.Dataset.from_generator(
        training_generator, output_signature=train_signature
    )
    val_data = tf.data.Dataset.from_generator(validation_generator, output_signature=val_signature)
    model = build_model(model_name, input_shape, seed=seed)
    # Keep XLA disabled; pseudo_image's Conv2D backward compilation fails on V100.
    metrics: list[str | SparseMacroF1] = ["accuracy"]
    if model_name == "tempcnn":
        metrics.append(SparseMacroF1(num_classes=len(CLASSES)))
    model.compile(
        optimizer=model.optimizer,
        loss=model.loss,
        metrics=metrics,
        jit_compile=False,
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    steps_per_epoch = (len(train) + batch_size - 1) // batch_size
    validation_steps = (len(val) + batch_size - 1) // batch_size
    started_at = datetime.now(UTC)
    history = model.fit(
        train_data,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_data,
        validation_steps=validation_steps,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=1,
    )
    if not model_path.is_file():
        raise RuntimeError(f"Training completed without saving a best model to {model_path}")

    history_data = {
        "epoch": list(range(1, len(history.epoch) + 1)),
        **{name: [float(value) for value in values] for name, values in history.history.items()},
    }
    with history_path.open("x", encoding="utf-8") as file:
        json.dump(history_data, file, indent=2)
        file.write("\n")

    metadata = {
        "model_name": model_name,
        "input_shape": input_shape,
        "classes": list(CLASSES),
        "bands": list(train.bands),
        "dates": list(train.dates),
        "scaler_mean": train.scaler.mean.tolist(),
        "scaler_std": train.scaler.std.tolist(),
        "split_dir": str(split_dir.resolve()),
        "split_file": meta["split_file"],
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(history.epoch),
        "patience": patience,
        "batch_size": batch_size,
        "oversampling": (
            {
                "alpha": DEFAULT_OVERSAMPLING_ALPHA,
                "max_oversampling_factor": DEFAULT_MAX_OVERSAMPLING_FACTOR,
            }
            if oversample
            else None
        ),
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")
    log(f"finished after {len(history.epoch)} epochs")
    log(f"Saved {model_name} Estonia model to {model_path}")
    log(f"Saved training history to {history_path}")
    log(f"Saved training metadata to {metadata_path}")
    return model_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument(
        "--model-name",
        choices=ESTONIA_CNN_MODELS,
        default="pseudo_image",
        help="CNN architecture to train on the Estonia-wide pixel splits",
    )
    parser.add_argument("--model-path", type=Path, help="best model .keras (default: timestamped)")
    parser.add_argument("--history-path", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--oversample",
        action="store_true",
        help="resample training pixels by class instead of using class-weighted loss",
    )
    args = parser.parse_args(argv)
    train_cnn_estonia(
        args.split_dir,
        args.model_path,
        args.history_path,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        seed=args.seed,
        model_name=args.model_name,
        oversample=args.oversample,
    )


if __name__ == "__main__":
    main()
