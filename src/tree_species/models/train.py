import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import keras
import numpy as np

from tree_species.data.pixels import add_reference_split, load_pixel_tiles
from tree_species.features.pixels import build_cnn_splits
from tree_species.models.build_model import MODEL_BUILDERS, build_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT.parent / "data"
PROCESSED_PIXEL_DIR = DATA_DIR / "processed" / "cnn2d_pixels"
REFERENCE_SPLIT_FILE = DATA_DIR / "5_split" / "final_split_clean.gpkg"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"


def _resolve_output_paths(
    model_name: str,
    model_path: str | Path | None,
    history_path: str | Path | None,
) -> tuple[Path, Path]:
    """Choose output paths for one run and refuse to overwrite existing files."""
    if model_path is None:
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
        model_path = MODEL_OUTPUT_DIR / f"{model_name}_{run_id}.keras"
    model_path = Path(model_path)
    if history_path is None:
        history_path = model_path.with_name(f"{model_path.stem}_history.json")
    history_path = Path(history_path)

    if model_path.resolve() == history_path.resolve():
        raise ValueError("Model and history output paths must be different")
    existing = [path for path in (model_path, history_path) if path.exists()]
    if existing:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing output file(s): {paths}")
    return model_path, history_path


def train_cnn(
    processed_dir: str | Path = PROCESSED_PIXEL_DIR,
    split_file: str | Path = REFERENCE_SPLIT_FILE,
    model_path: str | Path | None = None,
    history_path: str | Path | None = None,
    *,
    model_name: str,
    subregion: str = "Subregion2",
    max_pixels_per_stand: int | None = None,
    seed: int = 0,
    epochs: int = 150,
    batch_size: int = 64,
    patience: int = 15,
) -> tuple[Any, Any]:
    """Prepare data, train with validation-based early stopping, and save the best model."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if patience < 1:
        raise ValueError("patience must be positive")

    model_path, history_path = _resolve_output_paths(model_name, model_path, history_path)

    pixels = load_pixel_tiles(processed_dir)
    pixels = add_reference_split(pixels, split_file, subregion=subregion)

    splits, _ = build_cnn_splits(
        pixels,
        max_pixels_per_stand=max_pixels_per_stand,
        seed=seed,
    )
    train_split, val_split = splits["train"], splits["val"]
    model = build_model(model_name, tuple(train_split.X.shape[1:]), seed=seed)

    classes, counts = np.unique(train_split.y, return_counts=True)
    class_weights = len(train_split.y) / (len(classes) * counts)
    class_weight = dict(zip(classes.tolist(), class_weights.tolist(), strict=True))
    history = model.fit(
        train_split.X,
        train_split.y,
        validation_data=(val_split.X, val_split.y),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
            )
        ],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_data = {
        "epoch": list(range(1, len(history.epoch) + 1)),
        **{name: [float(value) for value in values] for name, values in history.history.items()},
    }
    with history_path.open("x", encoding="utf-8") as file:
        json.dump(history_data, file, indent=2)
        file.write("\n")
    return model, history


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_PIXEL_DIR)
    parser.add_argument("--split-file", type=Path, default=REFERENCE_SPLIT_FILE)
    parser.add_argument(
        "--model-name",
        choices=sorted(MODEL_BUILDERS),
        required=True,
        help="Registered architecture to build; also prefixes the default output filename.",
    )
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--history-path", type=Path)
    parser.add_argument("--subregion", default="Subregion2")
    parser.add_argument("--max-pixels-per-stand", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args(argv)
    model_path, history_path = _resolve_output_paths(
        args.model_name,
        args.model_path,
        args.history_path,
    )
    _, history = train_cnn(
        args.processed_dir,
        args.split_file,
        model_path,
        history_path,
        model_name=args.model_name,
        subregion=args.subregion,
        max_pixels_per_stand=args.max_pixels_per_stand,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
    )
    print(f"Saved CNN model to {model_path}")
    print(f"Saved training history to {history_path}")
    print(f"Training stopped after {len(history.epoch)} epochs")


if __name__ == "__main__":
    main()
