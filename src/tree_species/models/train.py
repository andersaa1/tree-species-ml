import argparse
import json
from pathlib import Path
from typing import Any

import keras
import numpy as np

from tree_species.data.pixels import add_reference_split, load_pixel_tiles
from tree_species.features.pixels import build_cnn_splits
from tree_species.models.build_model import MODEL_BUILDERS, build_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_PIXEL_DIR = PROJECT_ROOT / "data" / "processed" / "cnn2d_pixels"
REFERENCE_SPLIT_FILE = PROJECT_ROOT / "data" / "5_split" / "final_split_clean.gpkg"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
DEFAULT_MODEL_NAME = "simple"


def train_cnn(
    processed_dir: str | Path = PROCESSED_PIXEL_DIR,
    split_file: str | Path = REFERENCE_SPLIT_FILE,
    model_path: str | Path | None = None,
    history_path: str | Path | None = None,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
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

    if model_path is None:
        model_path = MODEL_OUTPUT_DIR / f"{model_name}.keras"
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    if history_path is None:
        history_path = model_path.with_name(f"{model_path.stem}_history.json")
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_data = {
        "epoch": list(range(1, len(history.epoch) + 1)),
        **{name: [float(value) for value in values] for name, values in history.history.items()},
    }
    with history_path.open("w", encoding="utf-8") as file:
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
        default=DEFAULT_MODEL_NAME,
        help="Registered architecture to build; also determines the default output filename.",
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
    _, history = train_cnn(
        args.processed_dir,
        args.split_file,
        args.model_path,
        args.history_path,
        model_name=args.model_name,
        subregion=args.subregion,
        max_pixels_per_stand=args.max_pixels_per_stand,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
    )
    model_path = args.model_path or MODEL_OUTPUT_DIR / f"{args.model_name}.keras"
    history_path = args.history_path or model_path.with_name(
        f"{model_path.stem}_history.json"
    )
    print(f"Saved CNN model to {model_path}")
    print(f"Saved training history to {history_path}")
    print(f"Training stopped after {len(history.epoch)} epochs")


if __name__ == "__main__":
    main()
