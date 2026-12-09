"""Evaluate the Estonia-wide pseudo-image CNN using the saved spatial split and scaler."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tree_species.data.loading import SPLITS
from tree_species.data.split_files import SavedSplit, open_split
from tree_species.evaluation.stand_evaluation import (
    aggregate_to_stands,
    default_output_dir,
    format_report,
    load_predictor,
    save_results,
    stand_metrics,
)
from tree_species.features.pixels import CLASSES
from tree_species.models.train_cnn_estonia import ACCEPTED_SPLIT_FILES, ESTONIA_CNN_MODELS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPLIT_DIR = PROJECT_ROOT.parent / "data" / "processed" / "cnn_splits_estonia"


def _read_model_metadata(model_path: Path, split_dir: Path) -> dict[str, Any]:
    path = model_path.with_name(f"{model_path.stem}_metadata.json")
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing training metadata {path}; Estonia-wide evaluation requires the "
            "metadata saved with the model"
        )
    metadata = json.loads(path.read_text(encoding="utf-8"))
    split_meta = json.loads((split_dir / "meta.json").read_text(encoding="utf-8"))
    if metadata.get("model_name") not in ESTONIA_CNN_MODELS:
        raise ValueError(
            f"{model_path} is not a supported Estonia CNN model "
            f"(expected one of {ESTONIA_CNN_MODELS})"
        )
    if Path(split_meta["split_file"]).name not in ACCEPTED_SPLIT_FILES:
        raise ValueError(
            f"{split_dir} was built from {split_meta['split_file']}, "
            f"expected one of {ACCEPTED_SPLIT_FILES}"
        )
    if tuple(split_meta["classes"]) != CLASSES:
        raise ValueError(f"{split_dir} has classes {split_meta['classes']}, expected {CLASSES}")
    checks = {
        "classes": (tuple(metadata["classes"]), CLASSES),
        "bands": (tuple(metadata["bands"]), tuple(split_meta["bands"])),
        "dates": (tuple(metadata["dates"]), tuple(split_meta["dates"])),
        "split_file": (
            Path(metadata["split_file"]).name,
            Path(split_meta["split_file"]).name,
        ),
    }
    for name, (trained, current) in checks.items():
        if trained != current:
            raise ValueError(f"Model metadata {name} does not match {split_dir}")
    expected_shape = (len(split_meta["dates"]), len(split_meta["bands"]), 3)
    if tuple(metadata["input_shape"]) != expected_shape:
        raise ValueError(
            f"Model input shape {metadata['input_shape']} does not match {expected_shape}"
        )
    for name in ("scaler_mean", "scaler_std"):
        if not np.array_equal(metadata[name], split_meta[name]):
            raise ValueError(f"Model metadata {name} does not match {split_dir}")
    trained_split_dir = Path(metadata["split_dir"]).resolve()
    if trained_split_dir != split_dir.resolve():
        raise ValueError(f"Model was trained with {trained_split_dir}, not {split_dir.resolve()}")
    return metadata


def predict_saved_split(
    predict: Any,
    split: SavedSplit,
    batch_size: int,
) -> np.ndarray:
    """Predict an on-disk split in batches, never encoding the full split in memory."""
    outputs = []
    for start in range(0, len(split), batch_size):
        stop = min(start + batch_size, len(split))
        outputs.append(predict(split.encode(slice(start, stop)), batch_size))
    return np.concatenate(outputs) if outputs else np.empty((0, len(CLASSES)))


def evaluate_cnn_estonia(
    model_path: str | Path,
    split_dir: str | Path = DEFAULT_SPLIT_DIR,
    *,
    splits_to_evaluate: tuple[str, ...] = ("test",),
    aggregation: str = "mean_proba",
    batch_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Evaluate the model against selected saved splits; defaults to the held-out test set."""
    model_path, split_dir = Path(model_path), Path(split_dir)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    unknown = sorted(set(splits_to_evaluate).difference(SPLITS))
    if not splits_to_evaluate or unknown:
        raise ValueError(f"splits_to_evaluate must be a non-empty subset of {list(SPLITS)}")
    _read_model_metadata(model_path, split_dir)
    predict = load_predictor(model_path)
    results = {}
    for split_name in splits_to_evaluate:
        split = open_split(split_dir, split_name)
        probabilities = predict_saved_split(predict, split, batch_size)
        stands = aggregate_to_stands(split.labels, probabilities, aggregation)
        summary, per_class, matrix = stand_metrics(stands["target"], stands["predicted"])
        summary["n_pixels"] = int(len(split))
        results[split_name] = {
            "summary": summary,
            "per_class": per_class,
            "confusion_matrix": matrix,
            "stands": stands,
        }
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help=".keras model file")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument(
        "--splits", nargs="+", choices=SPLITS, default=["test"], help="splits to evaluate"
    )
    parser.add_argument(
        "--aggregation",
        choices=("mean_proba", "majority"),
        default="mean_proba",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--output-dir", type=Path, help="default: outputs/stand_metrics/<model>/"
    )
    args = parser.parse_args(argv)
    results = evaluate_cnn_estonia(
        args.model_path,
        args.split_dir,
        splits_to_evaluate=tuple(args.splits),
        aggregation=args.aggregation,
        batch_size=args.batch_size,
    )
    print(f"Model: {args.model_path} (stand aggregation: {args.aggregation})")
    for split_name, result in results.items():
        print()
        print(format_report(split_name, result["summary"], result["per_class"]))

    output_dir = args.output_dir or default_output_dir(args.model_path)
    prefix = f"{args.model_path.stem}_{args.aggregation}"
    for path in save_results(results, output_dir, prefix):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
