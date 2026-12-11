"""Evaluate an already trained pixel model at stand level (no training happens here).

Load a saved .keras or .pt model from tree_species.models.train, predict every pixel, and combine
the pixel predictions into one prediction per stand (forest register polygon), either by
averaging the class probabilities of the stand's pixels (soft vote, default) or by a majority vote
of the pixel classes. The stand predictions are then scored against the stand labels with
accuracy, balanced accuracy, Cohen's kappa, macro F1 (also without MUU) and weighted F1, and a
per-class classification report.

Results are saved per model in outputs/stand_metrics/<model>/ (or --output-dir).
"""

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from tree_species.data.loading import SPLITS
from tree_species.features.pixels import CLASSES

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT.parent / "data"
PROCESSED_PIXEL_DIR = DATA_DIR / "processed" / "cnn2d_pixels"
REFERENCE_SPLIT_FILE = DATA_DIR / "5_split" / "final_split_clean.gpkg"
# Stand metrics get their own folder per model, kept apart from the model files
STAND_METRICS_DIR = PROJECT_ROOT / "outputs" / "stand_metrics"
AGGREGATIONS = ("mean_proba", "majority")
# Pixels per predict call, and the least time between two progress lines in the log
PROGRESS_CHUNK = 8_192
PROGRESS_SECONDS = 30


def default_output_dir(model_path: str | Path) -> Path:
    """outputs/stand_metrics/<model file name without suffix>/"""
    return STAND_METRICS_DIR / Path(model_path).stem


def log(message: str) -> None:
    """Timestamped progress line, flushed so it shows up in the Slurm log right away."""
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def predict_with_progress(predict: Any, X: np.ndarray, batch_size: int, name: str) -> np.ndarray:
    """Predict in chunks, logging progress, speed and an ETA at most every PROGRESS_SECONDS."""
    start = last_log = time.monotonic()
    outputs = []
    for chunk_start in range(0, len(X), PROGRESS_CHUNK):
        outputs.append(predict(X[chunk_start : chunk_start + PROGRESS_CHUNK], batch_size))
        done = min(chunk_start + PROGRESS_CHUNK, len(X))
        now = time.monotonic()
        if now - last_log >= PROGRESS_SECONDS or done == len(X):
            last_log = now
            elapsed = now - start
            eta = elapsed / done * (len(X) - done)
            log(
                f"  {name}: predicted {done:,} / {len(X):,} pixels"
                f" ({done / elapsed:,.0f} pixels/s, {elapsed:.0f} s, ETA {eta:.0f} s)"
            )
    return np.concatenate(outputs) if outputs else np.empty((0, len(CLASSES)))


def aggregate_to_stands(
    labels: pd.DataFrame,
    probabilities: np.ndarray,
    aggregation: str = "mean_proba",
) -> pd.DataFrame:
    """One row per stand: id, true class, predicted class, pixel count and class probabilities.

    ``labels`` holds the ``id`` and ``target`` of every pixel, in the same order as the rows of
    ``probabilities`` (N, len(CLASSES)).

    - ``mean_proba``: the class with the highest mean pixel probability (soft vote).
    - ``majority``: the most frequent pixel class; the columns hold each class's vote share. Ties go
      to the class with the higher mean probability.
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {aggregation!r}")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(labels), len(CLASSES)):
        raise ValueError(
            f"probabilities have shape {probabilities.shape}, "
            f"expected ({len(labels)}, {len(CLASSES)})"
        )

    targets_per_stand = labels.groupby("id")["target"].nunique()
    mixed = targets_per_stand.index[targets_per_stand > 1]
    if len(mixed):
        raise ValueError(f"{len(mixed)} stands have pixels with different targets, e.g. {mixed[0]}")

    ids = labels["id"].to_numpy()
    mean_proba = pd.DataFrame(probabilities, columns=CLASSES).groupby(ids).mean()
    if aggregation == "mean_proba":
        scores = mean_proba
    else:
        votes = np.eye(len(CLASSES))[probabilities.argmax(axis=1)]
        scores = pd.DataFrame(votes, columns=CLASSES).groupby(ids).mean()
        # Break ties by the mean probability, which is below the 1 / n_pixels vote step
        scores = scores + mean_proba.loc[scores.index] * 1e-9

    stands = labels.groupby("id").agg(target=("target", "first"), n_pixels=("target", "size"))
    stands["predicted"] = np.asarray(CLASSES)[scores.to_numpy().argmax(axis=1)]
    if aggregation == "majority":
        scores = scores.round(6)
    stands = stands.join(scores.add_prefix("score_"))
    return stands.reset_index()


def stand_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Overall metrics, per-class classification report, and confusion matrix (counts).

    Macro averages are taken over the classes that occur among the true or predicted labels
    (sklearn's default), so a class absent from a split, such as MUU in validation, does not count
    as an F1 of 0. The per-class report still lists every class in CLASSES.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = [c for c in CLASSES if c in set(y_true) | set(y_pred)]

    with warnings.catch_warnings():
        # Predicted classes missing from y_true are expected and still count as errors
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    summary = {
        "n_stands": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy,
        "kappa": cohen_kappa_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, labels=present, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=present, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        # As the thesis's 6-species macro F1: MUU is left out of the average, but MUU stands
        # predicted as a species still count as that species' false positives
        "macro_f1_no_muu": f1_score(
            y_true,
            y_pred,
            labels=[c for c in present if c != "MUU"],
            average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=present, average="weighted", zero_division=0
        ),
    }
    summary = {k: v if k == "n_stands" else float(v) for k, v in summary.items()}

    report = classification_report(
        y_true, y_pred, labels=list(CLASSES), output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame(report).T.loc[list(CLASSES), ["precision", "recall", "f1-score"]]
    per_class["support"] = pd.Series(y_true).value_counts().reindex(CLASSES, fill_value=0)
    per_class["predicted"] = pd.Series(y_pred).value_counts().reindex(CLASSES, fill_value=0)
    per_class.index.name = "class"

    matrix = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=list(CLASSES)),
        index=pd.Index(CLASSES, name="true"),
        columns=pd.Index(CLASSES, name="predicted"),
    )
    return summary, per_class, matrix


def format_report(split_name: str, summary: dict[str, float], per_class: pd.DataFrame) -> str:
    """Plain-text report in the style of sklearn's classification_report."""
    lines = [
        f"=== {split_name}: {summary['n_stands']:,} stands",
        f"{'':>14}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}{'predicted':>11}",
    ]
    for name, row in per_class.iterrows():
        lines.append(
            f"{name:>14}{row['precision']:>10.3f}{row['recall']:>10.3f}{row['f1-score']:>10.3f}"
            f"{int(row['support']):>10,}{int(row['predicted']):>11,}"
        )
    lines += [
        "",
        f"{'accuracy':>14}{summary['accuracy']:>30.3f}{summary['n_stands']:>10,}",
        f"{'macro avg':>14}{summary['macro_precision']:>10.3f}{summary['macro_recall']:>10.3f}"
        f"{summary['macro_f1']:>10.3f}{summary['n_stands']:>10,}",
        f"{'macro f1 -MUU':>14}{summary['macro_f1_no_muu']:>30.3f}{summary['n_stands']:>10,}",
        f"{'weighted f1':>14}{summary['weighted_f1']:>30.3f}{summary['n_stands']:>10,}",
        f"{'balanced acc':>14}{summary['balanced_accuracy']:>30.3f}{summary['n_stands']:>10,}",
        f"{'kappa':>14}{summary['kappa']:>30.3f}{summary['n_stands']:>10,}",
    ]
    return "\n".join(lines)


def load_predictor(model_path: str | Path) -> Any:
    """Return a function X -> class probabilities (N, len(CLASSES)) for a .keras or .pt model."""
    model_path = Path(model_path)
    if model_path.suffix == ".keras":
        import keras

        from tree_species.models.build_model import SparseMacroF1

        model = keras.models.load_model(
            model_path,
            custom_objects={"tree_species>SparseMacroF1": SparseMacroF1},
        )

        def predict(X: np.ndarray, batch_size: int) -> np.ndarray:
            # The Keras models end in a softmax layer
            return model.predict(X, batch_size=batch_size, verbose=0)

        return predict

    if model_path.suffix == ".pt":
        # Imported without keras: importing torch after TensorFlow aborts (see build_model.py)
        import torch

        from tree_species.models.torch_models import TORCH_MODELS, build_torch_model

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        if tuple(checkpoint["classes"]) != CLASSES:
            raise ValueError(f"{model_path} was trained on classes {checkpoint['classes']}")
        model_name = checkpoint["model_name"]
        if model_name not in TORCH_MODELS:
            raise ValueError(f"Unsupported PyTorch model {model_name!r}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Mixed precision as in training: bfloat16 on Ampere+ GPUs, float16 on older ones (V100)
        amp_dtype = None
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
            log(f"predicting on GPU {torch.cuda.get_device_name(device)} ({amp_dtype})")
        else:
            log(f"WARNING: no GPU, predicting with {model_name} on CPU; this can take hours")
        if model_name == "temporal_transformer":
            from tree_species.models.temporal_transformer import (
                temporal_transformer_from_state_dict,
            )

            # Also loads checkpoints from before the band mask inputs were added
            model = temporal_transformer_from_state_dict(
                checkpoint["input_shape"], checkpoint["state_dict"]
            )
        else:
            model = build_torch_model(model_name, checkpoint["input_shape"], pretrained=False)
            model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()

        def predict(X: np.ndarray, batch_size: int) -> np.ndarray:
            outputs = []
            with (
                torch.inference_mode(),
                torch.autocast(
                    device.type,
                    dtype=amp_dtype or torch.float32,
                    enabled=amp_dtype is not None,
                ),
            ):
                for start in range(0, len(X), batch_size):
                    batch = torch.from_numpy(X[start : start + batch_size]).to(device)
                    outputs.append(torch.softmax(model(batch).float(), dim=1).cpu().numpy())
            return np.concatenate(outputs) if outputs else np.empty((0, len(CLASSES)))

        return predict

    raise ValueError(f"Expected a .keras or .pt model file, got {model_path}")


def evaluate_stands(
    model_path: str | Path,
    processed_dir: str | Path = PROCESSED_PIXEL_DIR,
    split_file: str | Path = REFERENCE_SPLIT_FILE,
    *,
    splits_to_evaluate: tuple[str, ...] = ("val", "test"),
    aggregation: str = "mean_proba",
    subregion: str = "Subregion2",
    max_pixels_per_stand: int | None = None,
    seed: int = 0,
    batch_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Predict every pixel of the chosen splits and score the model per stand.

    Use the same subregion, pixel cap and seed as in training: the band scaler is refitted on the
    training pixels, so it only matches the model when the same training pixels are selected.

    Returns, per split, ``summary``, ``per_class``, ``confusion_matrix`` and ``stands`` (the
    stand-level predictions).
    """
    from tree_species.data.pixels import add_reference_split, load_pixel_tiles
    from tree_species.features.pixels import build_cnn_splits

    unknown = sorted(set(splits_to_evaluate).difference(SPLITS))
    if not splits_to_evaluate or unknown:
        raise ValueError(f"splits_to_evaluate must be a non-empty subset of {list(SPLITS)}")

    log(f"loading model {model_path}")
    predict = load_predictor(model_path)
    log(f"loading pixel tiles from {processed_dir}")
    pixels = load_pixel_tiles(processed_dir)
    tiles = pixels.labels["tile"].nunique()
    log(f"  {len(pixels.labels):,} pixels from {tiles} tiles, {len(pixels.dates)} dates")
    pixels = add_reference_split(pixels, split_file, subregion=subregion)
    log("encoding train/val/test inputs (band scaler fitted on the training pixels)")
    splits, _ = build_cnn_splits(pixels, max_pixels_per_stand=max_pixels_per_stand, seed=seed)
    for split_name, split in splits.items():
        stand_count = split.labels["id"].nunique()
        log(f"  {split_name}: {len(split.labels):,} pixels, {stand_count:,} stands")

    results = {}
    for split_name in splits_to_evaluate:
        split = splits[split_name]
        log(f"predicting {split_name}")
        probabilities = predict_with_progress(predict, split.X, batch_size, split_name)
        stands = aggregate_to_stands(split.labels, probabilities, aggregation)
        summary, per_class, matrix = stand_metrics(stands["target"], stands["predicted"])
        summary["n_pixels"] = int(len(split.labels))
        log(
            f"  {split_name}: stand accuracy {summary['accuracy']:.3f},"
            f" macro F1 {summary['macro_f1']:.3f}"
        )
        results[split_name] = {
            "summary": summary,
            "per_class": per_class,
            "confusion_matrix": matrix,
            "stands": stands,
        }
    return results


def save_results(
    results: dict[str, dict[str, Any]], output_dir: str | Path, prefix: str
) -> list[Path]:
    """Write a JSON of all metrics plus per-split stand prediction and confusion-matrix CSVs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        split_name: {
            **result["summary"],
            "per_class": result["per_class"].to_dict(orient="index"),
            "confusion_matrix": result["confusion_matrix"].to_dict(orient="index"),
        }
        for split_name, result in results.items()
    }
    metrics_path = output_dir / f"{prefix}_stand_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, default=int)
        file.write("\n")

    written = [metrics_path]
    for split_name, result in results.items():
        stands_path = output_dir / f"{prefix}_stand_predictions_{split_name}.csv"
        result["stands"].to_csv(stands_path, index=False)
        matrix_path = output_dir / f"{prefix}_stand_confusion_{split_name}.csv"
        result["confusion_matrix"].to_csv(matrix_path)
        written += [stands_path, matrix_path]
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help=".keras or .pt model file")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_PIXEL_DIR)
    parser.add_argument("--split-file", type=Path, default=REFERENCE_SPLIT_FILE)
    parser.add_argument("--subregion", default="Subregion2")
    parser.add_argument(
        "--splits", nargs="+", choices=SPLITS, default=["val", "test"], help="splits to evaluate"
    )
    parser.add_argument(
        "--aggregation",
        choices=AGGREGATIONS,
        default="mean_proba",
        help="mean_proba: highest mean pixel probability; majority: most frequent pixel class",
    )
    parser.add_argument(
        "--max-pixels-per-stand", type=int, help="same training pixel cap as the model run"
    )
    parser.add_argument("--seed", type=int, default=0, help="same cap seed as the model run")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="where to save results (default: outputs/stand_metrics/<model>/)",
    )
    args = parser.parse_args(argv)

    results = evaluate_stands(
        args.model_path,
        args.processed_dir,
        args.split_file,
        splits_to_evaluate=tuple(args.splits),
        aggregation=args.aggregation,
        subregion=args.subregion,
        max_pixels_per_stand=args.max_pixels_per_stand,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    print(f"Model: {args.model_path}  (stand aggregation: {args.aggregation})")
    for split_name, result in results.items():
        print()
        print(format_report(split_name, result["summary"], result["per_class"]))

    output_dir = args.output_dir or default_output_dir(args.model_path)
    prefix = f"{args.model_path.stem}_{args.aggregation}"
    print()
    for path in save_results(results, output_dir, prefix):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
