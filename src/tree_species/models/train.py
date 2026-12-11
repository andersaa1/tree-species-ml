import argparse
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import keras
import numpy as np

from tree_species.data.oversampling import (
    DEFAULT_MAX_OVERSAMPLING_FACTOR,
    DEFAULT_OVERSAMPLING_ALPHA,
    class_sampling_factors,
    sample_class_aware_indices,
)
from tree_species.data.pixels import add_reference_split, load_pixel_tiles
from tree_species.features.pixels import CLASSES, build_cnn_splits
from tree_species.models.build_model import MODEL_BUILDERS, build_model, get_model_type
from tree_species.models.model_type import ModelType

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT.parent / "data"
PROCESSED_PIXEL_DIR = DATA_DIR / "processed" / "cnn2d_pixels"
REFERENCE_SPLIT_FILE = DATA_DIR / "5_split" / "final_split_clean.gpkg"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
# How often the PyTorch loop prints a progress line within an epoch
PROGRESS_INTERVAL_SECONDS = 60
# Validation metrics the PyTorch loop can early-stop on, and whether lower is better.
# val_macro_f1 is over pixels; val_stand_macro_f1 over stands, soft-voting each stand's pixels.
EARLY_STOPPING_METRICS = {"val_loss": "min", "val_macro_f1": "max", "val_stand_macro_f1": "max"}


def _resolve_output_paths(
    model_name: str,
    model_path: str | Path | None,
    history_path: str | Path | None,
    suffix: str = ".keras",
) -> tuple[Path, Path]:
    """Choose output paths for one run and refuse to overwrite existing files."""
    if model_path is None:
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
        model_path = MODEL_OUTPUT_DIR / f"{model_name}_{run_id}{suffix}"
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


def _prepare_cnn_data(
    processed_dir: str | Path,
    split_file: str | Path,
    *,
    subregion: str,
    max_pixels_per_stand: int | None,
    seed: int,
) -> tuple[Any, Any, dict[Any, float]]:
    pixels = load_pixel_tiles(processed_dir)
    pixels = add_reference_split(pixels, split_file, subregion=subregion)
    splits, _ = build_cnn_splits(
        pixels,
        max_pixels_per_stand=max_pixels_per_stand,
        seed=seed,
    )
    train_split, val_split = splits["train"], splits["val"]

    classes, counts = np.unique(train_split.y, return_counts=True)
    class_weights = len(train_split.y) / (len(classes) * counts)
    class_weight = dict(zip(classes.tolist(), class_weights.tolist(), strict=True))
    return train_split, val_split, class_weight


class _ClassAwareBatches(keras.utils.PyDataset):
    """Draw a fresh, fixed-length class-aware sample schedule for each epoch."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        class_factors: np.ndarray,
        seed: int,
    ) -> None:
        super().__init__()
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.class_factors = class_factors
        self.seed = seed
        self.epoch = 0
        self.indices = np.empty(0, dtype=np.int64)
        self._resample()

    def __len__(self) -> int:
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, batch_index: int) -> tuple[np.ndarray, np.ndarray]:
        start = batch_index * self.batch_size
        indices = self.indices[start : start + self.batch_size]
        return self.X[indices], self.y[indices]

    def on_epoch_end(self) -> None:
        self._resample()

    def _resample(self) -> None:
        rng = np.random.default_rng([self.seed, self.epoch])
        self.indices = sample_class_aware_indices(self.y, self.class_factors, rng)
        self.epoch += 1


def _fit_cnn(
    model_name: str,
    train_split: Any,
    val_split: Any,
    class_weight: dict[Any, float],
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    patience: int,
    oversample: bool = False,
) -> tuple[Any, Any]:
    model = build_model(model_name, tuple(train_split.X.shape[1:]), seed=seed)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )
    ]
    if oversample:
        class_factors = class_sampling_factors(
            train_split.y,
            num_classes=len(CLASSES),
            alpha=DEFAULT_OVERSAMPLING_ALPHA,
            max_oversampling_factor=DEFAULT_MAX_OVERSAMPLING_FACTOR,
        )
        train_data = _ClassAwareBatches(
            train_split.X,
            train_split.y,
            batch_size,
            class_factors,
            seed,
        )
        history = model.fit(
            train_data,
            validation_data=(val_split.X, val_split.y),
            epochs=epochs,
            callbacks=callbacks,
            shuffle=False,
        )
    else:
        history = model.fit(
            train_split.X,
            train_split.y,
            validation_data=(val_split.X, val_split.y),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks,
        )
    return model, history


@dataclass(frozen=True)
class TrainingHistory:
    """Per-epoch metrics shaped like keras.callbacks.History (0-based epoch, history dict)."""

    epoch: list[int]
    history: dict[str, list[float]]


def _fit_vision_transformer(
    model_name: str,
    train_split: Any,
    val_split: Any,
    class_weight: dict[Any, float],
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    early_stopping_metric: str = "val_loss",
) -> tuple[Any, TrainingHistory]:
    """Train a PyTorch model with AdamW and early stopping (best weights kept).

    early_stopping_metric is one of EARLY_STOPPING_METRICS; the history records all of them.
    Mirrors the Keras setup of _fit_cnn: class weights scale only the training loss, and the
    loss is averaged over the batch, so loss curves are comparable to the CNN histories.
    """
    from sklearn.metrics import f1_score

    from tree_species.evaluation.stand_evaluation import aggregate_to_stands

    if early_stopping_metric not in EARLY_STOPPING_METRICS:
        raise ValueError(
            f"early_stopping_metric must be one of {', '.join(EARLY_STOPPING_METRICS)}"
        )
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {model_name} on {device}", flush=True)
    model = build_model(model_name, tuple(train_split.X.shape[1:]), seed=seed).to(device)

    weights = torch.ones(len(CLASSES), device=device)
    for class_index, weight in class_weight.items():
        weights[int(class_index)] = weight
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # Mixed precision runs ViT-B/16 on the GPU's tensor cores: several times faster and about
    # half the activation memory. bfloat16 on Ampere+ (A100/H200/B200) needs no loss scaling;
    # older GPUs (V100) have no native bf16, so they use float16 with a GradScaler instead.
    amp_dtype = None
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    print(f"Mixed precision: {amp_dtype or 'off (float32)'}", flush=True)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_split.X), torch.tensor(train_split.y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_split.X), torch.tensor(val_split.y)),
        batch_size=batch_size * 4,  # no activations kept for backprop, so 4x fits in memory
        pin_memory=pin_memory,
    )
    print(
        f"{len(train_split.y):,} training pixels ({len(train_loader):,} batches),"
        f" {len(val_split.y):,} validation pixels ({len(val_loader):,} batches)",
        flush=True,
    )

    def run_epoch(loader: Any, train: bool) -> tuple[float, float, Any]:
        """Mean loss, accuracy, and (validation only) the softmax probabilities in order."""
        model.train(train)
        total_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        seen = 0
        probabilities = []
        start = last_report = time.monotonic()
        with torch.set_grad_enabled(train):
            for batch, (X, y) in enumerate(loader, start=1):
                X = X.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast(
                    device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
                ):
                    logits = model(X)
                losses = F.cross_entropy(logits.float(), y, reduction="none")
                if train:
                    losses = losses * weights[y]
                loss = losses.mean()
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                total_loss += loss.detach() * len(y)
                correct += (logits.argmax(dim=1) == y).sum()
                seen += len(y)
                if not train:
                    probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
                now = time.monotonic()
                if now - last_report >= PROGRESS_INTERVAL_SECONDS:
                    last_report = now
                    elapsed = now - start
                    eta = elapsed / batch * (len(loader) - batch)
                    print(
                        f"  {'train' if train else 'val'} batch {batch}/{len(loader)}"
                        f" - loss: {total_loss.item() / seen:.4f}"
                        f" - accuracy: {correct.item() / seen:.4f}"
                        f" - {seen / elapsed:.0f} pixels/s - ETA {_format_duration(eta)}",
                        flush=True,
                    )
        probs = torch.cat(probabilities).numpy() if probabilities else None
        return total_loss.item() / seen, correct.item() / seen, probs

    # The val loader is not shuffled, so its rows are in the order of val_split.labels
    val_y = np.asarray(val_split.y)
    val_stand_labels = val_split.labels[["id", "target"]]

    def val_f1(probs: np.ndarray) -> tuple[float, float]:
        """Macro F1 over val pixels, and over val stands by soft voting."""
        pixel_f1 = f1_score(val_y, probs.argmax(axis=1), average="macro", zero_division=0)
        stands = aggregate_to_stands(val_stand_labels, probs, "mean_proba")
        stand_f1 = f1_score(
            stands["target"], stands["predicted"], average="macro", zero_division=0
        )
        return float(pixel_f1), float(stand_f1)

    history: dict[str, list[float]] = {
        "loss": [],
        "accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
        "val_stand_macro_f1": [],
    }
    lower_is_better = EARLY_STOPPING_METRICS[early_stopping_metric] == "min"
    best_value = float("inf") if lower_is_better else float("-inf")
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0
    print(f"Early stopping on {early_stopping_metric} (patience {patience})", flush=True)
    for epoch in range(epochs):
        epoch_start = time.monotonic()
        loss, accuracy, _ = run_epoch(train_loader, train=True)
        val_loss, val_accuracy, val_probs = run_epoch(val_loader, train=False)
        val_macro_f1, val_stand_macro_f1 = val_f1(val_probs)
        for name, value in (
            ("loss", loss),
            ("accuracy", accuracy),
            ("val_loss", val_loss),
            ("val_accuracy", val_accuracy),
            ("val_macro_f1", val_macro_f1),
            ("val_stand_macro_f1", val_stand_macro_f1),
        ):
            history[name].append(value)
        print(
            f"Epoch {epoch + 1}/{epochs} - loss: {loss:.4f} - accuracy: {accuracy:.4f}"
            f" - val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f}"
            f" - val_macro_f1: {val_macro_f1:.4f} - val_stand_macro_f1: {val_stand_macro_f1:.4f}"
            f" - {_format_duration(time.monotonic() - epoch_start)}",
            flush=True,
        )

        value = history[early_stopping_metric][-1]
        if value < best_value if lower_is_better else value > best_value:
            best_value = value
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping: no {early_stopping_metric} improvement for {patience} epochs",
                    flush=True,
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, TrainingHistory(epoch=list(range(len(history["loss"]))), history=history)


def _format_duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s" if hours else f"{minutes}m{seconds:02d}s"


def _validate_training_parameters(epochs: int, batch_size: int, patience: int) -> None:
    for name, value in (
        ("epochs", epochs),
        ("batch_size", batch_size),
        ("patience", patience),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")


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
    oversample: bool = False,
) -> tuple[Any, Any]:
    """Prepare data, train with validation-based early stopping, and save the best model."""
    _validate_training_parameters(epochs, batch_size, patience)
    if get_model_type(model_name) is not ModelType.CNN:
        raise ValueError(f"{model_name!r} is not a Keras model; use train_vision_transformer")

    model_path, history_path = _resolve_output_paths(model_name, model_path, history_path)

    train_split, val_split, class_weight = _prepare_cnn_data(
        processed_dir,
        split_file,
        subregion=subregion,
        max_pixels_per_stand=max_pixels_per_stand,
        seed=seed,
    )
    model, history = _fit_cnn(
        model_name,
        train_split,
        val_split,
        class_weight,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        oversample=oversample,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    _save_history(history, history_path)
    return model, history


def train_vision_transformer(
    processed_dir: str | Path = PROCESSED_PIXEL_DIR,
    split_file: str | Path = REFERENCE_SPLIT_FILE,
    model_path: str | Path | None = None,
    history_path: str | Path | None = None,
    *,
    model_name: str = "vision_transformer",
    subregion: str = "Subregion2",
    max_pixels_per_stand: int | None = None,
    seed: int = 0,
    epochs: int = 150,
    batch_size: int = 64,
    patience: int = 15,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.05,
    early_stopping_metric: str = "val_loss",
) -> tuple[Any, TrainingHistory]:
    """Fine-tune a PyTorch transformer on the CNN pixel inputs and save the best checkpoint.

    The .pt checkpoint holds the state_dict plus what is needed to rebuild the model:
    build_model(...) with pretrained=False, then model.load_state_dict(checkpoint["state_dict"]).
    """
    import torch

    _validate_training_parameters(epochs, batch_size, patience)
    if get_model_type(model_name) is not ModelType.TRANSFORMER:
        raise ValueError(f"{model_name!r} is not a PyTorch transformer; use train_cnn")
    if not learning_rate > 0:
        raise ValueError("learning_rate must be positive")
    if not weight_decay >= 0:
        raise ValueError("weight_decay must be non-negative")

    model_path, history_path = _resolve_output_paths(
        model_name, model_path, history_path, suffix=".pt"
    )

    train_split, val_split, class_weight = _prepare_cnn_data(
        processed_dir,
        split_file,
        subregion=subregion,
        max_pixels_per_stand=max_pixels_per_stand,
        seed=seed,
    )
    model, history = _fit_vision_transformer(
        model_name,
        train_split,
        val_split,
        class_weight,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        early_stopping_metric=early_stopping_metric,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_name": model_name,
        "input_shape": tuple(train_split.X.shape[1:]),
        "classes": CLASSES,
        "state_dict": model.state_dict(),
    }
    with model_path.open("xb") as file:
        torch.save(checkpoint, file)
    _save_history(history, history_path)
    return model, history


def _save_history(history: Any, history_path: Path) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_data = {
        "epoch": list(range(1, len(history.epoch) + 1)),
        **{name: [float(value) for value in values] for name, values in history.history.items()},
    }
    with history_path.open("x", encoding="utf-8") as file:
        json.dump(history_data, file, indent=2)
        file.write("\n")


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
    parser.add_argument(
        "--oversample",
        action="store_true",
        help="resample training pixels by class instead of using class-weighted loss (CNNs only)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="AdamW learning rate for vision_transformer (default 1e-4).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        help="AdamW weight decay for vision_transformer (default 0.05).",
    )
    parser.add_argument(
        "--early-stopping-metric",
        choices=sorted(EARLY_STOPPING_METRICS),
        help="PyTorch models only: metric for early stopping and the kept weights"
        " (default val_loss); val_stand_macro_f1 soft-votes each val stand's pixels.",
    )
    args = parser.parse_args(argv)

    common = {
        "model_name": args.model_name,
        "subregion": args.subregion,
        "max_pixels_per_stand": args.max_pixels_per_stand,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patience": args.patience,
    }
    model_type = get_model_type(args.model_name)
    if model_type is ModelType.TRANSFORMER:
        if args.oversample:
            parser.error("--oversample currently applies only to CNN models")
        model_path, history_path = _resolve_output_paths(
            args.model_name, args.model_path, args.history_path, suffix=".pt"
        )
        optimizer_args = {
            name: value
            for name, value in (
                ("learning_rate", args.learning_rate),
                ("weight_decay", args.weight_decay),
                ("early_stopping_metric", args.early_stopping_metric),
            )
            if value is not None
        }
        _, history = train_vision_transformer(
            args.processed_dir,
            args.split_file,
            model_path,
            history_path,
            **common,
            **optimizer_args,
        )
    else:
        if args.learning_rate is not None or args.weight_decay is not None:
            parser.error("--learning-rate and --weight-decay apply only to vision_transformer")
        if args.early_stopping_metric is not None:
            parser.error("--early-stopping-metric applies only to the PyTorch transformers")
        model_path, history_path = _resolve_output_paths(
            args.model_name, args.model_path, args.history_path
        )
        _, history = train_cnn(
            args.processed_dir,
            args.split_file,
            model_path,
            history_path,
            **common,
            oversample=args.oversample,
        )
    print(f"Saved {args.model_name} model to {model_path}")
    print(f"Saved training history to {history_path}")
    print(f"Training stopped after {len(history.epoch)} epochs")


if __name__ == "__main__":
    main()
