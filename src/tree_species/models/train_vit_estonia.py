"""Train a PyTorch transformer on the all-Estonia pixel splits, streaming batches from disk.

--model-name picks the model: vision_transformer (default; ImageNet ViT-B/16 on each pixel's
dates x bands grid) or temporal_transformer (small transformer with one token per date). Each
has its own default batch size, learning rate and weight decay (MODEL_DEFAULTS).

Reads the train/val files written by src/preproccessing/split_pixels.py (scripts/
split_pixels_estonia.sh, split file final_split_val10.gpkg). The train file is too large to hold
in memory once encoded, so neither train nor val is ever loaded whole: X is memory-mapped and
only one shuffle buffer of rows is read and encoded at a time.

Shuffling: each epoch the train rows are cut into contiguous blocks, the block order is
shuffled, and a buffer of several random blocks is read and shuffled row by row. Reading whole
blocks is much faster than random rows from disk, and mixing many blocks from all over Estonia
keeps the batches varied.

After every epoch the best model so far (lowest val loss) is saved to --model-path, the history
to --history-path, and a resume checkpoint to <model>_last.pt. If the job stops (time limit,
node failure), rerun with the same --model-path and --resume to continue after the last
finished epoch.
"""

import argparse
import json
import os
import time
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
from tree_species.features.pixels import CLASSES, encode_pixels

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLIT_DIR = PROJECT_ROOT.parent / "data" / "processed" / "cnn_splits_estonia"
# Split files a split dir may be built from: the thesis test set (scripts/split_pixels_estonia.sh)
# or a new 80/10/10 split without it (scripts/split_pixels_estonia_new_test.sh)
ACCEPTED_SPLIT_FILES = ("final_split_val10.gpkg", "final_split_new_test.gpkg")
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
MODEL_DEFAULTS = {
    # Rounded from the Optuna search (learning_rate 1.99e-05, weight_decay 7.35e-04)
    "vision_transformer": {"batch_size": 64, "learning_rate": 2e-5, "weight_decay": 7e-4},
    # Trained from scratch, so a larger learning rate; small enough for large batches
    "temporal_transformer": {"batch_size": 1024, "learning_rate": 5e-4, "weight_decay": 1e-2},
}

# Shuffle buffer: BLOCKS_PER_BUFFER random blocks of BLOCK_ROWS contiguous rows (about 190 MB of
# raw float32 pixels with 26 dates and 14 bands)
BLOCK_ROWS = 2_048
BLOCKS_PER_BUFFER = 64
VAL_CHUNK_ROWS = 16_384
PROGRESS_INTERVAL_SECONDS = 600


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def _format_duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s" if hours else f"{minutes}m{seconds:02d}s"


def shuffled_batches(
    split: SavedSplit,
    batch_size: int,
    rng: np.random.Generator,
    *,
    block_rows: int = BLOCK_ROWS,
    blocks_per_buffer: int = BLOCKS_PER_BUFFER,
    class_factors: np.ndarray | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield block-shuffled batches, optionally resampling classes within each read buffer."""
    n = len(split)
    y = split.y
    starts = np.arange(0, n, block_rows)
    rng.shuffle(starts)
    for i in range(0, len(starts), blocks_per_buffer):
        # Read the buffer's blocks in file order: sequential reads are fastest
        group = np.sort(starts[i : i + blocks_per_buffer])
        rows = np.concatenate([np.arange(s, min(s + block_rows, n)) for s in group])
        X = np.concatenate([np.asarray(split.X[s : min(s + block_rows, n)]) for s in group])
        if class_factors is None:
            order = rng.permutation(len(rows))
        else:
            order = sample_class_aware_indices(y[rows], class_factors, rng)
        for b in range(0, len(order), batch_size):
            pick = order[b : b + batch_size]
            yield encode_pixels(X[pick], split.dates, split.scaler), y[rows[pick]]


def sequential_batches(
    split: SavedSplit, batch_size: int, *, chunk_rows: int = VAL_CHUNK_ROWS
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Encoded (X, y) batches of every row in file order, reading chunk_rows rows at a time."""
    y_all = split.y
    for start in range(0, len(split), chunk_rows):
        stop = min(start + chunk_rows, len(split))
        X = np.asarray(split.X[start:stop])
        y = y_all[start:stop]
        for b in range(0, len(X), batch_size):
            yield encode_pixels(X[b : b + batch_size], split.dates, split.scaler), y[
                b : b + batch_size
            ]


def class_weights(y: np.ndarray) -> np.ndarray:
    """Balanced weights n / (n_present_classes * count), as in train.py; 1 for absent classes."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    present = counts > 0
    weights = np.ones(len(CLASSES))
    weights[present] = len(y) / (present.sum() * counts[present])
    return weights


def _atomic_save(save: Any, path: Path) -> None:
    """Write via a temporary file so a job killed mid-write never leaves a broken file."""
    tmp = path.with_name(path.name + ".tmp")
    save(tmp)
    os.replace(tmp, path)


def _write_history(history: dict[str, list[float]], path: Path) -> None:
    data = {"epoch": list(range(1, len(history["loss"]) + 1)), **history}

    def save(tmp: Path) -> None:
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    _atomic_save(save, path)


def _check_split_dir(split_dir: Path, accepted_split_files: tuple[str, ...]) -> dict[str, Any]:
    meta = json.loads((split_dir / "meta.json").read_text())
    used = Path(meta["split_file"]).name
    if used not in accepted_split_files:
        raise ValueError(
            f"{split_dir} was built from {used}, "
            f"expected one of {accepted_split_files}; "
            "rebuild it with scripts/split_pixels_estonia.sh or "
            "scripts/split_pixels_estonia_new_test.sh"
        )
    if tuple(meta["classes"]) != CLASSES:
        raise ValueError(f"{split_dir} has classes {meta['classes']}, expected {CLASSES}")
    return meta


def train_vit_estonia(
    split_dir: str | Path = SPLIT_DIR,
    model_path: str | Path | None = None,
    history_path: str | Path | None = None,
    *,
    model_name: str = "vision_transformer",
    resume: bool = False,
    accepted_split_files: tuple[str, ...] = ACCEPTED_SPLIT_FILES,
    epochs: int = 20,
    patience: int = 3,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    seed: int = 0,
    pretrained: bool = True,
) -> Path:
    """Train model_name with AdamW and val_loss early stopping.

    Temporal-transformer training uses class-aware oversampling; other models use class weights.
    Returns the path of the best model (.pt, same format as train.py's vision transformer).
    """
    import torch
    import torch.nn.functional as F

    from tree_species.models.torch_models import build_torch_model

    if model_name not in MODEL_DEFAULTS:
        raise ValueError(f"model_name must be one of {', '.join(MODEL_DEFAULTS)}")
    defaults = MODEL_DEFAULTS[model_name]
    batch_size = defaults["batch_size"] if batch_size is None else batch_size
    learning_rate = defaults["learning_rate"] if learning_rate is None else learning_rate
    weight_decay = defaults["weight_decay"] if weight_decay is None else weight_decay

    for name, value in (("epochs", epochs), ("patience", patience), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    split_dir = Path(split_dir)
    meta = _check_split_dir(split_dir, accepted_split_files)
    if model_path is None:
        if resume:
            raise ValueError("--resume needs the --model-path of the run to continue")
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
        model_path = MODEL_OUTPUT_DIR / f"{model_name}_estonia_{run_id}.pt"
    model_path = Path(model_path)
    if history_path is None:
        history_path = model_path.with_name(f"{model_path.stem}_history.json")
    history_path = Path(history_path)
    last_path = model_path.with_name(f"{model_path.stem}_last.pt")
    if not resume:
        existing = [p for p in (model_path, history_path, last_path) if p.exists()]
        if existing:
            paths = ", ".join(map(str, existing))
            raise FileExistsError(f"Refusing to overwrite {paths}; pass --resume to continue")
    elif not last_path.exists():
        raise FileNotFoundError(f"No resume checkpoint {last_path}")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    train = open_split(split_dir, "train")
    val = open_split(split_dir, "val")
    input_shape = (len(train.dates), len(train.bands), 3)
    log(f"split dir: {split_dir} (split file {Path(meta['split_file']).name})")
    log(f"train: {len(train):,} pixels, {train.labels['id'].nunique():,} stands")
    log(f"val: {len(val):,} pixels, {val.labels['id'].nunique():,} stands")
    log(f"input shape {input_shape}, classes {CLASSES}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Mixed precision as in train.py: bfloat16 on Ampere+, float16 + GradScaler on V100 (tesla)
    amp_dtype = None
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        log(f"device: {torch.cuda.get_device_name(device)}, mixed precision {amp_dtype}")
    else:
        log(f"WARNING: no GPU, training {model_name} on CPU is far too slow for this data")

    model = build_torch_model(model_name, input_shape, seed, pretrained=pretrained).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())
    log(f"model: {model_name}, {n_parameters:,} parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    grad_scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    class_factors = None
    weights = None
    if model_name == "temporal_transformer":
        class_factors = class_sampling_factors(
            train.y,
            num_classes=len(CLASSES),
            alpha=DEFAULT_OVERSAMPLING_ALPHA,
            max_oversampling_factor=DEFAULT_MAX_OVERSAMPLING_FACTOR,
        )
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
        weights = torch.tensor(class_weights(train.y), dtype=torch.float32, device=device)
        log(
            "class weights: "
            + ", ".join(f"{c} {w:.2f}" for c, w in zip(CLASSES, weights.tolist(), strict=True))
        )

    sampling_config = {
        "mode": "class_aware" if class_factors is not None else "class_weighted",
        "alpha": DEFAULT_OVERSAMPLING_ALPHA if class_factors is not None else None,
        "max_oversampling_factor": (
            DEFAULT_MAX_OVERSAMPLING_FACTOR if class_factors is not None else None
        ),
    }

    history: dict[str, list[float]] = {
        "loss": [],
        "accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
    }
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    if resume:
        state = torch.load(last_path, map_location=device, weights_only=False)
        # Checkpoints from before --model-name existed are all vision_transformer
        resumed_name = state.get("model_name", "vision_transformer")
        if resumed_name != model_name:
            raise ValueError(
                f"{last_path} is a {resumed_name} run; pass --model-name {resumed_name}"
            )
        legacy_sampling_config = {
            "mode": "class_weighted",
            "alpha": None,
            "max_oversampling_factor": None,
        }
        if state.get("sampling", legacy_sampling_config) != sampling_config:
            raise ValueError(
                f"{last_path} uses a different training sampling strategy; "
                "start a new run with a different --model-path"
            )
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        grad_scaler.load_state_dict(state["grad_scaler"])
        history = state["history"]
        best_val_loss = state["best_val_loss"]
        epochs_without_improvement = state["epochs_without_improvement"]
        log(f"resumed from {last_path} after epoch {len(history['loss'])}")

    def autocast() -> Any:
        return torch.autocast(
            device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
        )

    def to_device(X: np.ndarray, y: np.ndarray) -> tuple[Any, Any]:
        return (
            torch.from_numpy(X).to(device, non_blocking=True),
            torch.from_numpy(y.astype(np.int64)).to(device, non_blocking=True),
        )

    def train_epoch(epoch: int) -> tuple[float, float]:
        model.train()
        # Seeded per epoch, so a resumed run sees the same order as an uninterrupted one
        rng = np.random.default_rng([seed, epoch])
        total_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        seen = 0
        start = last_report = time.monotonic()
        for X_np, y_np in shuffled_batches(train, batch_size, rng, class_factors=class_factors):
            X, y = to_device(X_np, y_np)
            with autocast():
                logits = model(X)
            losses = F.cross_entropy(logits.float(), y, reduction="none")
            if weights is not None:
                losses = losses * weights[y]
            loss = losses.mean()
            optimizer.zero_grad(set_to_none=True)
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
            total_loss += loss.detach() * len(y)
            correct += (logits.argmax(dim=1) == y).sum()
            seen += len(y)
            now = time.monotonic()
            if now - last_report >= PROGRESS_INTERVAL_SECONDS:
                last_report = now
                rate = seen / (now - start)
                log(
                    f"  epoch {epoch + 1} train {seen:,}/{len(train):,} pixels"
                    f" - loss {total_loss.item() / seen:.4f}"
                    f" - accuracy {correct.item() / seen:.4f} - {rate:.0f} pixels/s"
                    f" - epoch ETA {_format_duration((len(train) - seen) / rate)}"
                )
        return total_loss.item() / seen, correct.item() / seen

    def validate(epoch: int) -> tuple[float, float, float]:
        from sklearn.metrics import f1_score

        model.eval()
        total_loss = 0.0
        y_true, y_pred = [], []
        start = last_report = time.monotonic()
        with torch.inference_mode():
            for X_np, y_np in sequential_batches(val, batch_size * 4):
                X, y = to_device(X_np, y_np)
                with autocast():
                    logits = model(X)
                # Unweighted, as the val loss in train.py
                total_loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
                y_true.append(y_np)
                y_pred.append(logits.argmax(dim=1).cpu().numpy())
                now = time.monotonic()
                if now - last_report >= PROGRESS_INTERVAL_SECONDS:
                    last_report = now
                    done = sum(map(len, y_true))
                    log(f"  epoch {epoch + 1} val {done:,}/{len(val):,} pixels")
        y_true_all, y_pred_all = np.concatenate(y_true), np.concatenate(y_pred)
        macro_f1 = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)
        log(f"  epoch {epoch + 1} val took {_format_duration(time.monotonic() - start)}")
        return total_loss / len(y_true_all), float((y_true_all == y_pred_all).mean()), macro_f1

    log(
        f"training up to {epochs} epochs (patience {patience}), batch size {batch_size},"
        f" learning rate {learning_rate:g}, weight decay {weight_decay:g}"
    )
    log(f"best model: {model_path}")
    log(f"to continue after a stop: --model-path {model_path} --resume")
    checkpoint_info = {
        "model_name": model_name,
        "input_shape": input_shape,
        "classes": CLASSES,
        "dates": list(train.dates),
        "bands": list(train.bands),
        "scaler_mean": train.scaler.mean.tolist(),
        "scaler_std": train.scaler.std.tolist(),
        "split_dir": str(split_dir),
        "split_file": meta["split_file"],
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "sampling": sampling_config,
    }

    for epoch in range(len(history["loss"]), epochs):
        if epochs_without_improvement >= patience:
            break
        epoch_start = time.monotonic()
        loss, accuracy = train_epoch(epoch)
        val_loss, val_accuracy, val_macro_f1 = validate(epoch)
        for name, value in (
            ("loss", loss),
            ("accuracy", accuracy),
            ("val_loss", val_loss),
            ("val_accuracy", val_accuracy),
            ("val_macro_f1", val_macro_f1),
        ):
            history[name].append(float(value))
        log(
            f"epoch {epoch + 1}/{epochs} - loss {loss:.4f} - accuracy {accuracy:.4f}"
            f" - val_loss {val_loss:.4f} - val_accuracy {val_accuracy:.4f}"
            f" - val_macro_f1 {val_macro_f1:.4f}"
            f" - {_format_duration(time.monotonic() - epoch_start)}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            best = {**checkpoint_info, "epoch": epoch + 1, "state_dict": model.state_dict()}
            _atomic_save(lambda tmp, best=best: torch.save(best, tmp), model_path)
            log(f"  val_loss improved, saved best model to {model_path}")
        else:
            epochs_without_improvement += 1
            log(f"  no val_loss improvement for {epochs_without_improvement}/{patience} epochs")

        last = {
            "model_name": model_name,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "grad_scaler": grad_scaler.state_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "sampling": sampling_config,
        }
        _atomic_save(lambda tmp, last=last: torch.save(last, tmp), last_path)
        _write_history(history, history_path)

    if epochs_without_improvement >= patience:
        log(f"early stopping: no val_loss improvement for {patience} epochs")
    log(f"finished after {len(history['loss'])} epochs, best val_loss {best_val_loss:.4f}")
    log(f"Saved {model_name} model to {model_path}")
    log(f"Saved training history to {history_path}")
    return model_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--model-path", type=Path, help="best model .pt (default: timestamped)")
    parser.add_argument("--history-path", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="continue the run of --model-path after a stop"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--model-name", choices=list(MODEL_DEFAULTS), default="vision_transformer")
    parser.add_argument("--batch-size", type=int, help="default depends on --model-name")
    parser.add_argument("--learning-rate", type=float, help="default depends on --model-name")
    parser.add_argument("--weight-decay", type=float, help="default depends on --model-name")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    train_vit_estonia(
        args.split_dir,
        args.model_path,
        args.history_path,
        resume=args.resume,
        model_name=args.model_name,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
