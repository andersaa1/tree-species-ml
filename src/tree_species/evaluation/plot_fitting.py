"""Plot saved CNN training and validation metrics."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "outputs" / "models" / "simple_history.json"


def plot_fitting(
    history_path: str | Path = DEFAULT_HISTORY_PATH,
    output_path: str | Path | None = None,
    *,
    show: bool = False,
) -> Path:
    """Plot training and validation accuracy and loss from a saved JSON history."""
    history_path = Path(history_path)
    with history_path.open(encoding="utf-8") as file:
        history: dict[str, Any] = json.load(file)

    metric_names = ("accuracy", "val_accuracy", "loss", "val_loss")
    required = {"epoch", *metric_names}
    missing = required.difference(history)
    if missing:
        raise ValueError(f"{history_path} is missing history fields: {', '.join(sorted(missing))}")
    if any(len(history[name]) != len(history["epoch"]) for name in metric_names):
        raise ValueError(f"{history_path} has mismatched epoch and metric lengths")

    if output_path is None:
        model_name = history_path.stem.removesuffix("_history")
        output_path = history_path.with_name(f"{model_name}_accuracy.png")
    output_path = Path(output_path)
    loss_output_path = _loss_output_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figures = []
    plots = (
        (
            "accuracy",
            "val_accuracy",
            "Training and validation accuracy",
            "Accuracy",
            output_path,
        ),
        ("loss", "val_loss", "Training and validation loss", "Loss", loss_output_path),
    )
    for metric, val_metric, title, ylabel, metric_output in plots:
        figure, axis = plt.subplots()
        axis.plot(history["epoch"], history[metric], label=f"Training {ylabel.lower()}")
        axis.plot(history["epoch"], history[val_metric], label=f"Validation {ylabel.lower()}")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.legend()
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(metric_output, dpi=150)
        figures.append(figure)

    if show:
        plt.show()
    for figure in figures:
        plt.close(figure)
    return output_path


def _loss_output_path(output_path: Path) -> Path:
    stem = output_path.stem.removesuffix("_accuracy")
    return output_path.with_name(f"{stem}_loss{output_path.suffix}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    output_path = plot_fitting(args.history, args.output, show=args.show)
    print(f"Saved accuracy plot to {output_path}")
    print(f"Saved loss plot to {_loss_output_path(output_path)}")


if __name__ == "__main__":
    main()
