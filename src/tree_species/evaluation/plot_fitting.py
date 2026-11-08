"""Plot saved CNN training and validation metrics."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "outputs" / "models" / "cnn2d_first_history.json"


def plot_fitting(
    history_path: str | Path = DEFAULT_HISTORY_PATH,
    output_path: str | Path | None = None,
    *,
    show: bool = False,
) -> Path:
    """Plot training and validation accuracy from a saved JSON history."""
    history_path = Path(history_path)
    with history_path.open(encoding="utf-8") as file:
        history: dict[str, Any] = json.load(file)

    required = {"epoch", "accuracy", "val_accuracy"}
    missing = required.difference(history)
    if missing:
        raise ValueError(f"{history_path} is missing history fields: {', '.join(sorted(missing))}")
    if not (len(history["epoch"]) == len(history["accuracy"]) == len(history["val_accuracy"])):
        raise ValueError(f"{history_path} has mismatched epoch and accuracy lengths")

    if output_path is None:
        model_name = history_path.stem.removesuffix("_history")
        output_path = history_path.with_name(f"{model_name}_accuracy.png")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots()
    axis.plot(history["epoch"], history["accuracy"], label="Training accuracy")
    axis.plot(history["epoch"], history["val_accuracy"], label="Validation accuracy")
    axis.set(title="Training and validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    output_path = plot_fitting(args.history, args.output, show=args.show)
    print(f"Saved accuracy plot to {output_path}")


if __name__ == "__main__":
    main()
