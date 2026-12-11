"""Ensemble several models' stand predictions by soft and hard voting and compare the results.

Input: one <model>_mean_proba_stand_predictions_<split>.csv per model, written by
tree_species.evaluation.stand_evaluation (--aggregation mean_proba). Each row is one stand with
its true class and the model's mean pixel probability per class (score_<class> columns).

  soft voting  average each stand's class probabilities over the models, take the highest
  hard voting  each model votes with its predicted class, the most votes win; a tie goes to
               the tied class with the highest averaged probability

Prints accuracy, balanced accuracy, kappa, macro and weighted F1 and per-class F1 of every single model
and of both ensembles, plus how often the two ensembles disagree. No model is run, so this takes
seconds and needs no GPU. Results are saved in outputs/stand_metrics/ensembles/ (or --output-dir).
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tree_species.evaluation.stand_evaluation import STAND_METRICS_DIR, stand_metrics
from tree_species.features.pixels import CLASSES

SCORE_COLUMNS = [f"score_{c}" for c in CLASSES]
FILE_SUFFIX = "_mean_proba_stand_predictions"
SUMMARY_ROWS = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "kappa": "kappa",
    "macro_f1": "macro F1",
    "macro_f1_no_muu": "macro F1 -MUU",
    "macro_precision": "macro precision",
    "macro_recall": "macro recall",
    "weighted_f1": "weighted F1",
}


def model_name(path: Path) -> str:
    """'temporal_2026..._mean_proba_stand_predictions_val.csv' -> 'temporal_2026...'."""
    stem = path.stem
    return stem[: stem.index(FILE_SUFFIX)] if FILE_SUFFIX in stem else stem


def read_predictions(paths: list[Path]) -> dict[str, pd.DataFrame]:
    """One stand table per model, indexed by stand id, checked to be mean_proba output."""
    tables = {}
    for path in paths:
        if "_majority_" in path.name:
            raise ValueError(
                f"{path.name} holds majority vote shares, not probabilities; "
                "use the mean_proba stand predictions"
            )
        table = pd.read_csv(path)
        missing = sorted({"id", "target", "predicted", *SCORE_COLUMNS}.difference(table.columns))
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        if table["id"].duplicated().any():
            raise ValueError(f"{path} lists a stand more than once")
        name = model_name(path)
        if name in tables:
            raise ValueError(f"Two files for model {name!r}")
        tables[name] = table.set_index("id")
    return tables


def align_stands(tables: dict[str, pd.DataFrame]) -> tuple[pd.Index, pd.Series]:
    """Stands predicted by every model, and their true class (which must agree)."""
    ids = None
    for name, table in tables.items():
        ids = table.index if ids is None else ids.intersection(table.index)
    ids = ids.sort_values()
    for name, table in tables.items():
        if len(table) != len(ids):
            print(f"note: {name} has {len(table) - len(ids):,} stands not in every model; left out")
    targets = pd.DataFrame({name: table.loc[ids, "target"] for name, table in tables.items()})
    differ = targets.nunique(axis=1) > 1
    if differ.any():
        raise ValueError(f"{differ.sum()} stands have different true classes between files")
    return ids, targets.iloc[:, 0]


def ensemble(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per common stand: target, each model's class, soft and hard ensemble class."""
    ids, target = align_stands(tables)
    names = list(tables)
    scores = np.stack([tables[n].loc[ids, SCORE_COLUMNS].to_numpy(float) for n in names])
    mean_scores = scores.mean(axis=0)  # (stands, classes)
    soft = np.asarray(CLASSES)[mean_scores.argmax(axis=1)]

    predicted = pd.DataFrame({n: tables[n].loc[ids, "predicted"].to_numpy() for n in names})
    unknown = sorted(set(predicted.to_numpy().ravel()).difference(CLASSES))
    if unknown:
        raise ValueError(f"Unknown predicted classes: {unknown}")
    votes = np.stack([(predicted.to_numpy() == c).sum(axis=1) for c in CLASSES], axis=1)
    # Ties go to the higher averaged probability, which is below one vote
    hard = np.asarray(CLASSES)[(votes + mean_scores * 1e-6).argmax(axis=1)]

    result = pd.DataFrame({"id": ids, "target": target.to_numpy()})
    for name in names:
        result[name] = predicted[name].to_numpy()
    result["soft"] = soft
    result["soft_probability"] = mean_scores.max(axis=1).round(4)
    result["hard"] = hard
    result["hard_votes"] = votes.max(axis=1)
    return result


def compare(stands: pd.DataFrame, names: list[str]) -> dict[str, Any]:
    columns = [*names, "soft", "hard"]
    scored = {c: stand_metrics(stands["target"], stands[c]) for c in columns}
    disagree = stands["soft"] != stands["hard"]
    soft_right = stands["soft"] == stands["target"]
    hard_right = stands["hard"] == stands["target"]
    return {
        "summary": {c: r[0] for c, r in scored.items()},
        "per_class": {c: r[1] for c, r in scored.items()},
        "disagreement": {
            "stands": int(len(stands)),
            "disagree": int(disagree.sum()),
            "disagree_soft_right": int((disagree & soft_right).sum()),
            "disagree_hard_right": int((disagree & hard_right).sum()),
            "disagree_both_wrong": int((disagree & ~soft_right & ~hard_right).sum()),
        },
    }


def format_comparison(result: dict[str, Any], names: list[str], title: str) -> str:
    summary, per_class = result["summary"], result["per_class"]
    columns = [*names, "soft", "hard"]
    short = {n: f"model {i + 1}" for i, n in enumerate(names)} | {"soft": "soft", "hard": "hard"}
    width = 10
    lines = [f"=== {title}: {result['disagreement']['stands']:,} stands, {len(names)} models"]
    lines += [f"  model {i + 1}: {n}" for i, n in enumerate(names)]
    lines += ["", f"{'':<19}" + "".join(f"{short[c]:>{width}}" for c in columns)]
    for key, label in SUMMARY_ROWS.items():
        lines.append(f"{label:<19}" + "".join(f"{summary[c][key]:>{width}.3f}" for c in columns))

    lines += ["", "F1 per class", f"{'':<7}{'stands':>8}" + "".join(
        f"{short[c]:>{width}}" for c in columns
    )]
    for name in CLASSES:
        support = int(per_class["soft"].loc[name, "support"])
        values = "".join(f"{per_class[c].loc[name, 'f1-score']:>{width}.3f}" for c in columns)
        lines.append(f"{name:<7}{support:>8,}{values}")

    d = result["disagreement"]
    share = d["disagree"] / d["stands"] if d["stands"] else 0.0
    best_single = max(names, key=lambda n: summary[n]["macro_f1"])
    diff = summary["soft"]["macro_f1"] - summary["hard"]["macro_f1"]
    winner = "soft" if diff > 0 else "hard" if diff < 0 else "neither"
    lines += [
        "",
        f"soft and hard ensemble differ for {d['disagree']:,} stands ({share:.1%}):"
        f" soft right {d['disagree_soft_right']:,}, hard right {d['disagree_hard_right']:,},"
        f" both wrong {d['disagree_both_wrong']:,}",
        f"macro F1: soft - hard = {diff:+.4f} ({winner} voting is better)",
        f"macro F1: best single model {short[best_single]} {summary[best_single]['macro_f1']:.3f},"
        f" soft {summary['soft']['macro_f1']:.3f}, hard {summary['hard']['macro_f1']:.3f}",
    ]
    if len(names) == 2:
        lines.append(
            "note: with 2 models, hard voting is a tie whenever they disagree, so it falls back"
            " to the averaged probability and can only differ from soft voting slightly"
        )
    return "\n".join(lines)


def save(result: dict[str, Any], stands: pd.DataFrame, output_dir: Path, prefix: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{prefix}_comparison.json"
    metrics = {
        "summary": result["summary"],
        "disagreement": result["disagreement"],
        "per_class": {c: df.to_dict(orient="index") for c, df in result["per_class"].items()},
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, default=int) + "\n", encoding="utf-8")
    per_class = pd.concat(result["per_class"], axis=1)
    per_class.columns = [f"{c}_{metric}" for c, metric in per_class.columns]
    per_class_path = output_dir / f"{prefix}_per_class.csv"
    per_class.to_csv(per_class_path)
    stands_path = output_dir / f"{prefix}_stands.csv"
    stands.to_csv(stands_path, index=False)
    return [metrics_path, per_class_path, stands_path]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="example: python -m tree_species.evaluation.ensemble_voting "
        "outputs/stand_metrics/*/*_mean_proba_stand_predictions_val.csv",
    )
    parser.add_argument(
        "predictions", type=Path, nargs="+", help="mean_proba stand prediction CSVs, one per model"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=STAND_METRICS_DIR / "ensembles",
        help="default: outputs/stand_metrics/ensembles/",
    )
    parser.add_argument("--name", default="ensemble", help="prefix of the saved files")
    args = parser.parse_args(argv)
    if len(args.predictions) < 2:
        parser.error("give at least two models' prediction files to ensemble")

    tables = read_predictions(args.predictions)
    names = list(tables)
    stands = ensemble(tables)
    result = compare(stands, names)
    split = args.predictions[0].stem.rsplit("_", 1)[-1]
    print(format_comparison(result, names, f"{split} stands"))

    output_dir = args.output_dir
    print()
    for path in save(result, stands, output_dir, f"{args.name}_{split}"):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
