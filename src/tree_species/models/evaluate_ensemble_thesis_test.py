"""Score the stacked ensembles of stack_ensemble.py on the thesis test set (Liis Lille's thesis).

Run by scripts/evaluate_ensemble_thesis_test.sh, after scripts/stack_ensemble.sh.

The thesis test set is the Subregion 2 test stands of final_split_clean.gpkg (clear-cut stands
removed with the thesis list). The est_final models never saw them: the new-test split removed
these stands and every stand in their 5 km grid cells before splitting the rest of Estonia. Their
pixels are the test split of --thesis-split-dir (default processed/cnn_splits_estonia, made by
scripts/split_pixels_estonia.sh from the same Estonia pixel tiles).

1. Features (GPU). Every <job>/best_model.* of --run-dir predicts the thesis test pixels, with
   the band scaler, dates and bands of its own training data, and each stand gets the same 28
   features per model as in stack_ensemble.py:
   <ensemble-dir>/features/<job>_thesis_test.csv (not redone unless --overwrite-features).
2. Scoring (CPU, seconds). Every group's saved meta-model (<ensemble-dir>/<group>/
   meta_model.joblib, fitted on the est_final val stands) predicts the thesis test stands as it
   is: nothing is refitted. Soft voting of the same models is scored beside it.

Output, in <ensemble-dir>/thesis_test/:
  <group>/<group>_stacking_stand_metrics.json, _stand_predictions_thesis_test.csv,
  _stand_confusion_thesis_test.csv, and the same for <group>_soft_vote
  summary.csv   every group, stacking and soft voting, on the thesis test stands
"""

import os

# The Keras models were trained with Keras's PyTorch backend (see optimize_all_models.py)
os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tree_species.evaluation.stand_evaluation import format_report, save_results  # noqa: E402
from tree_species.features.pixels import CLASSES, BandScaler  # noqa: E402
from tree_species.models.optimize_all_models import DATA_DIR, PRESTO_WEIGHTS, log  # noqa: E402
from tree_species.models.stack_ensemble import (  # noqa: E402
    OUTPUT_DIR,
    RUN_DIR,
    SUMMARY_METRICS,
    feature_path,
    find_models,
    load_features,
    load_net,
    score,
    soft_vote,
    stand_features,
)

THESIS_SPLIT_DIR = DATA_DIR / "processed" / "cnn_splits_estonia"
SPLIT = "thesis_test"
TEST_STANDS_FILENAME = "test_stands.csv"


def thesis_test_split(split_dir: Path, dates: tuple[str, ...], bands: tuple[str, ...]) -> Any:
    """The thesis test pixels on the given date axis (dates the split lacks are all cloudy)."""
    from tree_species.data.split_files import open_split
    from tree_species.models.optimize_all_models import Split

    saved = open_split(split_dir, "test")
    if tuple(saved.classes) != CLASSES:
        raise ValueError(f"{split_dir} has classes {saved.classes}, expected {CLASSES}")
    if tuple(saved.bands) != bands:
        raise ValueError(f"{split_dir} has bands {saved.bands}, the models use {bands}")
    if tuple(saved.dates) == dates:
        X = saved.X
    else:
        missing = [d for d in dates if d not in saved.dates]
        unused = [d for d in saved.dates if d not in dates]
        log(f"note: {split_dir} has other dates than the models: {len(missing)} model dates "
            f"missing there (left cloudy): {missing}; {len(unused)} dates unused: {unused}")
        position = {d: i for i, d in enumerate(saved.dates)}
        raw = np.asarray(saved.X)
        X = np.full((len(saved), len(dates), len(bands)), np.nan, dtype=np.float32)
        for j, d in enumerate(dates):
            if d in position:
                X[:, j] = raw[:, position[d]]
    return Split(X, saved.y, saved.labels)


def make_features(run_dir: Path, feature_dir: Path, split_dir: Path, presto_weights: Path,
                  overwrite: bool) -> list[str]:
    """Write every model's thesis test stand features; return the jobs that have them."""
    import torch

    from tree_species.models.optimize_all_models import Data, predict

    feature_dir.mkdir(parents=True, exist_ok=True)
    models = find_models(run_dir)
    splits: dict[tuple, Any] = {}
    for job, model_path in models.items():
        path = feature_path(feature_dir, job, SPLIT)
        if path.is_file() and not overwrite:
            log(f"{job}: thesis test features exist, not predicted again")
            continue
        settings = json.loads((model_path.parent / "best_settings.json").read_text())
        if settings.get("data") != "estonia":
            raise ValueError(f"{job} was trained on {settings.get('data')!r} data, not estonia")
        dates, bands = tuple(settings["dates"]), tuple(settings["bands"])
        if (dates, bands) not in splits:
            log(f"reading the thesis test split of {split_dir}")
            splits[dates, bands] = thesis_test_split(split_dir, dates, bands)
        split = splits[dates, bands]
        # The model's own training scaler, not the one of the thesis split folder
        scaler = BandScaler(mean=np.asarray(settings["scaler_mean"], dtype=np.float32),
                            std=np.asarray(settings["scaler_std"], dtype=np.float32))
        data = Data(splits={SPLIT: split}, dates=dates, bands=bands, scaler=scaler,
                    in_memory=False, source={"data": "estonia", "split_dir": str(split_dir)})
        log(f"{job}: loading {model_path}")
        net = load_net(model_path, settings, data, presto_weights)
        log(f"  predicting {len(split):,} thesis test pixels")
        features = stand_features(split.labels, predict(net, split))
        features.to_csv(path)
        log(f"  {len(features):,} stands, saved {path}")
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return [job for job in models if feature_path(feature_dir, job, SPLIT).is_file()]


def report_coverage(split_dir: Path, feature_dir: Path, jobs: list[str]) -> None:
    """How many thesis test stands have pixels (stands without any can't be scored)."""
    stands_file = split_dir / TEST_STANDS_FILENAME
    if not stands_file.is_file() or not jobs:
        return
    cohort = pd.read_csv(stands_file)
    scored = len(pd.read_csv(feature_path(feature_dir, jobs[0], SPLIT), usecols=["id"]))
    log(f"{scored:,} of the {len(cohort):,} thesis test stands have pixels and are scored")


def evaluate(ensemble_dir: Path, feature_dir: Path, output_dir: Path,
             groups: list[str] | None) -> pd.DataFrame:
    import joblib

    found = sorted(p.name for p in ensemble_dir.iterdir()
                   if (p / "meta_model.joblib").is_file() and (p / "settings.json").is_file())
    if groups:
        unknown = sorted(set(groups).difference(found))
        if unknown:
            raise SystemExit(f"no fitted meta-model in {ensemble_dir} for: {', '.join(unknown)}")
        found = [g for g in found if g in groups]
    if not found:
        raise SystemExit(f"no fitted meta-models in {ensemble_dir}; run stack_ensemble.sh first")

    rows = []
    for group in found:
        settings = json.loads((ensemble_dir / group / "settings.json").read_text())
        jobs = settings["members"]
        X, y, n = load_features(feature_dir, jobs, SPLIT)
        if list(X.columns) != settings["features"]:
            raise ValueError(f"{group}: the thesis test features differ from the meta-model's")
        model = joblib.load(ensemble_dir / group / "meta_model.joblib")
        results = {
            "stacking": score(y, n, pd.DataFrame(model.predict_proba(X.to_numpy()),
                                                 columns=model.classes_, index=X.index)),
            "soft_vote": score(y, n, soft_vote(X, jobs)),
        }
        for method, result in results.items():
            for path in save_results({SPLIT: result}, output_dir / group, f"{group}_{method}"):
                log(f"  saved {path}")
            rows.append({"group": group, "method": method, "n_models": len(jobs),
                         "alpha": settings["alpha"] if method == "stacking" else None,
                         "members": " ".join(jobs), "n_stands": result["summary"]["n_stands"],
                         **{k: result["summary"][k] for k in SUMMARY_METRICS}})
        if len(jobs) > 1:
            print()
            print(format_report(f"{group} stacking (alpha {settings['alpha']:g}), thesis test",
                                results["stacking"]["summary"], results["stacking"]["per_class"]))
    print()
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR,
                        help="Optuna all-models run folder with <job>/best_model.*")
    parser.add_argument("--ensemble-dir", type=Path, default=OUTPUT_DIR,
                        help="output folder of stack_ensemble.py, with the fitted meta-models")
    parser.add_argument("--thesis-split-dir", type=Path, default=THESIS_SPLIT_DIR,
                        help="split folder whose test split is the thesis test set")
    parser.add_argument("--groups", nargs="+",
                        help="groups to score, e.g. best3 all (default: every fitted group)")
    parser.add_argument("--presto-weights", type=Path, default=PRESTO_WEIGHTS)
    parser.add_argument("--skip-predict", action="store_true",
                        help="only score, from the saved thesis test features")
    parser.add_argument("--overwrite-features", action="store_true")
    args = parser.parse_args(argv)

    feature_dir = args.ensemble_dir / "features"
    if args.skip_predict:
        jobs = [p.name.removesuffix(f"_{SPLIT}.csv") for p in feature_dir.glob(f"*_{SPLIT}.csv")]
    else:
        if not (args.thesis_split_dir / "test_X.npy").is_file():
            raise SystemExit(f"{args.thesis_split_dir}/test_X.npy not found; "
                             "make it with scripts/split_pixels_estonia.sh")
        jobs = make_features(args.run_dir, feature_dir, args.thesis_split_dir,
                             args.presto_weights, args.overwrite_features)
    report_coverage(args.thesis_split_dir, feature_dir, jobs)

    output_dir = args.ensemble_dir / "thesis_test"
    summary = evaluate(args.ensemble_dir, feature_dir, output_dir, args.groups)
    path = output_dir / "summary.csv"
    summary.to_csv(path, index=False)
    shown = ["group", "method", "alpha", "n_stands", "accuracy", "kappa", "macro_f1",
             "macro_f1_no_muu"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[shown].round(4).to_string(index=False))
    print("(meta-models fitted on the est_final val stands, not refitted here)")
    log(f"saved {path}")


if __name__ == "__main__":
    main()
