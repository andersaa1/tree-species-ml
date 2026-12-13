"""Stack the best models of an Optuna all-models run with an L2 logistic-regression meta-model.

Run by scripts/stack_ensemble.sh. Two steps:

1. Features (needs a GPU for the transformers and Presto). Every <job>/best_model.* of --run-dir
   predicts the val and test pixels. Each stand then gets, per class, the mean, 25 % quantile,
   75 % quantile and standard deviation of its pixels' probabilities (7 classes x 4 = 28
   features per model). They are saved in <output-dir>/features/<job>_<split>.csv; a job whose
   files exist is not predicted again (--overwrite-features redoes it).

2. Stacking (minutes, CPU). Features standardised, then multinomial logistic regression with
   an L2 penalty, fitted on the val stands and scored on the test stands, for
     single_<job>  each model on its own         (28 features)
     best3         the three --best3 models      (84 features)
     all           every model of the run        (224 features)
   The L2 alpha of each group is chosen from --alphas by stratified --folds-fold (default 5)
   cross-validation on the val stands only, by --cv-metric (default macro F1 without MUU) of
   the out-of-fold predictions of all val stands together; a tie goes to the larger alpha. The
   model is then refitted on all val stands with that alpha and scored on test, which plays no
   part in the choice. Val metrics (files *_val_cv*) are the out-of-fold predictions at the
   chosen alpha: as the same folds chose it, they are slightly optimistic, test is not.

Output, in <output-dir>/ (default outputs/optuna_all_models/est_final_ensemble/):
  features/<job>_<split>.csv                    stand features of each model
  <group>/<group>_stacking_stand_metrics.json   the same stand metrics as the base models
  <group>/<group>_stacking_stand_predictions_<split>.csv / _stand_confusion_<split>.csv
  <group>/meta_model.joblib, coefficients.csv, settings.json
  <group>/alpha_cv.csv                          cross-validation score of every alpha
  summary.csv   every stacking group next to plain soft voting (mean of the members' mean
                pixel probabilities) of the same models, on val and test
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

from tree_species.evaluation.stand_evaluation import (  # noqa: E402
    format_report,
    save_results,
    stand_metrics,
)
from tree_species.features.pixels import CLASSES  # noqa: E402
from tree_species.models.optimize_all_models import (  # noqa: E402
    JOBS,
    OUTPUT_ROOT,
    PRESTO_WEIGHTS,
    job_name,
    log,
)

RUN_DIR = OUTPUT_ROOT / "est_final"
OUTPUT_DIR = OUTPUT_ROOT / "est_final_ensemble"
BEST3 = (
    "temporal_transformer_class_weights",
    "temporal_transformer_oversampling",
    "tempcnn_oversampling",
)
STATS = ("mean", "q25", "q75", "std")
STACK_SPLITS = ("val", "test")
ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
CV_METRICS = ("macro_f1_no_muu", "macro_f1", "kappa", "accuracy", "log_loss")
SUMMARY_METRICS = ("accuracy", "balanced_accuracy", "kappa", "macro_f1", "macro_f1_no_muu",
                   "weighted_f1")


# ---------------------------------------------------------------------------------------------
# Step 1: stand features from pixel predictions


def stand_features(labels: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    """One row per stand (sorted by id): target, n_pixels and <stat>_<class> features."""
    ids = labels["id"].to_numpy()
    if (labels.groupby("id")["target"].nunique() > 1).any():
        raise ValueError("some stands have pixels with different targets")
    grouped = pd.DataFrame(np.asarray(probabilities, dtype=np.float64), columns=CLASSES).groupby(ids)
    parts = {
        "mean": grouped.mean(),
        "q25": grouped.quantile(0.25),
        "q75": grouped.quantile(0.75),
        "std": grouped.std(ddof=0),  # 0 for a one-pixel stand
    }
    features = pd.concat([parts[s].add_prefix(f"{s}_") for s in STATS], axis=1)
    stands = labels.groupby("id").agg(target=("target", "first"), n_pixels=("target", "size"))
    out = stands.join(features)
    out.index.name = "id"
    return out.sort_index()


def feature_path(feature_dir: Path, job: str, split: str) -> Path:
    return feature_dir / f"{job}_{split}.csv"


def find_models(run_dir: Path) -> dict[str, Path]:
    """job -> best_model.keras/.pt of every job of the run that has one."""
    found = {}
    for model, balancing in JOBS:
        job = job_name(model, balancing)
        files = sorted((run_dir / job).glob("best_model.*"))
        if files:
            found[job] = files[0]
        else:
            log(f"note: no best model for {job} in {run_dir}; left out")
    return found


def load_data(settings: dict[str, Any], cache: dict[tuple, Any]) -> Any:
    from tree_species.models.optimize_all_models import load_estonia, load_subregion2

    if settings["data"] == "estonia":
        key = ("estonia", settings["split_dir"])
        if key not in cache:
            cache[key] = load_estonia(Path(settings["split_dir"]))
    else:
        key = ("subregion2", settings["pixel_dir"], settings["split_file"])
        if key not in cache:
            cache[key] = load_subregion2(Path(settings["pixel_dir"]), Path(settings["split_file"]))
    data = cache[key]
    if not (np.allclose(settings["scaler_mean"], data.scaler.mean)
            and np.allclose(settings["scaler_std"], data.scaler.std)):
        raise ValueError(f"{settings['job']} was trained with another band scaler than {key}")
    if tuple(settings["dates"]) != data.dates or tuple(settings["bands"]) != data.bands:
        raise ValueError(f"{settings['job']} was trained on other dates or bands than {key}")
    return data


def load_net(model_path: Path, settings: dict[str, Any], data: Any, presto_weights: Path) -> Any:
    """The optuna Net of the job, with the saved weights (so inputs are prepared as in training)."""
    from tree_species.models.optimize_all_models import Net

    net = Net(settings["model_name"], data, int(settings["seed"]), presto_weights)
    if model_path.suffix == ".keras":
        import keras

        net.model = keras.models.load_model(model_path, compile=False)
    else:
        import torch

        checkpoint = torch.load(model_path, map_location=net.device, weights_only=False)
        if settings["model_name"] == "temporal_transformer":
            from tree_species.models.temporal_transformer import (
                temporal_transformer_from_state_dict,
            )

            # Checkpoints from before the band mask inputs need band_mask_input=False
            net.model = temporal_transformer_from_state_dict(
                tuple(checkpoint["input_shape"]), checkpoint["state_dict"]
            ).to(net.device)
        else:
            net.model.load_state_dict(checkpoint["state_dict"])
    return net


def make_features(
    run_dir: Path, feature_dir: Path, presto_weights: Path, overwrite: bool
) -> list[str]:
    """Write the stand features of every model of the run; return the jobs that have them."""
    import torch

    from tree_species.models.optimize_all_models import predict

    feature_dir.mkdir(parents=True, exist_ok=True)
    models = find_models(run_dir)
    data_cache: dict[tuple, Any] = {}
    for job, model_path in models.items():
        paths = [feature_path(feature_dir, job, s) for s in STACK_SPLITS]
        if not overwrite and all(p.is_file() for p in paths):
            log(f"{job}: features exist, not predicted again")
            continue
        settings = json.loads((model_path.parent / "best_settings.json").read_text())
        data = load_data(settings, data_cache)
        log(f"{job}: loading {model_path}")
        net = load_net(model_path, settings, data, presto_weights)
        for split_name, path in zip(STACK_SPLITS, paths, strict=True):
            split = data.splits[split_name]
            log(f"  predicting {len(split):,} {split_name} pixels")
            features = stand_features(split.labels, predict(net, split))
            # Check that the reloaded model gives the stand metrics saved by the search
            predicted = np.asarray(CLASSES)[
                features[[f"mean_{c}" for c in CLASSES]].to_numpy().argmax(axis=1)
            ]
            macro_f1 = stand_metrics(features["target"], predicted)[0]["macro_f1"]
            saved = settings.get(f"{split_name}_metrics", {}).get("stand_macro_f1")
            check = "" if saved is None else f" (saved by the search: {saved:.4f})"
            if saved is not None and abs(saved - macro_f1) > 0.005:
                check += " WARNING: differs, check the model and data"
            log(f"  {split_name}: {len(features):,} stands, soft vote macro F1 {macro_f1:.4f}{check}")
            features.to_csv(path)
            log(f"  saved {path}")
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return [job for job in models if all(
        feature_path(feature_dir, job, s).is_file() for s in STACK_SPLITS)]


# ---------------------------------------------------------------------------------------------
# Step 2: stacking


def load_features(feature_dir: Path, jobs: list[str], split: str
                  ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Features of the jobs side by side (columns <job>__<stat>_<class>), targets, n_pixels."""
    tables = {}
    for job in jobs:
        path = feature_path(feature_dir, job, split)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run without --skip-predict first")
        tables[job] = pd.read_csv(path, index_col="id").sort_index()
    first = tables[jobs[0]]
    for job, table in tables.items():
        if not table.index.equals(first.index) or not table["target"].equals(first["target"]):
            raise ValueError(f"{job} and {jobs[0]} have different {split} stands or targets")
    feature_columns = [f"{s}_{c}" for s in STATS for c in CLASSES]
    X = pd.concat({job: t[feature_columns] for job, t in tables.items()}, axis=1)
    X.columns = [f"{job}__{col}" for job, col in X.columns]
    return X, first["target"], first["n_pixels"]


def score(target: pd.Series, n_pixels: pd.Series, scores: pd.DataFrame) -> dict[str, Any]:
    """Stand result as in stand_evaluation (summary, per_class, confusion_matrix, stands)."""
    scores = scores.reindex(columns=list(CLASSES), fill_value=0.0)
    predicted = np.asarray(CLASSES)[scores.to_numpy().argmax(axis=1)]
    stands = pd.DataFrame({"id": target.index, "target": target.to_numpy(),
                           "n_pixels": n_pixels.to_numpy(), "predicted": predicted})
    stands = pd.concat([stands, scores.add_prefix("score_").reset_index(drop=True)], axis=1)
    summary, per_class, matrix = stand_metrics(stands["target"], stands["predicted"])
    summary["n_pixels"] = int(n_pixels.sum())
    return {"summary": summary, "per_class": per_class, "confusion_matrix": matrix,
            "stands": stands}


def soft_vote(X: pd.DataFrame, jobs: list[str]) -> pd.DataFrame:
    """Mean over the jobs of their mean pixel probabilities, per class."""
    return pd.DataFrame(
        {c: X[[f"{j}__mean_{c}" for j in jobs]].mean(axis=1) for c in CLASSES}, index=X.index
    )


def cv_scorer(metric: str) -> Any:
    """score(y_true, proba, classes) for select_alpha; higher is better (log-loss is negated)."""
    def score(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
        if metric == "log_loss":
            from sklearn.metrics import log_loss

            return -float(log_loss(y_true, np.clip(proba, 1e-15, 1.0), labels=classes))
        return float(stand_metrics(y_true, classes[proba.argmax(axis=1)])[0][metric])

    return score


def stack(
    group: str,
    jobs: list[str],
    alphas: list[float],
    feature_dir: Path,
    output_dir: Path,
    *,
    cv_metric: str,
    class_weight: str | None,
    folds: int,
    seed: int,
    n_jobs: int,
) -> list[dict[str, Any]]:
    """Choose alpha by CV on val, refit on val, score on test, save; return summary rows."""
    import joblib

    from tree_species.models.train_meta_regression import fit_meta_model, select_alpha

    X_val, y_val, n_val = load_features(feature_dir, jobs, "val")
    X_test, y_test, n_test = load_features(feature_dir, jobs, "test")
    log(f"{group}: {len(jobs)} model(s), {X_val.shape[1]} features, "
        f"{len(X_val):,} val / {len(X_test):,} test stands; choosing alpha from "
        f"{', '.join(f'{a:g}' for a in sorted(alphas))} by {folds}-fold CV on val ({cv_metric})")

    alpha, cv_table, oof, classes = select_alpha(
        X_val.to_numpy(), y_val.to_numpy(), alphas, cv_scorer(cv_metric), class_weight, folds,
        seed, n_jobs,
    )
    for row in cv_table.itertuples():
        log(f"  alpha {row.alpha:>7g}: {cv_metric} {row.score:.4f} "
            f"(folds {row.fold_mean:.4f} +- {row.fold_std:.4f}){'  <- chosen' if row.chosen else ''}")
    if alpha in (min(alphas), max(alphas)) and len(set(alphas)) > 1:
        log(f"  note: alpha {alpha:g} is at the edge of the grid; consider widening --alphas")
    model = fit_meta_model(X_val.to_numpy(), y_val.to_numpy(), alpha, class_weight)
    results = {
        "val_cv": score(y_val, n_val, pd.DataFrame(oof, columns=classes, index=X_val.index)),
        "test": score(y_test, n_test, pd.DataFrame(model.predict_proba(X_test.to_numpy()),
                                                   columns=model.classes_, index=X_test.index)),
    }

    group_dir = output_dir / group
    for path in save_results(results, group_dir, f"{group}_stacking"):
        log(f"  saved {path}")
    cv_table.to_csv(group_dir / "alpha_cv.csv", index=False)
    joblib.dump(model, group_dir / "meta_model.joblib")
    lr = model[-1]
    pd.DataFrame(lr.coef_, index=pd.Index(lr.classes_, name="class"),
                 columns=X_val.columns).T.to_csv(group_dir / "coefficients.csv")
    settings = {
        "group": group, "members": jobs, "alpha": alpha, "C": 1 / alpha,
        "alpha_grid": sorted(alphas), "alpha_choice": f"{folds}-fold stratified CV on val, "
        f"{cv_metric} of the pooled out-of-fold predictions", "cv_metric": cv_metric,
        "class_weight": class_weight, "features": list(X_val.columns),
        "stats": STATS, "train_split": "val",
        "val_metrics": f"out of fold at the chosen alpha, {folds} folds (the folds that chose it)",
        "seed": seed, "feature_dir": str(feature_dir),
        "n_iter": [int(n) for n in np.atleast_1d(lr.n_iter_)],
    }
    (group_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print()
    print(format_report(f"{group} stacking (alpha {alpha:g}), test", results["test"]["summary"],
                        results["test"]["per_class"]))
    print()

    rows = []
    soft = {"val": score(y_val, n_val, soft_vote(X_val, jobs)),
            "test": score(y_test, n_test, soft_vote(X_test, jobs))}
    for method, val, test, a in (("stacking", results["val_cv"], results["test"], alpha),
                                 ("soft_vote", soft["val"], soft["test"], None)):
        row: dict[str, Any] = {"group": group, "method": method, "n_models": len(jobs),
                               "alpha": a, "members": " ".join(jobs)}
        for split_name, result in (("val", val), ("test", test)):
            row |= {f"{split_name}_{k}": result["summary"][k] for k in SUMMARY_METRICS}
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR,
                        help="Optuna all-models run folder with <job>/best_model.*")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--best3", nargs="+", default=list(BEST3), help="jobs of the best3 group")
    parser.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS),
                        help="L2 alphas to choose from by CV on val (one value: no choice)")
    parser.add_argument("--cv-metric", choices=CV_METRICS, default="macro_f1_no_muu",
                        help="what the CV on val maximises (log_loss: the lowest log-loss)")
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none",
                        help="class weights of the meta-model's loss")
    parser.add_argument("--folds", type=int, default=5, help="CV folds of the val stands")
    parser.add_argument("--jobs", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                        help="CV fits run in parallel (default: the Slurm CPUs, else 1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--presto-weights", type=Path, default=PRESTO_WEIGHTS)
    parser.add_argument("--skip-predict", action="store_true",
                        help="only stack, from the saved features")
    parser.add_argument("--overwrite-features", action="store_true",
                        help="predict again even when a model's features exist")
    args = parser.parse_args(argv)
    if min(args.alphas) <= 0:
        parser.error("--alphas must be positive")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.folds < 2:
        parser.error("--folds must be at least 2")

    feature_dir = args.output_dir / "features"
    if args.skip_predict:
        jobs = [job_name(*j) for j in JOBS
                if all(feature_path(feature_dir, job_name(*j), s).is_file() for s in STACK_SPLITS)]
    else:
        jobs = make_features(args.run_dir, feature_dir, args.presto_weights,
                             args.overwrite_features)
    if not jobs:
        raise SystemExit(f"no model features in {feature_dir}")
    missing = sorted(set(args.best3).difference(jobs))
    if missing:
        raise SystemExit(f"--best3 jobs without features: {', '.join(missing)}")
    log(f"stacking {len(jobs)} models: {', '.join(jobs)}")

    class_weight = None if args.class_weight == "none" else args.class_weight
    groups = [(f"single_{job}", [job]) for job in jobs]
    groups += [("best3", list(args.best3)), ("all", jobs)]
    rows = []
    for group, members in groups:
        rows += stack(group, members, args.alphas, feature_dir, args.output_dir,
                      cv_metric=args.cv_metric, class_weight=class_weight, folds=args.folds,
                      seed=args.seed, n_jobs=args.jobs)

    summary = pd.DataFrame(rows)
    path = args.output_dir / "summary.csv"
    summary.to_csv(path, index=False)
    shown = ["group", "method", "alpha", "val_macro_f1", "val_macro_f1_no_muu", "test_accuracy",
             "test_kappa", "test_macro_f1", "test_macro_f1_no_muu"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[shown].round(4).to_string(index=False))
    print("(alpha chosen by CV on val; val of stacking is out of fold at that alpha, "
          "val of soft_vote needs no fitting)")
    log(f"saved {path}")


if __name__ == "__main__":
    main()
