"""Optuna search for one (model, class balancing) job of scripts/optimize_all_models.sh.

There are 8 jobs, numbered 0-7 (the Slurm array task id): every model of MODELS with both
BALANCING modes.

  models     pseudo_image, tempcnn (the Keras models of build_model.py, run with Keras's PyTorch
             backend), temporal_transformer, presto (pretrained, see train_presto_test.py)
  balancing  class_weights: balanced class weights in the loss, every pixel once per epoch
             oversampling:  class-aware resampling (tree_species.data.oversampling), no weights

All models are trained by the same PyTorch loop with AdamW and cross-entropy, so the jobs differ
only in the model and the balancing. Each trial trains up to --epochs epochs, scores validation
after every epoch and stops after --patience epochs without improvement of --metric; Optuna
maximises the best epoch's value and prunes trials that fall behind the median.

Data (--data):
  subregion2  the Subregion 2 pixel tiles (processed/cnn2d_pixels) with the thesis split
              (final_split_clean.gpkg), held in memory
  estonia     the memory-mapped split folder of scripts/split_pixels_estonia_new_test.sh
              (processed/cnn_split_estonia_new_test), read in shuffled blocks

Metrics (--metric), all on validation: pixel_macro_f1 (default), stand_macro_f1, or
stand_macro_f1_no_muu (stands by soft vote of their pixels' probabilities).

Output, in outputs/optuna_all_models/<name>/<model>_<balancing>/:
  trials.csv                                  every trial: parameters, state, val metrics
  best_model.keras / best_model.pt            the best trial's model at its best epoch
  best_settings.json                          its parameters, history and val metrics
  <job>_mean_proba_stand_metrics.json         its stand metrics on val and test
  <job>_mean_proba_stand_predictions_<split>.csv   stand predictions, for ensemble_voting
  <job>_mean_proba_stand_confusion_<split>.csv
The best files are replaced whenever a later trial beats them. All studies share one SQLite
database, outputs/optuna_all_models/optuna.db; --summarize collects the jobs' best results.
"""

import os

# Keras must use PyTorch (not TensorFlow) to share the training loop; set before keras loads
os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import tomllib  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tree_species.data.loading import SPLITS  # noqa: E402
from tree_species.data.oversampling import (  # noqa: E402
    class_sampling_factors,
    sample_class_aware_indices,
)
from tree_species.features.pixels import (  # noqa: E402
    CLASSES,
    BandScaler,
    class_weights,
    encode_pixels,
    encode_targets,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT.parent / "data"
SUBREGION2_PIXEL_DIR = DATA_DIR / "processed" / "cnn2d_pixels"
SUBREGION2_SPLIT_FILE = DATA_DIR / "5_split" / "final_split_clean.gpkg"
ESTONIA_SPLIT_DIR = DATA_DIR / "processed" / "cnn_split_estonia_new_test"
PRESTO_WEIGHTS = DATA_DIR / "external" / "presto" / "default_model.pt"
CONFIG_FILE = PROJECT_ROOT / "conf" / "optuna_all_models.toml"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "optuna_all_models"

MODELS = ("pseudo_image", "tempcnn", "temporal_transformer", "presto")
KERAS_MODELS = ("pseudo_image", "tempcnn")
BALANCING = ("class_weights", "oversampling")
JOBS = tuple((model, balancing) for model in MODELS for balancing in BALANCING)
DATASETS = ("subregion2", "estonia")
METRICS = ("pixel_macro_f1", "stand_macro_f1", "stand_macro_f1_no_muu")
TUNED = ("learning_rate", "weight_decay", "batch_size")

# Estonia train batches: BLOCKS_PER_BUFFER random blocks of BLOCK_ROWS rows are read together and
# shuffled (or resampled) among themselves, as in train_cnn_estonia.py
BLOCK_ROWS = 2_048
BLOCKS_PER_BUFFER = 64
EVAL_CHUNK_ROWS = 16_384
EVAL_BATCH = 2_048
LOG_SECONDS = 60


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def job_name(model: str, balancing: str) -> str:
    return f"{model}_{balancing}"


# ---------------------------------------------------------------------------------------------
# Data


@dataclass
class Split:
    """Raw pixels (N, T, B) with NaN = cloudy, class indices and pixel labels (id, target, x, y)."""

    X: np.ndarray
    y: np.ndarray
    labels: pd.DataFrame
    _latlons: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.y)

    def latlons(self) -> np.ndarray:
        if self._latlons is None:
            from tree_species.models.train_presto_test import latlons

            self._latlons = latlons(self.labels)
        return self._latlons


@dataclass
class Data:
    splits: dict[str, Split]
    dates: tuple[str, ...]
    bands: tuple[str, ...]
    scaler: BandScaler
    in_memory: bool
    source: dict[str, str]


def load_subregion2(pixel_dir: Path, split_file: Path) -> Data:
    from tree_species.data.pixels import add_reference_split, load_pixel_tiles

    log(f"loading Subregion 2 pixel tiles from {pixel_dir}")
    pixels = add_reference_split(load_pixel_tiles(pixel_dir), split_file, subregion="Subregion2")
    splits = {}
    for name in SPLITS:
        pos = np.flatnonzero(pixels.labels["dataset_split"].eq(name))
        labels = pixels.labels.iloc[pos].reset_index(drop=True)
        splits[name] = Split(np.ascontiguousarray(pixels.X[pos]), encode_targets(labels["target"]),
                             labels)
    return Data(
        splits=splits,
        dates=pixels.dates,
        bands=pixels.bands,
        scaler=BandScaler.fit(splits["train"].X),
        in_memory=True,
        source={"data": "subregion2", "pixel_dir": str(pixel_dir), "split_file": str(split_file)},
    )


def load_estonia(split_dir: Path) -> Data:
    from tree_species.data.split_files import open_split
    from tree_species.models.train_cnn_estonia import ACCEPTED_SPLIT_FILES

    meta = json.loads((split_dir / "meta.json").read_text(encoding="utf-8"))
    if Path(meta["split_file"]).name not in ACCEPTED_SPLIT_FILES:
        raise ValueError(f"{split_dir} was built from {meta['split_file']}")
    if tuple(meta["classes"]) != CLASSES:
        raise ValueError(f"{split_dir} has classes {meta['classes']}, expected {CLASSES}")
    log(f"opening the Estonia split folder {split_dir}")
    saved = {name: open_split(split_dir, name) for name in SPLITS
             if (split_dir / f"{name}_X.npy").is_file()}
    train = saved["train"]
    return Data(
        splits={name: Split(s.X, s.y, s.labels) for name, s in saved.items()},
        dates=train.dates,
        bands=train.bands,
        scaler=train.scaler,
        in_memory=False,
        source={"data": "estonia", "split_dir": str(split_dir),
                "split_file": str(meta["split_file"])},
    )


def train_batches(
    split: Split,
    batch_size: int,
    rng: np.random.Generator,
    factors: np.ndarray | None,
    in_memory: bool,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(raw pixels, row numbers) of one epoch, shuffled or class-aware resampled."""
    n = len(split)
    if in_memory:
        buffers: Iterator[np.ndarray] = iter([np.arange(n)])
    else:
        starts = np.arange(0, n, BLOCK_ROWS)
        rng.shuffle(starts)
        buffers = (
            np.sort(starts[i : i + BLOCKS_PER_BUFFER])
            for i in range(0, len(starts), BLOCKS_PER_BUFFER)
        )
    for buffer in buffers:
        if in_memory:
            rows, raw = buffer, split.X
        else:
            rows = np.concatenate([np.arange(s, min(s + BLOCK_ROWS, n)) for s in buffer])
            raw = np.concatenate([np.asarray(split.X[s : min(s + BLOCK_ROWS, n)]) for s in buffer])
        if factors is None:
            order = rng.permutation(len(rows))
        else:
            order = sample_class_aware_indices(split.y[rows], factors, rng)
        for b in range(0, len(order), batch_size):
            pick = order[b : b + batch_size]
            yield raw[pick], rows[pick]


def eval_batches(split: Split, batch_size: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(raw pixels, row numbers) in order, reading bounded chunks."""
    for start in range(0, len(split), EVAL_CHUNK_ROWS):
        stop = min(start + EVAL_CHUNK_ROWS, len(split))
        raw = np.asarray(split.X[start:stop])
        for b in range(0, len(raw), batch_size):
            yield raw[b : b + batch_size], np.arange(start + b, min(start + b + batch_size, stop))


# ---------------------------------------------------------------------------------------------
# Models: one interface for Keras and PyTorch models


class Net:
    """A model of MODELS with log-probability outputs, for one PyTorch training loop."""

    def __init__(self, model_name: str, data: Data, seed: int, presto_weights: Path) -> None:
        import torch

        self.name = model_name
        self.keras = model_name in KERAS_MODELS
        self.data = data
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        n_dates, n_bands = len(data.dates), len(data.bands)
        self.input_shape: tuple[int, ...] = (n_dates, n_bands, 3)
        if model_name in KERAS_MODELS:
            import keras

            from tree_species.models.build_model import build_model

            if keras.backend.backend() != "torch":
                raise RuntimeError("Keras models need KERAS_BACKEND=torch in this search")
            self.model = build_model(model_name, self.input_shape, seed=seed)
        elif model_name == "temporal_transformer":
            from tree_species.models.temporal_transformer import build_temporal_transformer

            self.model = build_temporal_transformer(self.input_shape, seed).to(self.device)
        elif model_name == "presto":
            from tree_species.models.train_presto_test import (
                DYNAMIC_WORLD_MISSING,
                MISSING_CHANNELS,
                PRESTO_CHANNELS,
                load_presto,
                month_axis,
            )

            months, _ = month_axis(data.dates)
            self.start_month, self.n_months = months[0].month - 1, len(months)
            self.input_shape = (self.n_months, PRESTO_CHANNELS)
            self.model = load_presto(presto_weights, len(CLASSES)).to(self.device)
            self.mask = torch.zeros(1, self.n_months, PRESTO_CHANNELS, device=self.device)
            self.mask[:, :, list(MISSING_CHANNELS)] = 1
            self.dw_missing = DYNAMIC_WORLD_MISSING
        else:
            raise ValueError(f"Unknown model {model_name!r}; available: {', '.join(MODELS)}")

    def parameters(self) -> list[Any]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def log_probs(self, raw: np.ndarray, rows: np.ndarray, split: Split, training: bool) -> Any:
        import torch
        import torch.nn.functional as F

        if self.name == "presto":
            from tree_species.models.train_presto_test import presto_inputs

            x, _, _ = presto_inputs(raw, self.data.dates, self.data.bands)
            n = len(x)
            self.model.train(training)
            logits = self.model(
                torch.from_numpy(x).to(self.device),
                dynamic_world=torch.full((n, self.n_months), self.dw_missing, device=self.device),
                latlons=torch.from_numpy(split.latlons()[rows]).to(self.device),
                mask=self.mask.expand(n, -1, -1),
                month=self.start_month,
            )
            return F.log_softmax(logits, dim=1)
        x = torch.from_numpy(encode_pixels(raw, self.data.dates, self.data.scaler)).to(self.device)
        if self.keras:
            # The Keras models end in a softmax layer
            return torch.log(self.model(x, training=training).clamp_min(1e-7))
        self.model.train(training)
        return F.log_softmax(self.model(x), dim=1)

    def regularization(self) -> Any:
        """Keras layer penalties (TempCNN's L2), which a PyTorch loop must add itself."""
        return sum(self.model.losses) if self.keras and self.model.losses else 0.0

    def get_state(self) -> Any:
        if self.keras:
            return [np.array(w, copy=True) for w in self.model.get_weights()]
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def set_state(self, state: Any) -> None:
        if self.keras:
            self.model.set_weights(state)
        else:
            self.model.load_state_dict(state)

    def save(self, path_stem: Path, settings: dict[str, Any]) -> Path:
        import torch

        if self.keras:
            path = path_stem.with_suffix(".keras")
            self.model.save(path)
        else:
            path = path_stem.with_suffix(".pt")
            torch.save({**settings, "state_dict": self.model.state_dict()}, path)
        return path


def predict(net: Net, split: Split) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for raw, rows in eval_batches(split, EVAL_BATCH):
            out.append(torch.exp(net.log_probs(raw, rows, split, training=False)).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, len(CLASSES)), dtype=np.float32)


def score(split: Split, probabilities: np.ndarray) -> tuple[dict[str, float], dict[str, Any]]:
    """Pixel and stand metrics (flat dict), and the stand results for save_results."""
    from tree_species.evaluation.stand_evaluation import aggregate_to_stands, stand_metrics

    names = np.asarray(CLASSES)
    pixel, _, _ = stand_metrics(names[split.y], names[probabilities.argmax(axis=1)])
    stands = aggregate_to_stands(split.labels, probabilities, "mean_proba")
    stand, per_class, matrix = stand_metrics(stands["target"], stands["predicted"])
    stand["n_pixels"] = int(len(split))
    values = {f"pixel_{k}": v for k, v in pixel.items() if k != "n_stands"}
    values |= {f"stand_{k}": v for k, v in stand.items()}
    values["pixel_n"] = int(len(split))
    result = {
        "summary": stand, "per_class": per_class, "confusion_matrix": matrix, "stands": stands
    }
    return values, result


# ---------------------------------------------------------------------------------------------
# Search


def load_search_space(config_file: Path, model: str) -> dict[str, dict[str, Any]]:
    with config_file.open("rb") as f:
        config = tomllib.load(f)
    space = config.get(model)
    if not isinstance(space, dict) or set(space) != set(TUNED):
        raise ValueError(f"[{model}] in {config_file} must define exactly {', '.join(TUNED)}")
    for name, d in space.items():
        if d.get("kind") not in ("float", "int", "categorical"):
            raise ValueError(f"{model}.{name}: kind must be float, int or categorical")
    return space


def suggest(trial: Any, space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    params = {}
    for name, d in space.items():
        if d["kind"] == "float":
            params[name] = trial.suggest_float(name, d["low"], d["high"], log=d.get("log", False))
        elif d["kind"] == "int":
            params[name] = trial.suggest_int(
                name, d["low"], d["high"], step=d.get("step", 1), log=d.get("log", False)
            )
        else:
            params[name] = trial.suggest_categorical(name, d["choices"])
    return params


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def write_trials(study: Any, path: Path) -> None:
    frame = study.trials_dataframe(
        attrs=("number", "value", "state", "params", "user_attrs", "duration")
    )
    frame.to_csv(path, index=False)


def save_best(
    net: Net,
    data: Data,
    job_dir: Path,
    job: str,
    settings: dict[str, Any],
    val_result: dict[str, Any],
) -> None:
    """Model, settings, and stand metrics/predictions on val and (if present) test."""
    from tree_species.evaluation.stand_evaluation import save_results

    for old in job_dir.glob("best_model.*"):
        old.unlink()
    results = {"val": val_result}
    if "test" in data.splits:
        test_values, results["test"] = score(data.splits["test"], predict(net, data.splits["test"]))
        settings["test_metrics"] = test_values
        log(
            f"  test: stand macro F1 {test_values['stand_macro_f1']:.4f}, without MUU "
            f"{test_values['stand_macro_f1_no_muu']:.4f}, pixel macro F1 "
            f"{test_values['pixel_macro_f1']:.4f}"
        )
    model_path = net.save(job_dir / "best_model", settings)
    for path in save_results(results, job_dir, f"{job}_mean_proba"):
        log(f"  saved {path}")
    (job_dir / "best_settings.json").write_text(
        json.dumps({**settings, "model_file": model_path.name}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    log(f"  saved {model_path}")


def run_job(
    model: str,
    balancing: str,
    data: Data,
    *,
    name: str,
    metric: str,
    epochs: int,
    trials: int,
    patience: int,
    seed: int,
    config_file: Path,
    storage: Path,
    output_root: Path,
    presto_weights: Path,
) -> Any:
    import optuna
    import torch
    import torch.nn.functional as F

    job = job_name(model, balancing)
    job_dir = output_root / name / job
    job_dir.mkdir(parents=True, exist_ok=True)
    space = load_search_space(config_file, model)
    storage.parent.mkdir(parents=True, exist_ok=True)
    # Eight jobs share the database file; wait for each other's writes instead of failing
    rdb = optuna.storages.RDBStorage(
        f"sqlite:///{storage.resolve().as_posix()}",
        engine_kwargs={"connect_args": {"timeout": 600}},
    )
    study = optuna.create_study(
        study_name=f"{safe_name(name)}-{job}",
        storage=rdb,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )
    previous = study.user_attrs.get("metric")
    if previous is not None and previous != metric:
        raise ValueError(
            f"study {study.study_name} optimises {previous}; use another --name for {metric}"
        )
    for key, value in {"model": model, "balancing": balancing, "metric": metric,
                       **data.source}.items():
        study.set_user_attr(key, value)

    train, val = data.splits["train"], data.splits["val"]
    weights = (
        torch.tensor(class_weights(train.y)) if balancing == "class_weights" else None
    )
    factors = (
        class_sampling_factors(train.y, num_classes=len(CLASSES))
        if balancing == "oversampling" else None
    )
    log(
        f"job {job}: {len(train):,} train / {len(val):,} val pixels, metric {metric}, "
        f"up to {epochs} epochs (patience {patience}), {trials} trials, study {study.study_name}"
    )
    if weights is not None:
        log("class weights: " + ", ".join(f"{c} {w:.2f}" for c, w in zip(CLASSES, weights.tolist(),
                                                                          strict=True)))
    else:
        log("oversampling factors: " + ", ".join(f"{c} {f:.2f}" for c, f in zip(CLASSES, factors,
                                                                               strict=True)))

    def objective(trial: Any) -> float:
        params = suggest(trial, space)
        trial_seed = seed + trial.number
        rng = np.random.default_rng(trial_seed)
        net = Net(model, data, trial_seed, presto_weights)
        w = weights.to(net.device) if weights is not None else None
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
        )
        log(f"trial {trial.number}: {params}")
        best: dict[str, Any] | None = None
        history, stale, started = [], 0, time.monotonic()
        for epoch in range(1, epochs + 1):
            losses, last = [], time.monotonic()
            for raw, rows in train_batches(train, params["batch_size"], rng, factors,
                                           data.in_memory):
                y = torch.from_numpy(train.y[rows]).to(net.device)
                logp = net.log_probs(raw, rows, train, training=True)
                per_pixel = F.nll_loss(logp, y, reduction="none")
                loss = (per_pixel * w[y]).mean() if w is not None else per_pixel.mean()
                loss = loss + net.regularization()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                if time.monotonic() - last > LOG_SECONDS:
                    last = time.monotonic()
                    log(f"  epoch {epoch}: {len(losses):,} batches, loss {np.mean(losses):.4f}")
            values, val_result = score(val, predict(net, val))
            value = values[metric]
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **values})
            improved = best is None or value > best["value"]
            log(
                f"  epoch {epoch}: loss {np.mean(losses):.4f}, val {metric} {value:.4f}, "
                f"pixel macro F1 {values['pixel_macro_f1']:.4f}, stand macro F1 "
                f"{values['stand_macro_f1']:.4f} (without MUU "
                f"{values['stand_macro_f1_no_muu']:.4f}){' *' if improved else ''}"
            )
            if improved:
                best = {"value": value, "epoch": epoch, "values": values, "result": val_result,
                        "state": net.get_state()}
                stale = 0
            else:
                stale += 1
            trial.report(value, epoch)
            if stale >= patience:
                break
            if trial.should_prune():
                trial.set_user_attr("epochs_run", epoch)
                raise optuna.TrialPruned()

        assert best is not None
        trial.set_user_attr("best_epoch", best["epoch"])
        trial.set_user_attr("epochs_run", len(history))
        trial.set_user_attr("minutes", round((time.monotonic() - started) / 60, 2))
        for key, v in best["values"].items():
            trial.set_user_attr(f"val_{key}", v)

        completed = [t.value for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE and t.number != trial.number]
        if not completed or best["value"] > max(completed):
            log(f"trial {trial.number} is the best of {job} so far ({best['value']:.4f})")
            net.set_state(best["state"])
            settings = {
                "job": job,
                "model_name": model,
                "balancing": balancing,
                "trial": trial.number,
                "metric": metric,
                "value": best["value"],
                "best_epoch": best["epoch"],
                "params": params,
                "seed": trial_seed,
                "classes": CLASSES,
                "input_shape": net.input_shape,
                "dates": data.dates,
                "bands": data.bands,
                "scaler_mean": data.scaler.mean.tolist(),
                "scaler_std": data.scaler.std.tolist(),
                **data.source,
                "val_metrics": best["values"],
                "history": history,
            }
            save_best(net, data, job_dir, job, settings, best["result"])
        value = float(best["value"])
        del net, optimizer, best
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return value

    def after_trial(study: Any, _trial: Any) -> None:
        write_trials(study, job_dir / "trials.csv")

    study.optimize(objective, n_trials=trials, callbacks=[after_trial])
    write_trials(study, job_dir / "trials.csv")
    log(f"done: best {metric} {study.best_value:.4f} (trial {study.best_trial.number})")
    return study


def summarize(name: str, output_root: Path) -> pd.DataFrame:
    """One row per job with the best trial's val (and test) metrics -> <name>/summary.csv."""
    rows = []
    for model, balancing in JOBS:
        path = output_root / name / job_name(model, balancing) / "best_settings.json"
        if not path.is_file():
            rows.append({"job": job_name(model, balancing), "status": "no completed trial"})
            continue
        s = json.loads(path.read_text(encoding="utf-8"))
        row = {"job": s["job"], "status": "ok", "trial": s["trial"], "best_epoch": s["best_epoch"],
               "metric": s["metric"], "value": s["value"], **s["params"]}
        for split, key in (("val", "val_metrics"), ("test", "test_metrics")):
            for metric in ("pixel_macro_f1", "stand_accuracy", "stand_macro_f1",
                           "stand_macro_f1_no_muu", "stand_kappa"):
                if key in s:
                    row[f"{split}_{metric}"] = s[key][metric]
        rows.append(row)
    frame = pd.DataFrame(rows)
    out = output_root / name / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(frame.round(4).to_string(index=False))
    print(f"\nsaved {out}")
    return frame


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="run name: folder and study name prefix")
    parser.add_argument("--job", type=int, choices=range(len(JOBS)),
                        help="job number 0-7: " + ", ".join(
                            f"{i} {job_name(*j)}" for i, j in enumerate(JOBS)))
    parser.add_argument("--summarize", action="store_true", help="collect the jobs' best results")
    parser.add_argument("--check", action="store_true",
                        help="only check the arguments (used by the launcher before submitting)")
    parser.add_argument("--data", choices=DATASETS, default="subregion2")
    parser.add_argument("--metric", choices=METRICS, default="pixel_macro_f1")
    parser.add_argument("--epochs", type=int, default=10, help="most epochs per trial")
    parser.add_argument("--trials", type=int, default=20, help="trials per job")
    parser.add_argument("--patience", type=int, default=3,
                        help="stop a trial after this many epochs without improvement")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    parser.add_argument("--storage", type=Path, default=OUTPUT_ROOT / "optuna.db",
                        help="SQLite database file shared by the jobs")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--subregion2-pixel-dir", type=Path, default=SUBREGION2_PIXEL_DIR)
    parser.add_argument("--subregion2-split-file", type=Path, default=SUBREGION2_SPLIT_FILE)
    parser.add_argument("--estonia-split-dir", type=Path, default=ESTONIA_SPLIT_DIR)
    parser.add_argument("--presto-weights", type=Path, default=PRESTO_WEIGHTS)
    args = parser.parse_args(argv)

    if args.summarize:
        summarize(args.name, args.output_root)
        return
    if min(args.epochs, args.trials, args.patience) < 1:
        parser.error("--epochs, --trials and --patience must be at least 1")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.name):
        parser.error("--name may only contain letters, digits, '.', '_' and '-'")
    for model in MODELS:
        load_search_space(args.config, model)
    if args.check:
        return
    if args.job is None:
        parser.error("give --job (0-7) or --summarize")
    model, balancing = JOBS[args.job]
    if model == "presto" and not args.presto_weights.is_file():
        parser.error(f"Presto weights not found: {args.presto_weights}")
    data = (
        load_subregion2(args.subregion2_pixel_dir, args.subregion2_split_file)
        if args.data == "subregion2"
        else load_estonia(args.estonia_split_dir)
    )
    for split_name, split in data.splits.items():
        log(f"  {split_name}: {len(split):,} pixels, {split.labels['id'].nunique():,} stands")
    run_job(
        model,
        balancing,
        data,
        name=args.name,
        metric=args.metric,
        epochs=args.epochs,
        trials=args.trials,
        patience=args.patience,
        seed=args.seed,
        config_file=args.config,
        storage=args.storage,
        output_root=args.output_root,
        presto_weights=args.presto_weights,
    )


if __name__ == "__main__":
    main()
