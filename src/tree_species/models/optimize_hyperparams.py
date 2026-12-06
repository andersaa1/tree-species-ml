import argparse
import gc
import json
import math
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import keras
import optuna

from tree_species.models.build_model import MODEL_BUILDERS, get_model_type
from tree_species.models.model_type import ModelType
from tree_species.models.train import (
    EARLY_STOPPING_METRICS,
    PROCESSED_PIXEL_DIR,
    REFERENCE_SPLIT_FILE,
    _fit_cnn,
    _fit_vision_transformer,
    _prepare_cnn_data,
    _validate_training_parameters,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HYPERPARAMETERS_PATH = PROJECT_ROOT / "conf" / "hyperparameters.toml"
TUNABLE_TRAINING_PARAMETERS = {"batch_size", "epochs", "patience"}
TUNABLE_TRANSFORMER_PARAMETERS = {"learning_rate", "weight_decay"}
TRAINING_PARAMETERS = {
    "batch_size",
    "epochs",
    "max_pixels_per_stand",
    "model_name",
    "patience",
    "seed",
    "subregion",
}
METRIC_DIRECTIONS = {
    "val_accuracy": "maximize",
    "val_loss": "minimize",
    # PyTorch models only: macro F1 over val pixels, or over val stands by soft voting
    "val_macro_f1": "maximize",
    "val_stand_macro_f1": "maximize",
}
F1_METRICS = {"val_macro_f1", "val_stand_macro_f1"}


def _require_table(config: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section [{key}] must be a table")
    return value


def _validate_search_space(search_space: Mapping[str, Any], model_type: ModelType) -> None:
    if not search_space:
        raise ValueError("Optuna search_space must define at least one parameter")

    tunable_parameters = set(TUNABLE_TRAINING_PARAMETERS)
    if model_type is ModelType.TRANSFORMER:
        tunable_parameters.update(TUNABLE_TRANSFORMER_PARAMETERS)
    allowed_fields = {
        "categorical": {"kind", "choices"},
        "int": {"kind", "low", "high", "step", "log"},
        "float": {"kind", "low", "high", "log"},
    }
    required_fields = {
        "categorical": {"kind", "choices"},
        "int": {"kind", "low", "high"},
        "float": {"kind", "low", "high"},
    }

    for name, definition in search_space.items():
        if name not in tunable_parameters:
            supported = ", ".join(sorted(tunable_parameters))
            raise ValueError(
                f"Unsupported tunable training parameter {name!r}; supported: {supported}"
            )
        if not isinstance(definition, dict):
            raise ValueError(f"Search-space definition for {name!r} must be a table")

        kind = definition.get("kind")
        if not isinstance(kind, str) or kind not in allowed_fields:
            raise ValueError(
                f"Search-space parameter {name!r} must have kind 'int', 'float', or 'categorical'"
            )
        if name in TUNABLE_TRANSFORMER_PARAMETERS and kind != "float":
            raise ValueError(f"Transformer parameter {name!r} must have kind 'float'")
        if name not in TUNABLE_TRANSFORMER_PARAMETERS and kind == "float":
            raise ValueError(
                f"Search-space parameter {name!r} must have kind 'int' or 'categorical'"
            )
        missing = required_fields[kind] - definition.keys()
        if missing:
            raise ValueError(
                f"Search-space parameter {name!r} is missing: {', '.join(sorted(missing))}"
            )
        unknown = definition.keys() - allowed_fields[kind]
        if unknown:
            raise ValueError(
                f"Search-space parameter {name!r} has unsupported fields: "
                f"{', '.join(sorted(unknown))}"
            )
        if kind == "categorical":
            choices = definition["choices"]
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"Categorical parameter {name!r} needs a non-empty choices list")
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in choices
            ):
                raise ValueError(
                    f"Categorical parameter {name!r} choices must be positive integers"
                )
        elif kind == "int":
            low, high = definition["low"], definition["high"]
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (low, high)):
                raise ValueError(f"Integer parameter {name!r} needs integer bounds")
            if low < 1 or high < low:
                raise ValueError(f"Integer parameter {name!r} needs positive, ordered bounds")
            step = definition.get("step", 1)
            if isinstance(step, bool) or not isinstance(step, int) or step < 1:
                raise ValueError(f"Integer parameter {name!r} step must be a positive integer")
            if not isinstance(definition.get("log", False), bool):
                raise ValueError(f"Integer parameter {name!r} log must be boolean")
            if definition.get("log", False) and step != 1:
                raise ValueError(f"Integer parameter {name!r} cannot combine log with step")
        elif kind == "float":
            low, high = definition["low"], definition["high"]
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in (low, high)
            ):
                raise ValueError(f"Float parameter {name!r} needs finite numeric bounds")
            if low < 0 or high <= low:
                raise ValueError(f"Float parameter {name!r} needs non-negative, ordered bounds")
            if name == "learning_rate" and low <= 0:
                raise ValueError("Learning-rate search bounds must be positive")
            log = definition.get("log", False)
            if not isinstance(log, bool):
                raise ValueError(f"Float parameter {name!r} log must be boolean")
            if log and low <= 0:
                raise ValueError(f"Float parameter {name!r} needs positive bounds for log sampling")

    if model_type is ModelType.TRANSFORMER:
        missing_transformer_parameters = TUNABLE_TRANSFORMER_PARAMETERS - search_space.keys()
        if missing_transformer_parameters:
            raise ValueError(
                "Transformer search_space must include: "
                + ", ".join(sorted(missing_transformer_parameters))
            )


def _suggest_parameters(trial: optuna.Trial, search_space: Mapping[str, Any]) -> dict[str, Any]:
    parameters: dict[str, Any] = {}
    for name, definition in search_space.items():
        kind = definition["kind"]
        if kind == "int":
            parameters[name] = trial.suggest_int(
                name,
                definition["low"],
                definition["high"],
                step=definition.get("step", 1),
                log=definition.get("log", False),
            )
        elif kind == "float":
            parameters[name] = trial.suggest_float(
                name,
                definition["low"],
                definition["high"],
                log=definition.get("log", False),
            )
        else:
            parameters[name] = trial.suggest_categorical(name, definition["choices"])
    return parameters


def _resolve_storage_url(storage_url: str, project_root: Path) -> str:
    prefix = "sqlite:///"
    if not storage_url.startswith(prefix) or storage_url == "sqlite:///:memory:":
        raise ValueError("Optuna storage must be a persistent SQLite URL")

    database_path = Path(storage_url[len(prefix) :])
    if not database_path.is_absolute():
        database_path = project_root / database_path
    database_path = database_path.resolve()
    database_path.parent.mkdir(parents=True, exist_ok=True)
    return f"{prefix}{database_path.as_posix()}"


def _result_path(study_name: str, output_dir: Path) -> Path:
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", study_name)
    return output_dir / f"{filename}_best.json"


def optimize_hyperparameters(
    model_name: str | None = None,
    config_path: str | Path = HYPERPARAMETERS_PATH,
    *,
    processed_dir: str | Path = PROCESSED_PIXEL_DIR,
    split_file: str | Path = REFERENCE_SPLIT_FILE,
) -> optuna.Study:
    """Run an Optuna search using the training and search-space settings in TOML."""
    config_path = Path(config_path)
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)

    training_config = _require_table(config, "training")
    optuna_config = _require_table(config, "optuna")
    search_space = optuna_config.get("search_space")
    if not isinstance(search_space, dict):
        raise ValueError("Configuration section [optuna.search_space] must be a table")

    configured_model_name = training_config.get("model_name")
    model_name = model_name or configured_model_name
    if not isinstance(model_name, str) or model_name not in MODEL_BUILDERS:
        available = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unknown model {model_name!r}. Available models: {available}")
    model_type = get_model_type(model_name)
    _validate_search_space(search_space, model_type)

    unknown_training_fields = training_config.keys() - TRAINING_PARAMETERS
    if unknown_training_fields:
        raise ValueError(
            "Unsupported training settings: " + ", ".join(sorted(unknown_training_fields))
        )

    base_study_name = optuna_config.get("study_name")
    direction = optuna_config.get("direction")
    metric = optuna_config.get("metric")
    n_trials = optuna_config.get("n_trials")
    storage_url = optuna_config.get("storage")
    if not isinstance(base_study_name, str) or not base_study_name:
        raise ValueError("[optuna].study_name must be a non-empty string")
    if not isinstance(direction, str) or direction not in {"maximize", "minimize"}:
        raise ValueError("[optuna].direction must be 'maximize' or 'minimize'")
    if (
        not isinstance(metric, str)
        or metric not in METRIC_DIRECTIONS
        or METRIC_DIRECTIONS[metric] != direction
    ):
        pairs = ", ".join(f"{m} with {d}" for m, d in METRIC_DIRECTIONS.items())
        raise ValueError(f"[optuna].metric and direction must be one of: {pairs}")
    if metric in F1_METRICS and model_type is not ModelType.TRANSFORMER:
        raise ValueError(f"{metric} is only recorded for the PyTorch transformers")
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("[optuna].n_trials must be a positive integer")
    if not isinstance(storage_url, str):
        raise ValueError("[optuna].storage must be a SQLite storage URL")

    seed = training_config.get("seed", 0)
    subregion = training_config.get("subregion", "Subregion2")
    max_pixels_per_stand = training_config.get("max_pixels_per_stand")
    training_parameters = {
        "epochs": training_config.get("epochs", 150),
        "batch_size": training_config.get("batch_size", 64),
        "patience": training_config.get("patience", 15),
    }
    _validate_training_parameters(**training_parameters)

    train_split, val_split, class_weight = _prepare_cnn_data(
        processed_dir,
        split_file,
        subregion=subregion,
        max_pixels_per_stand=max_pixels_per_stand,
        seed=seed,
    )

    resolved_storage_url = _resolve_storage_url(storage_url, PROJECT_ROOT)
    # The best-trial JSON goes next to the database, the one folder known to be writable
    output_dir = Path(resolved_storage_url.removeprefix("sqlite:///")).parent
    study_name = f"{base_study_name}-{model_name}"
    study = optuna.create_study(
        study_name=study_name,
        storage=resolved_storage_url,
        direction=direction,
        load_if_exists=True,
    )
    study.set_user_attr("model_name", model_name)
    study.set_user_attr("objective_metric", metric)

    def objective(trial: optuna.Trial) -> float:
        trial_parameters = _suggest_parameters(trial, search_space)
        current_parameters = {**training_parameters, **trial_parameters}
        current_training_parameters = {
            name: current_parameters[name] for name in TUNABLE_TRAINING_PARAMETERS
        }
        _validate_training_parameters(**current_training_parameters)

        if model_type is ModelType.CNN:
            keras.backend.clear_session()
            try:
                model, history = _fit_cnn(
                    model_name,
                    train_split,
                    val_split,
                    class_weight,
                    seed=seed,
                    epochs=current_parameters["epochs"],
                    batch_size=current_parameters["batch_size"],
                    patience=current_parameters["patience"],
                )
                metric_values = history.history.get(metric)
                if not metric_values:
                    raise ValueError(f"Training history does not contain metric {metric!r}")
                return float(max(metric_values) if direction == "maximize" else min(metric_values))
            finally:
                keras.backend.clear_session()

        import torch

        model = None
        try:
            model, history = _fit_vision_transformer(
                model_name,
                train_split,
                val_split,
                class_weight,
                seed=seed,
                epochs=current_parameters["epochs"],
                batch_size=current_parameters["batch_size"],
                patience=current_parameters["patience"],
                learning_rate=current_parameters["learning_rate"],
                weight_decay=current_parameters["weight_decay"],
                # Keep the weights that are best on the objective itself
                early_stopping_metric=(
                    metric if metric in EARLY_STOPPING_METRICS else "val_loss"
                ),
            )
            metric_values = history.history.get(metric)
            if not metric_values:
                raise ValueError(f"Training history does not contain metric {metric!r}")
            return float(max(metric_values) if direction == "maximize" else min(metric_values))
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    study.optimize(objective, n_trials=n_trials)

    best_trial = study.best_trial
    result = {
        "study_name": study.study_name,
        "model_name": model_name,
        "metric": metric,
        "direction": direction,
        "best_trial_number": best_trial.number,
        "best_value": best_trial.value,
        "best_params": best_trial.params,
        "trial_count": len(study.trials),
    }
    result_file = _result_path(study.study_name, output_dir)
    result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Best result saved to {result_file}")
    return study


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--config", type=Path, default=HYPERPARAMETERS_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_PIXEL_DIR)
    parser.add_argument("--split-file", type=Path, default=REFERENCE_SPLIT_FILE)
    args = parser.parse_args(argv)

    study = optimize_hyperparameters(
        args.model_name,
        args.config,
        processed_dir=args.processed_dir,
        split_file=args.split_file,
    )
    print(f"Best {study.user_attrs['objective_metric']}: {study.best_value}")
    print(f"Best parameters: {study.best_params}")


if __name__ == "__main__":
    main()
