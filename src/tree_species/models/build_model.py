from collections.abc import Callable
from typing import Any

import keras

from tree_species.features.pixels import CLASSES


def build_model_simple(input_shape: tuple[int, ...], seed: int = 0) -> Any:
    """Build and compile a small 2D CNN for encoded pixel time series."""
    layers = keras.layers
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            layers.Conv2D(16, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(len(CLASSES), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# Define new models here
MODEL_BUILDERS: dict[str, Callable[[tuple[int, ...], int], Any]] = {
    "simple": build_model_simple,
}


def build_model(model_name: str, input_shape: tuple[int, ...], seed: int = 0) -> Any:
    """Build a registered architecture by name."""
    try:
        builder = MODEL_BUILDERS[model_name]
    except KeyError:
        available = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unknown model {model_name!r}. Available models: {available}") from None
    return builder(input_shape, seed)
