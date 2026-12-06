from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import keras

from tree_species.features.pixels import CLASSES
from tree_species.models.model_type import ModelType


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


def build_model_temporal(input_shape: tuple[int, ...], seed: int = 0) -> Any:
    """Build a 1D CNN over dates, using each date's bands and encoding channels as features."""
    if len(input_shape) != 3:
        raise ValueError("Temporal CNN expects input_shape=(dates, bands, channels)")

    layers = keras.layers
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            # Reshapes each date's band/channel values into features
            layers.Reshape((input_shape[0], input_shape[1] * input_shape[2])),
            layers.Conv1D(64, kernel_size=3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(128, kernel_size=3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(256, kernel_size=3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.GlobalAveragePooling1D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(len(CLASSES), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_pseudo_image(
    input_shape: tuple[int, ...],
    seed: int = 0,
):
    layers = keras.layers
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            # Flattens each sample so Dense maps it to a single 100-value vector
            layers.Flatten(),
            layers.Dense(100, activation="relu"),
            layers.Reshape((10, 10, 1)),  # the "pseudo-image"
            layers.Conv2D(32, 2, strides=1, padding="valid", activation="relu"),
            layers.Conv2D(64, 3, strides=1, padding="valid", activation="relu"),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(32, activation="relu"),
            layers.Dense(len(CLASSES), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_vision_transformer(input_shape: tuple[int, ...], seed: int = 0) -> Any:
    """Pretrained PyTorch ViT-B/16; torch is imported only when this model is requested."""
    if keras.backend.backend() == "tensorflow":
        # TensorFlow and PyTorch both bundle LLVM; importing torch after TensorFlow aborts.
        raise RuntimeError("vision_transformer needs KERAS_BACKEND=torch (TensorFlow is loaded)")
    from tree_species.models import vision_transformer

    return vision_transformer.build_vision_transformer(input_shape, seed)


def build_temporal_transformer(input_shape: tuple[int, ...], seed: int = 0) -> Any:
    """PyTorch transformer over dates (one token per date); torch is imported only when used."""
    if keras.backend.backend() == "tensorflow":
        raise RuntimeError("temporal_transformer needs KERAS_BACKEND=torch (TensorFlow is loaded)")
    from tree_species.models import temporal_transformer

    return temporal_transformer.build_temporal_transformer(input_shape, seed)


@dataclass(frozen=True)
class ModelBuilder:
    build: Callable[[tuple[int, ...], int], Any]
    model_type: ModelType


# Define new models here
MODEL_BUILDERS: dict[str, ModelBuilder] = {
    "simple": ModelBuilder(build_model_simple, ModelType.CNN),
    "temporal": ModelBuilder(build_model_temporal, ModelType.CNN),
    "pseudo_image": ModelBuilder(build_model_pseudo_image, ModelType.CNN),
    "vision_transformer": ModelBuilder(build_vision_transformer, ModelType.TRANSFORMER),
    "temporal_transformer": ModelBuilder(build_temporal_transformer, ModelType.TRANSFORMER),
}


def _get_builder(model_name: str) -> ModelBuilder:
    try:
        return MODEL_BUILDERS[model_name]
    except KeyError:
        available = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unknown model {model_name!r}. Available models: {available}") from None


def get_model_type(model_name: str) -> ModelType:
    """Framework of a registered architecture."""
    return _get_builder(model_name).model_type


def build_model(model_name: str, input_shape: tuple[int, ...], seed: int = 0) -> Any:
    """Build a registered architecture by name."""
    return _get_builder(model_name).build(input_shape, seed)
