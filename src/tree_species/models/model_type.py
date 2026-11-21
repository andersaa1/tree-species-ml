from enum import Enum


class ModelType(Enum):
    """Framework a registered model is built and trained with."""

    CNN = "CNN"  # Keras model, trained with model.fit
    TRANSFORMER = "TRANSFORMER"  # PyTorch model, trained with the PyTorch loop in train.py
