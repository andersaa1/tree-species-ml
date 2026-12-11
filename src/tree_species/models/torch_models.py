"""Build the PyTorch models by name without importing Keras.

build_model.py imports Keras, which with the TensorFlow backend cannot share a process with
PyTorch. Code that only needs the PyTorch models (train_vit_estonia, stand_evaluation) builds
them here instead.
"""

from typing import Any

TORCH_MODELS = ("vision_transformer", "temporal_transformer")


def build_torch_model(
    model_name: str, input_shape: tuple[int, ...], seed: int = 0, *, pretrained: bool = True
) -> Any:
    """Build a PyTorch model; pretrained only applies to vision_transformer's ImageNet weights.

    Pass pretrained=False when the weights are loaded from a saved checkpoint afterwards.
    """
    if model_name == "vision_transformer":
        from tree_species.models.vision_transformer import build_vision_transformer

        return build_vision_transformer(input_shape, seed, pretrained=pretrained)
    if model_name == "temporal_transformer":
        from tree_species.models.temporal_transformer import build_temporal_transformer

        return build_temporal_transformer(input_shape, seed)
    raise ValueError(f"Unknown PyTorch model {model_name!r}; available: {', '.join(TORCH_MODELS)}")
