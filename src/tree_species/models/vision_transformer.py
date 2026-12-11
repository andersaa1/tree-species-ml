"""ImageNet-pretrained ViT-B/16 (torchvision) adapted to encoded pixel time series.

Used e.g. in https://www.researchgate.net/publication/381393513 (Vision Transformer for flood
detection using Sentinel-1 and Sentinel-2 images).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ViT_B_16_Weights, vit_b_16

from tree_species.features.pixels import CLASSES

VIT_IMAGE_SIZE = 224


class PixelTimeSeriesViT(nn.Module):
    """Treat one pixel's (dates, bands) grid as an image and classify it with ViT-B/16.

    Input is the channels-last CNN encoding (N, T, B, 3): z-scored value, clear mask and scaled
    date. Those three channels take the place of RGB. Resizing to 224x224 happens here, on the
    training device, so the upsampled images are never stored in memory.
    """

    def __init__(self, vit: nn.Module, image_size: int = VIT_IMAGE_SIZE) -> None:
        super().__init__()
        self.vit = vit
        self.image_size = image_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2)  # (N, T, B, C) -> (N, C, T, B)
        # Nearest keeps each (date, band) cell a sharp block, so the clear mask stays 0/1.
        # With 14 bands every band is exactly one 16-pixel patch column wide; with 16 bands
        # (Sentinel-2 + Sentinel-1) a band is 14 pixels and patches straddle band borders.
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="nearest")
        return self.vit(x)


def build_vision_transformer(
    input_shape: tuple[int, ...],
    seed: int = 0,
    *,
    pretrained: bool = True,
) -> PixelTimeSeriesViT:
    """ViT-B/16 with a new head for CLASSES. Returns raw logits (no softmax).

    pretrained=False skips the ImageNet download, e.g. when rebuilding the model to load a
    saved state_dict.
    """
    if len(input_shape) != 3 or input_shape[-1] != 3:
        raise ValueError("Vision transformer expects input_shape=(dates, bands, 3)")

    torch.manual_seed(seed)
    vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
    vit.heads.head = nn.Linear(vit.heads.head.in_features, len(CLASSES))
    return PixelTimeSeriesViT(vit)
