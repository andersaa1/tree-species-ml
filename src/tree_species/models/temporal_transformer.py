"""Temporal transformer for pixel time series: one token per date, cloudy dates masked out.

The usual way to apply self-attention to satellite pixel time series (e.g. Russwurm & Koerner
2020, "Self-attention for raw optical satellite time series classification"): each date's band
values become one token, a learned embedding marks the date's position, and attention ignores
cloudy dates instead of seeing them as zeros. About 0.5 M parameters, against 86 M for the
ImageNet ViT-B/16 of vision_transformer.py, so it trains from scratch in minutes per epoch.

Takes the same channels-last CNN encoding (N, T, B, 3) as the other models: channel 0 the
z-scored values, channel 1 the clear mask (the same for all bands of a date). Channel 2, the
scaled date, is not needed: all pixels share one date axis, so the date index is the position.
"""

import torch
from torch import nn

from tree_species.features.pixels import CLASSES


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        n_dates: int,
        n_bands: int,
        *,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        n_classes: int = len(CLASSES),
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_bands, d_model), nn.LayerNorm(d_model))
        self.position = nn.Parameter(torch.zeros(1, n_dates, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward,
            dropout,
            batch_first=True,
            norm_first=True,
        )
        # Nested tensors do not support norm_first layers; disabling avoids a warning
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, T, B, 3) encoded pixels -> (N, n_classes) logits."""
        values = x[..., 0]  # (N, T, B), cloudy cells are 0
        clear = x[..., 0, 1] > 0.5  # (N, T)
        # A pixel with no clear date would leave nothing to attend to; let it see every date
        clear = clear | ~clear.any(dim=1, keepdim=True)

        tokens = self.embed(values) + self.position
        tokens = self.encoder(tokens, src_key_padding_mask=~clear)
        # Mean of the clear dates' outputs
        weights = clear.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * weights).sum(dim=1) / weights.sum(dim=1)
        return self.head(pooled)


def build_temporal_transformer(input_shape: tuple[int, ...], seed: int = 0) -> TemporalTransformer:
    """Temporal transformer for (dates, bands, 3) inputs. Returns raw logits (no softmax)."""
    if len(input_shape) != 3 or input_shape[-1] != 3:
        raise ValueError("Temporal transformer expects input_shape=(dates, bands, 3)")
    torch.manual_seed(seed)
    n_dates, n_bands, _ = input_shape
    return TemporalTransformer(n_dates, n_bands)
