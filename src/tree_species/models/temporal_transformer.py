"""Temporal transformer for pixel time series: one token per date, cloudy dates masked out.

The usual way to apply self-attention to satellite pixel time series (e.g. Russwurm & Koerner
2020, "Self-attention for raw optical satellite time series classification"): each date's band
values become one token, a learned embedding marks the date's position, and attention ignores
cloudy dates instead of seeing them as zeros. About 0.5 M parameters, against 86 M for the
ImageNet ViT-B/16 of vision_transformer.py, so it trains from scratch in minutes per epoch.

Takes the same channels-last CNN encoding (N, T, B, 3) as the other models: channel 0 the
z-scored values, channel 1 the per-band observed mask. Channel 2, the scaled date, is not
needed: all pixels share one date axis, so the date index is the position.

A date is attended to if any of its bands is observed. With Sentinel-1 bands appended to
Sentinel-2, dates that are cloudy for Sentinel-2 still carry VV/VH and are kept. With
band_mask_input (the default) each token also gets the mask of every band, so the model can tell
a missing band (stored as 0) from one at its mean. Checkpoints made before that option have
band_mask_input=False; temporal_transformer_from_state_dict picks the right one.
"""

from collections.abc import Mapping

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
        band_mask_input: bool = True,
    ) -> None:
        super().__init__()
        self.band_mask_input = band_mask_input
        n_inputs = 2 * n_bands if band_mask_input else n_bands
        self.embed = nn.Sequential(nn.Linear(n_inputs, d_model), nn.LayerNorm(d_model))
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
        observed = x[..., 1]  # (N, T, B), 1 where the band has a value
        values = x[..., 0] * observed  # missing cells are 0 whatever they hold
        # A date is usable if any band is observed (Sentinel-1 is there on cloudy dates)
        clear = observed.amax(dim=-1) > 0.5  # (N, T)
        # A pixel with no clear date would leave nothing to attend to; let it see every date
        clear = clear | ~clear.any(dim=1, keepdim=True)

        inputs = torch.cat([values, observed], dim=-1) if self.band_mask_input else values
        tokens = self.embed(inputs) + self.position
        tokens = self.encoder(tokens, src_key_padding_mask=~clear)
        # Mean of the clear dates' outputs
        weights = clear.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * weights).sum(dim=1) / weights.sum(dim=1)
        return self.head(pooled)


def build_temporal_transformer(
    input_shape: tuple[int, ...], seed: int = 0, *, band_mask_input: bool = True
) -> TemporalTransformer:
    """Temporal transformer for (dates, bands, 3) inputs. Returns raw logits (no softmax)."""
    if len(input_shape) != 3 or input_shape[-1] != 3:
        raise ValueError("Temporal transformer expects input_shape=(dates, bands, 3)")
    torch.manual_seed(seed)
    n_dates, n_bands, _ = input_shape
    return TemporalTransformer(n_dates, n_bands, band_mask_input=band_mask_input)


def temporal_transformer_from_state_dict(
    input_shape: tuple[int, ...], state_dict: Mapping[str, torch.Tensor]
) -> TemporalTransformer:
    """Rebuild a saved temporal transformer, with or without band mask inputs, and load it."""
    n_bands = input_shape[1]
    n_inputs = state_dict["embed.0.weight"].shape[1]
    if n_inputs not in (n_bands, 2 * n_bands):
        raise ValueError(f"Saved embedding takes {n_inputs} inputs, not {n_bands} bands")
    model = build_temporal_transformer(input_shape, band_mask_input=n_inputs == 2 * n_bands)
    model.load_state_dict(state_dict)
    return model
