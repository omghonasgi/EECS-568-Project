"""RETAIN with optional beta ablation (course Table 2).

Default behavior matches stock pyhealth.models.RETAIN (alpha + beta on).
Pass use_beta=False to fix the beta gate to 1 (slides' suggested ablation).

Also clamps sequence lengths to >= 1 so pack_padded_sequence does not crash when a
sum-pooled visit embedding is all zeros.
"""
from typing import Optional

import torch
import torch.nn as nn

from pyhealth.models import RETAIN
from pyhealth.models.retain import RETAINLayer


class AblationRETAINLayer(RETAINLayer):
    def __init__(
        self,
        feature_size: int,
        dropout: float = 0.5,
        use_beta: bool = True,
    ):
        super().__init__(feature_size=feature_size, dropout=dropout)
        self.use_beta = use_beta

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.dropout_layer(x)
        batch_size = x.size(0)
        if mask is None:
            lengths = torch.full(
                size=(batch_size,), fill_value=x.size(1), dtype=torch.int64
            )
        else:
            # clamp avoids RuntimeError when a pooled visit vector is all-zero
            lengths = torch.sum(mask.int(), dim=-1).cpu().clamp(min=1)

        rx = self.reverse_x(x, lengths)
        attn_alpha = self.compute_alpha(rx, lengths)

        if self.use_beta:
            attn_beta = self.compute_beta(rx, lengths)
        else:
            attn_beta = torch.ones_like(x)

        c = attn_alpha * attn_beta * x
        return torch.sum(c, dim=1)


class AblationRETAIN(RETAIN):
    """Same as PyHealth RETAIN; use_beta=False disables the beta gate for ablation."""

    def __init__(
        self,
        dataset,
        feature_keys,
        label_key,
        mode,
        embedding_dim: int = 128,
        dropout: float = 0.5,
        use_beta: bool = True,
        pretrained_emb: str = None,
        **kwargs,
    ):
        # Build stock RETAIN first, then swap in ablatable layers.
        super().__init__(
            dataset=dataset,
            feature_keys=feature_keys,
            label_key=label_key,
            mode=mode,
            pretrained_emb=pretrained_emb,
            embedding_dim=embedding_dim,
            dropout=dropout,
            **kwargs,
        )
        self.use_beta = use_beta
        self.retain = nn.ModuleDict(
            {
                key: AblationRETAINLayer(
                    feature_size=embedding_dim,
                    dropout=dropout,
                    use_beta=use_beta,
                )
                for key in feature_keys
            }
        )
