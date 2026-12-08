from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width: int, expansion: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, expansion),
            nn.GELU(),
            nn.Linear(expansion, width),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.layers(value)


class ResidualWideDecoder(nn.Module):
    """Wide residual decoder with a direct linear gene-expression path."""

    def __init__(
        self,
        input_dim: int,
        n_genes: int,
        width: int = 2048,
        expansion: int = 4096,
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.project = nn.Sequential(nn.Linear(input_dim, width), nn.GELU())
        self.blocks = nn.Sequential(
            *(ResidualBlock(width, expansion) for _ in range(n_blocks))
        )
        self.output_norm = nn.LayerNorm(width)
        self.nonlinear_head = nn.Linear(width, n_genes)
        self.linear_skip = nn.Linear(input_dim, n_genes)

    def forward(self, embedding: torch.Tensor):
        normalized = self.input_norm(embedding)
        hidden = self.blocks(self.project(normalized))
        prediction = self.linear_skip(normalized) + self.nonlinear_head(
            self.output_norm(hidden)
        )
        return prediction, hidden
