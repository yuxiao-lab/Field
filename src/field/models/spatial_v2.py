"""Flow model with a capacity-controlled spatial branch."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .model import SinusoidalTimeEmbedding


def _mlp(input_dim: int, widths: tuple[int, ...], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = int(input_dim)
    for width in widths:
        layers.extend(
            [
                nn.Linear(current, int(width)),
                nn.LayerNorm(int(width)),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
            ]
        )
        current = int(width)
    return nn.Sequential(*layers)


class DecoupledSpatialFlowModel(nn.Module):
    """Use separate spatial flow and optionally separate growth trunks."""

    def __init__(
        self,
        spatial_dim: int,
        gene_latent_dim: int,
        time_feature_dim: int,
        hidden_dim: int = 512,
        depth: int = 3,
        time_dim: int = 64,
        dropout: float = 0.5,
        num_stages: int = 0,
        stage_emb_dim: int = 0,
        output_init_scale: float = 1e-2,
        spatial_gene_dim: int = 64,
        spatial_hidden_dims: tuple[int, ...] = (256, 128),
        spatial_dropout: float = 0.2,
        separate_growth_trunk: bool = False,
        growth_hidden_dims: tuple[int, ...] = (128, 64),
        growth_dropout: float = 0.5,
        cluster_context_dim: int = 0,
        cluster_context_hidden_dim: int = 256,
        cluster_context_dropout: float = 0.2,
    ):
        super().__init__()
        self.spatial_dim = int(spatial_dim)
        self.gene_latent_dim = int(gene_latent_dim)
        self.state_dim = self.spatial_dim + self.gene_latent_dim
        self.time_feature_dim = int(time_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.time_dim = int(time_dim)
        self.num_stages = int(num_stages)
        self.stage_emb_dim = int(stage_emb_dim) if self.num_stages > 0 else 0
        self.spatial_gene_dim = int(spatial_gene_dim)
        self.spatial_hidden_dims = tuple(int(value) for value in spatial_hidden_dims)
        self.separate_growth_trunk = bool(separate_growth_trunk)
        self.growth_hidden_dims = tuple(int(value) for value in growth_hidden_dims)
        self.cluster_context_dim = int(cluster_context_dim)

        self.time_emb = SinusoidalTimeEmbedding(self.time_dim)
        self.stage_embedding = (
            nn.Embedding(self.num_stages, self.stage_emb_dim)
            if self.stage_emb_dim > 0
            else None
        )
        self.gene_stage_embedding = (
            nn.Embedding(self.num_stages, self.stage_emb_dim)
            if self.stage_emb_dim > 0
            else None
        )
        base_context_dim = self.time_feature_dim + self.time_dim + 2 * self.stage_emb_dim
        self.cluster_context_encoder = (
            nn.Sequential(
                nn.Linear(self.gene_latent_dim, int(cluster_context_hidden_dim)),
                nn.LayerNorm(int(cluster_context_hidden_dim)),
                nn.SiLU(),
                nn.Dropout(float(cluster_context_dropout)),
                nn.Linear(int(cluster_context_hidden_dim), self.cluster_context_dim),
                nn.LayerNorm(self.cluster_context_dim),
                nn.SiLU(),
            )
            if self.cluster_context_dim > 0
            else None
        )
        gene_context_dim = base_context_dim + self.cluster_context_dim

        gene_input_dim = self.state_dim + gene_context_dim
        self.gene_trunk = _mlp(
            gene_input_dim, (self.hidden_dim,) * self.depth, dropout
        )
        self.gene_head = nn.Linear(self.hidden_dim, self.gene_latent_dim)
        if self.separate_growth_trunk:
            if not self.growth_hidden_dims:
                raise ValueError("growth_hidden_dims cannot be empty")
            self.growth_trunk = _mlp(
                self.state_dim + base_context_dim,
                self.growth_hidden_dims,
                growth_dropout,
            )
            self.growth_head = nn.Linear(self.growth_hidden_dims[-1], 1)
        else:
            self.growth_trunk = None
            self.growth_head = nn.Linear(self.hidden_dim, 1)

        self.spatial_gene_projector = nn.Sequential(
            nn.Linear(self.gene_latent_dim, self.spatial_gene_dim),
            nn.LayerNorm(self.spatial_gene_dim),
            nn.SiLU(),
        )
        spatial_input_dim = (
            self.spatial_dim + self.spatial_gene_dim + base_context_dim
        )
        self.spatial_trunk = _mlp(
            spatial_input_dim, self.spatial_hidden_dims, spatial_dropout
        )
        self.spatial_head = nn.Linear(self.spatial_hidden_dims[-1], self.spatial_dim)
        self._reset_parameters(float(output_init_scale))

    def _reset_parameters(self, output_init_scale: float) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.gene_head.weight, mean=0.0, std=output_init_scale)
        nn.init.normal_(self.spatial_head.weight, mean=0.0, std=output_init_scale)
        nn.init.zeros_(self.growth_head.weight)
        if self.stage_embedding is not None:
            with torch.no_grad():
                self.gene_stage_embedding.weight.copy_(self.stage_embedding.weight)

    def _context(
        self,
        t: torch.Tensor,
        time_features: torch.Tensor,
        t1_stage_id: Optional[torch.Tensor],
        t2_stage_id: Optional[torch.Tensor],
        stage_embedding: Optional[nn.Embedding] = None,
    ) -> torch.Tensor:
        parts = [self.time_emb(t), time_features]
        embedding = self.stage_embedding if stage_embedding is None else stage_embedding
        if embedding is not None:
            if t1_stage_id is None or t2_stage_id is None:
                raise ValueError("Stage IDs are required when stage embeddings are enabled")
            parts.extend(
                [
                    embedding(t1_stage_id.reshape(-1).long()),
                    embedding(t2_stage_id.reshape(-1).long()),
                ]
            )
        return torch.cat(parts, dim=-1)

    def _encoded_cluster_context(
        self,
        source_cluster_mean: torch.Tensor,
        source_context_index: Optional[torch.Tensor],
        source_context_unit_index: Optional[torch.Tensor],
        source_context_num_units: Optional[int],
        n_rows: int,
    ) -> torch.Tensor:
        if self.cluster_context_encoder is None:
            raise RuntimeError("Cluster context encoder is disabled")
        if source_context_index is None:
            encoded = self.cluster_context_encoder(source_cluster_mean)
            if encoded.shape[0] != n_rows:
                if n_rows % encoded.shape[0] != 0:
                    raise ValueError("Cell rows must be divisible by source units")
                encoded = encoded.repeat_interleave(
                    n_rows // encoded.shape[0], dim=0
                )
            return encoded

        if source_context_unit_index is None or source_context_num_units is None:
            raise ValueError(
                "Indexed context requires source_context_unit_index and "
                "source_context_num_units"
            )
        edge_index = source_context_index.reshape(-1).long()
        context_unit_index = source_context_unit_index.reshape(-1).long()
        if len(edge_index) != n_rows:
            raise ValueError("source_context_index must have one entry per cell row")
        if len(context_unit_index) != len(source_cluster_mean):
            raise ValueError(
                "source_context_unit_index must have one entry per context row"
            )
        if (
            edge_index.numel() == 0
            or edge_index.min() < 0
            or edge_index.max() >= len(source_cluster_mean)
        ):
            raise ValueError("source_context_index is out of bounds")
        if (
            context_unit_index.numel() == 0
            or context_unit_index.min() < 0
            or context_unit_index.max() >= int(source_context_num_units)
        ):
            raise ValueError("source_context_unit_index is out of bounds")

        layers = self.cluster_context_encoder
        hidden = layers[2](layers[1](layers[0](source_cluster_mean)))
        if self.training and layers[3].p > 0:
            unit_mask = layers[3](
                torch.ones(
                    (int(source_context_num_units), hidden.shape[1]),
                    dtype=hidden.dtype,
                    device=hidden.device,
                )
            )
            hidden = hidden * unit_mask.index_select(0, context_unit_index)
        else:
            hidden = layers[3](hidden)
        encoded_table = layers[6](layers[5](layers[4](hidden)))
        return encoded_table.index_select(0, edge_index)

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        time_features: torch.Tensor,
        cluster_id: Optional[torch.Tensor] = None,
        source_cluster_mean: Optional[torch.Tensor] = None,
        source_context_index: Optional[torch.Tensor] = None,
        source_context_unit_index: Optional[torch.Tensor] = None,
        source_context_num_units: Optional[int] = None,
        t1_stage_id: Optional[torch.Tensor] = None,
        t2_stage_id: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        del cluster_id
        base_context = self._context(
            t, time_features, t1_stage_id, t2_stage_id, self.stage_embedding
        )
        gene_context = self._context(
            t, time_features, t1_stage_id, t2_stage_id, self.gene_stage_embedding
        )
        if self.cluster_context_encoder is not None:
            if source_cluster_mean is None:
                raise ValueError(
                    "source_cluster_mean is required when cluster context is enabled"
                )
            cluster_context = self._encoded_cluster_context(
                source_cluster_mean,
                source_context_index,
                source_context_unit_index,
                source_context_num_units,
                len(z),
            )
            gene_context = torch.cat([gene_context, cluster_context], dim=-1)
        gene_input = torch.cat([z, gene_context], dim=-1)
        base_input = torch.cat([z, base_context], dim=-1)
        gene_hidden = self.gene_trunk(gene_input)
        growth_hidden = (
            self.growth_trunk(base_input)
            if self.growth_trunk is not None
            else gene_hidden
        )
        spatial_gene = self.spatial_gene_projector(z[:, self.spatial_dim :])
        spatial_hidden = self.spatial_trunk(
            torch.cat(
                [z[:, : self.spatial_dim], spatial_gene, base_context], dim=-1
            )
        )
        return {
            "ds_dt": self.spatial_head(spatial_hidden),
            "dq_dt": self.gene_head(gene_hidden),
            "dlogw_dt": self.growth_head(growth_hidden),
        }
