"""PyTorch Edge-Aware Message-Passing Graph Neural Networks for ADR prediction."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.graph_features import EDGE_FEATURE_DIM, NODE_FEATURE_DIM


class EdgeMPNNLayer(nn.Module):
    """Residual bond-aware message passing layer with degree-normalized aggregation."""

    def __init__(self, hidden_dim: int, edge_dim: int = EDGE_FEATURE_DIM) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index[0], edge_index[1]
        msg_in = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        msgs = self.msg_mlp(msg_in)

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msgs)
        deg = torch.zeros((h.size(0), 1), device=h.device, dtype=h.dtype)
        deg.index_add_(0, dst, torch.ones((dst.size(0), 1), device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp(min=1.0)
        return self.norm(h + self.update_mlp(torch.cat([h, agg], dim=-1)))


class MolecularGNNEncoder(nn.Module):
    """Multi-layer MPNN molecular graph encoder with normalized mean + max pooling."""

    def __init__(
        self,
        node_dim: int = NODE_FEATURE_DIM,
        edge_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(
            [EdgeMPNNLayer(hidden_dim=hidden_dim, edge_dim=edge_dim) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_dim * 2
        self.pool_norm = nn.LayerNorm(self.out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_proj(x)
        for layer in self.layers:
            h = self.dropout(layer(h, edge_index, edge_attr))

        num_graphs = int(batch.max().item()) + 1
        mean_pool = torch.zeros((num_graphs, h.size(-1)), device=h.device, dtype=h.dtype)
        counts = torch.zeros((num_graphs, 1), device=h.device, dtype=h.dtype)
        mean_pool.index_add_(0, batch, h)
        counts.index_add_(0, batch, torch.ones((h.size(0), 1), device=h.device, dtype=h.dtype))
        mean_pool = mean_pool / counts.clamp(min=1.0)

        idx_expand = batch.unsqueeze(1).expand_as(h)
        max_pool = torch.zeros((num_graphs, h.size(-1)), device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(0, idx_expand, h, reduce="amax", include_self=False)
        return self.pool_norm(torch.cat([mean_pool, max_pool], dim=-1))


class IndividualGNN(nn.Module):
    """Single-drug & cold-start SMILES multi-label GNN classifier."""

    def __init__(
        self,
        num_labels: int,
        node_dim: int = NODE_FEATURE_DIM,
        edge_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = MolecularGNNEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        emb = self.encoder(x, edge_index, edge_attr, batch)
        return self.head(emb)


class CombinationGNN(nn.Module):
    """Drug-combination multi-label GNN classifier over [h_A || h_B || h_A*h_B || |h_A-h_B|]."""

    def __init__(
        self,
        num_labels: int,
        node_dim: int = NODE_FEATURE_DIM,
        edge_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = MolecularGNNEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_labels),
        )

    def forward(
        self,
        graph_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        graph_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        h_a = self.encoder(*graph_a)
        h_b = self.encoder(*graph_b)
        pair_repr = torch.cat([h_a, h_b, h_a * h_b, torch.abs(h_a - h_b)], dim=-1)
        return self.head(pair_repr)
