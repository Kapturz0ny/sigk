"""Own PyTorch message-passing layers for EdgeNet and RefineNet."""

from __future__ import annotations

import math
import random

import torch
from torch import nn


def mlp(in_dim: int, hidden: int, out_dim: int, zero_last: bool = False) -> nn.Sequential:
    """Two-layer GELU MLP with optional zero-initialized output layer."""
    net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
    if zero_last:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


class MeshConv(nn.Module):
    """A lightweight graph convolution with mean and max message aggregation."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.msg = mlp(2 * hidden + 4, hidden, hidden)
        self.upd = mlp(3 * hidden, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:
        relative = pos[src] - pos[dst]
        message = self.msg(
            torch.cat(
                [x[dst], x[src] - x[dst], relative, relative.norm(dim=1, keepdim=True)],
                dim=1,
            )
        )

        # Under bf16-mixed autocast, LayerNorm keeps x in float32 while the MLP
        # returns bfloat16. Aggregations require matching dtypes.
        message = message.to(x.dtype)
        degree = torch.zeros(len(x), 1, device=x.device, dtype=x.dtype).index_add_(
            0,
            dst,
            torch.ones(len(dst), 1, device=x.device, dtype=x.dtype),
        )
        mean = torch.zeros_like(x).index_add_(0, dst, message) / degree.clamp(min=1)
        index = dst[:, None].expand_as(message)
        maximum = torch.zeros_like(x).scatter_reduce(
            0,
            index,
            message,
            reduce="amax",
            include_self=False,
        )
        return self.norm(x + self.upd(torch.cat([x, mean, maximum], dim=1)))


class Backbone(nn.Module):
    """Stack of MeshConv layers operating on mesh vertices and edges."""

    def __init__(self, hidden: int = 64, layers: int = 4, in_dim: int = 13, use_abs_pos: bool = False) -> None:
        super().__init__()
        self.use_abs_pos = use_abs_pos
        feat_dim = in_dim if use_abs_pos else in_dim - 3
        self.input = nn.Linear(feat_dim, hidden)
        self.convs = nn.ModuleList([MeshConv(hidden) for _ in range(layers)])

    def forward(self, X: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        src = torch.cat([E[:, 0], E[:, 1]])
        dst = torch.cat([E[:, 1], E[:, 0]])
        feats = X if self.use_abs_pos else X[:, 3:]
        x = self.input(feats)
        for conv in self.convs:
            x = conv(x, X[:, :3], src, dst)
        return x


class EdgeNet(nn.Module):
    """Predicts log error increase for each edge collapse, refining the QEM cost."""

    def __init__(self, hidden: int = 64, layers: int = 4, in_dim: int = 13, use_abs_pos: bool = False) -> None:
        super().__init__()
        self.body = Backbone(hidden, layers, in_dim=in_dim, use_abs_pos=use_abs_pos)
        self.head = mlp(2 * hidden + 5, hidden, 1, zero_last=True)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        Xe: torch.Tensor,
        logq: torch.Tensor,
    ) -> torch.Tensor:
        x = self.body(X, E)
        u, v = x[E[:, 0]], x[E[:, 1]]
        residual = self.head(torch.cat([u + v, (u - v).abs(), Xe], dim=1)).squeeze(1)
        return self.scale * logq + self.bias + residual


class RefineNet(nn.Module):
    """Predicts bounded vertex displacements for a simplified mesh."""

    def __init__(self, hidden: int = 64, layers: int = 4, in_dim: int = 23, use_abs_pos: bool = False) -> None:
        super().__init__()
        self.body = Backbone(hidden, layers, in_dim=in_dim, use_abs_pos=use_abs_pos)
        self.head = mlp(hidden, hidden, 3, zero_last=True)

    def forward(self, X: torch.Tensor, E: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(self.body(X, E))) * radius


def augment(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies a random Z rotation and X reflection; returns (features, rotation)."""
    angle = random.random() * 2 * math.pi
    sign = random.choice([-1.0, 1.0])
    rotation = torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle), math.cos(angle), 0],
            [0, 0, 1],
        ],
        dtype=X.dtype,
        device=X.device,
    ) @ torch.diag(torch.tensor([sign, 1.0, 1.0], device=X.device))

    X = X.clone()
    X[:, :3] = X[:, :3] @ rotation.T
    X[:, 3:6] = X[:, 3:6] @ rotation.T
    if X.shape[1] >= 22:
        X[:, 13:16] = X[:, 13:16] @ rotation.T
        X[:, 16:19] = X[:, 16:19] @ rotation.T
        X[:, 19:22] = X[:, 19:22] @ rotation.T
    return X, rotation
