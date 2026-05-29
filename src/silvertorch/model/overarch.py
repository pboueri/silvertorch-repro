"""OverArch scoring layer.

A small MLP that re-ranks ANN-retrieved candidates with a *learned similarity*
beyond the dot product. Input features for a (user, item) pair are
``[u, v, u*v]`` (task user embedding, shared item embedding, elementwise
product). One head per task; the per-task scores are later aggregated by the
Value Model. Item embeddings consumed here are the ones cached on-device at
publish time, exactly as in the paper.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ModelConfig


class OverArch(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.tasks = list(cfg.tasks)
        in_dim = cfg.emb_dim * 3
        self.heads = nn.ModuleDict()
        for t in self.tasks:
            layers: list[nn.Module] = []
            d = in_dim
            for h in cfg.overarch_hidden:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            layers.append(nn.Linear(d, 1))
            self.heads[t] = nn.Sequential(*layers)

    def score(self, u: torch.Tensor, v: torch.Tensor, task: str) -> torch.Tensor:
        """Score broadcasted (user, item) pairs.

        ``u``: (..., D) task user embedding, ``v``: (..., D) item embedding.
        Returns (...) scores for the given task.
        """
        feats = torch.cat([u, v, u * v], dim=-1)
        return self.heads[task](feats).squeeze(-1)
