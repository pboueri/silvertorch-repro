"""Two-tower multi-task model.

Following the paper: the **user tower** shares a single embedding lookup table
but applies a *task-specific dense layer* to produce a per-task user embedding,
while **item embeddings are shared across tasks** (they are meant to be the
item's semantic representation). The interaction is a dot product for retrieval;
the OverArch (separate module) adds a learned similarity on top.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ModelConfig


class TwoTowerModel(nn.Module):
    def __init__(self, num_users: int, num_items: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.num_users = num_users
        self.num_items = num_items
        self.tasks = list(cfg.tasks)

        self.user_table = nn.Embedding(num_users, cfg.emb_dim)
        self.item_table = nn.Embedding(num_items, cfg.emb_dim)
        # Task-specific dense layers on the shared user embedding.
        self.user_task = nn.ModuleDict(
            {t: nn.Linear(cfg.emb_dim, cfg.emb_dim) for t in self.tasks}
        )

        nn.init.normal_(self.user_table.weight, std=0.05)
        nn.init.normal_(self.item_table.weight, std=0.05)

    # ----------------------------------------------------------------- towers
    def user_embeddings(self, user_idx: torch.Tensor, task: str) -> torch.Tensor:
        """Per-task user embedding for a batch of user indices."""
        base = self.user_table(user_idx)
        return self.user_task[task](base)

    def all_item_embeddings(self) -> torch.Tensor:
        """Shared item embedding table (used to build the ANN/OverArch caches)."""
        return self.item_table.weight.detach()

    def item_embeddings(self, item_idx: torch.Tensor) -> torch.Tensor:
        return self.item_table(item_idx)
