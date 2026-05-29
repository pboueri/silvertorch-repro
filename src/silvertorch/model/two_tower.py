"""Two-tower multi-task model + the serve-time User Tower.

Following the paper: the user tower shares a single embedding table but applies a
*task-specific dense layer* per task, while item embeddings are shared across
tasks. For the in-model serving design (``SilverTorchModel``) we only need the
**User Tower** at request time — item embeddings are pre-computed into caches at
publish — so it is split into its own ``nn.Module``.

Tasks are indexed by integer position (not string-keyed ``ModuleDict``) so the
serving forward is ``torch.jit.script``-able.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ModelConfig


class UserTower(nn.Module):
    """Shared user embedding table + one dense layer per task (ModuleList)."""

    def __init__(self, num_users: int, emb_dim: int, num_tasks: int):
        super().__init__()
        self.num_users = num_users
        self.emb_dim = emb_dim
        self.num_tasks = num_tasks
        self.user_table = nn.Embedding(num_users, emb_dim)
        self.task_dense = nn.ModuleList(
            [nn.Linear(emb_dim, emb_dim) for _ in range(num_tasks)]
        )
        nn.init.normal_(self.user_table.weight, std=0.05)

    def embed_task(self, user_idx: torch.Tensor, task_id: int) -> torch.Tensor:
        """Per-task user embedding for a batch of user indices."""
        base = self.user_table(user_idx)
        return self.task_dense[task_id](base)

    def embed_all_tasks(self, user_idx: torch.Tensor) -> torch.Tensor:
        """All task embeddings, stacked as (num_tasks, batch, emb_dim)."""
        base = self.user_table(user_idx)
        outs: list[torch.Tensor] = []
        for dense in self.task_dense:
            outs.append(dense(base))
        return torch.stack(outs, dim=0)


class TwoTowerModel(nn.Module):
    """Trainable model: a User Tower plus a shared item embedding table."""

    def __init__(self, num_users: int, num_items: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.num_users = num_users
        self.num_items = num_items
        self.tasks = list(cfg.tasks)

        self.user_tower = UserTower(num_users, cfg.emb_dim, len(self.tasks))
        self.item_table = nn.Embedding(num_items, cfg.emb_dim)
        nn.init.normal_(self.item_table.weight, std=0.05)

    # ----------------------------------------------------------------- towers
    def user_embeddings(self, user_idx: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.user_tower.embed_task(user_idx, task_id)

    def all_item_embeddings(self) -> torch.Tensor:
        return self.item_table.weight.detach()

    def item_embeddings(self, item_idx: torch.Tensor) -> torch.Tensor:
        return self.item_table(item_idx)
