"""Training loop for the two-tower + OverArch model (multi-task).

Implicit feedback: an interaction is a positive for task ``t`` when its rating
clears ``task_thresholds[t]``. We jointly train:

* the **retrieval** objective — in-batch sampled-softmax over the dot product of
  per-task user embeddings and shared item embeddings, and
* the **OverArch** objective — a learned-similarity MLP trained with
  sampled-negative cross-entropy, so it re-ranks better than raw dot product.

This is intentionally small so a full run finishes in minutes on a MacBook Air.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import Config
from .data.base import Dataset
from .model import OverArch, TwoTowerModel


def train(ds: Dataset, cfg: Config) -> tuple[TwoTowerModel, OverArch]:
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.data.seed)

    model = TwoTowerModel(ds.num_users, ds.num_items, cfg.model).to(device)
    overarch = OverArch(cfg.model).to(device)

    params = list(model.parameters()) + list(overarch.parameters())
    opt = torch.optim.Adam(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    # Train only on positive interactions (>= the most permissive task threshold).
    min_thr = min(cfg.model.task_thresholds[t] for t in cfg.model.tasks)
    pos_mask = ds.inter_rating >= min_thr
    users = torch.from_numpy(ds.inter_user[pos_mask]).to(device)
    items = torch.from_numpy(ds.inter_item[pos_mask]).to(device)
    ratings = torch.from_numpy(ds.inter_rating[pos_mask]).to(device)
    n = users.shape[0]
    if n == 0:
        raise ValueError("No positive interactions to train on; lower thresholds.")

    bs = cfg.train.batch_size
    neg = cfg.train.num_negatives
    print(f"[train] {n:,} positives, {cfg.train.epochs} epochs, batch {bs}, device {cfg.device}")

    for epoch in range(cfg.train.epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        steps = 0
        pbar = tqdm(range(0, n, bs), desc=f"epoch {epoch+1}/{cfg.train.epochs}", leave=False)
        for start in pbar:
            idx = perm[start : start + bs]
            u_idx, i_idx, r = users[idx], items[idx], ratings[idx]
            b = u_idx.shape[0]
            if b < 2:
                continue

            loss = torch.zeros((), device=device)
            for task in cfg.model.tasks:
                tmask = r >= cfg.model.task_thresholds[task]
                if tmask.sum() < 2:
                    continue
                u = model.user_embeddings(u_idx, task)      # (b, D)
                v = model.item_embeddings(i_idx)            # (b, D)

                # --- retrieval: in-batch sampled softmax over dot product ---
                logits = u @ v.t()                          # (b, b)
                target = torch.arange(b, device=device)
                ret_loss = F.cross_entropy(logits[tmask], target[tmask])

                # --- OverArch: learned similarity w/ sampled negatives ---
                neg_idx = torch.randint(0, b, (b, neg), device=device)
                cand = torch.cat([torch.arange(b, device=device)[:, None], neg_idx], dim=1)
                v_cand = v[cand]                            # (b, 1+neg, D)
                u_exp = u[:, None, :].expand(-1, 1 + neg, -1)
                oa = overarch.score(u_exp, v_cand, task)    # (b, 1+neg)
                oa_target = torch.zeros(b, dtype=torch.long, device=device)
                oa_loss = F.cross_entropy(oa[tmask], oa_target[tmask])

                loss = loss + ret_loss + oa_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
            pbar.set_postfix(loss=f"{total/max(steps,1):.4f}")
        print(f"[train] epoch {epoch+1} mean loss {total/max(steps,1):.4f}")

    model.eval()
    overarch.eval()
    return model, overarch
