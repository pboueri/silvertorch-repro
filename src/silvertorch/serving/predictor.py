"""The SilverTorch predictor — online serving as a single forward pass.

Given a request (user, optional feature filters), serving runs:

1. **User Tower** → a per-task user embedding.
2. **Co-designed ANN + Bloom** (Probe-then-Filter) over the main index, and over
   the fresh/streaming index, then **merge** the candidate sets — the paper's
   "merge pre-filtered items from main index with fresh index before OverArch".
3. **OverArch** scores every candidate per task using the cached item embeddings.
4. **Value Model** aggregates per-task scores into one composite score.
5. Return the global top-k.

The whole thing is just tensor ops over the loaded snapshot — no external
indexing/filtering services, which is the paper's core idea.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import IndexConfig
from ..index.codesign import probe_then_filter
from ..index.snapshot import Snapshot
from ..model import ValueModel


@dataclass
class Recommendation:
    item_id: str
    title: str
    score: float
    features: list[str]
    source: str  # "main" or "fresh"


class Predictor:
    def __init__(self, snapshot: Snapshot, index_cfg: IndexConfig):
        self.snap = snapshot
        self.cfg = index_cfg
        self.device = snapshot.item_cache.device
        self.value_model = ValueModel(snapshot.model_cfg.value_model_formula)
        self.tasks = snapshot.model_cfg.tasks
        self._fresh_id_set = (
            set(snapshot.fresh_ids.tolist()) if snapshot.fresh_ids is not None else set()
        )

    # ------------------------------------------------------------- retrieval
    @torch.no_grad()
    def _candidates(self, user_idx: int, predicate) -> torch.Tensor:
        """Union of co-designed ANN+Bloom candidates across tasks and main+fresh."""
        u_t = torch.tensor([user_idx], device=self.device)
        ids: list[torch.Tensor] = []
        for task in self.tasks:
            u = self.snap.model.user_embeddings(u_t, task)[0]
            main_ids, _ = probe_then_filter(
                self.snap.ivf, self.snap.bloom, u, predicate,
                self.cfg.n_probe, self.cfg.ann_topk,
            )
            ids.append(main_ids)
            if self.snap.fresh is not None:
                fresh_ids, _ = probe_then_filter(
                    self.snap.fresh, self.snap.bloom, u, predicate,
                    self.cfg.n_probe, self.cfg.ann_topk,
                )
                ids.append(fresh_ids)
        if not ids:
            return torch.empty(0, dtype=torch.long, device=self.device)
        return torch.unique(torch.cat(ids))

    # ------------------------------------------------------------- re-ranking
    @torch.no_grad()
    def recommend(
        self,
        user_idx: int,
        filters: dict[str, list[str]] | None = None,
        exclude_item_idx: set[int] | None = None,
        topk: int | None = None,
    ) -> list[Recommendation]:
        from ..index.bloom import predicate_from_filters

        topk = topk or self.cfg.final_topk
        predicate = predicate_from_filters(filters) if filters else None
        cand = self._candidates(user_idx, predicate)
        if exclude_item_idx:
            excl = torch.tensor(sorted(exclude_item_idx), device=self.device)
            cand = cand[~torch.isin(cand, excl)]
        if cand.numel() == 0:
            return []

        u_t = torch.tensor([user_idx], device=self.device)
        v = self.snap.item_cache[cand]  # (M, D) cached item embeddings
        task_scores: dict[str, torch.Tensor] = {}
        for task in self.tasks:
            u = self.snap.model.user_embeddings(u_t, task)[0]  # (D,)
            u_exp = u.unsqueeze(0).expand(v.shape[0], -1)
            task_scores[task] = self.snap.overarch.score(u_exp, v, task)  # (M,)

        composite = self.value_model.aggregate(task_scores)  # (M,)
        k = min(topk, cand.numel())
        top = torch.topk(composite, k)
        out: list[Recommendation] = []
        for pos, score in zip(top.indices.tolist(), top.values.tolist()):
            iid = int(cand[pos])
            out.append(
                Recommendation(
                    item_id=self.snap.item_ids[iid],
                    title=self.snap.item_titles[iid],
                    score=float(score),
                    features=self.snap.item_features[iid],
                    source="fresh" if iid in self._fresh_id_set else "main",
                )
            )
        return out
