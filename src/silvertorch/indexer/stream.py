"""Streaming event source.

In a real system, fresh items/interactions arrive on a queue. Here we simulate
arrivals by appending events to a JSONL file that the indexer's ``stream_pass``
drains. ``emit_arrivals`` promotes random *holdout* items so they "arrive" and
become servable through the fresh index.
"""

from __future__ import annotations

import json

import torch

from ..config import Config
from .publish import STATE_FILE


def emit_arrivals(cfg: Config, n: int) -> list[int]:
    state_path = cfg.artifacts_dir / STATE_FILE
    if not state_path.exists():
        raise RuntimeError(
            "No indexer state yet — run a full publish first (silvertorch publish)."
        )
    holdout = json.loads(state_path.read_text())["holdout"]
    if not holdout:
        return []
    g = torch.Generator().manual_seed(int(torch.randint(0, 1_000_000, (1,)).item()))
    n = min(n, len(holdout))
    pick = torch.randperm(len(holdout), generator=g)[:n].tolist()
    arrivals = [holdout[i] for i in pick]

    cfg.events_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.events_path.open("a") as f:
        for iid in arrivals:
            f.write(json.dumps({"type": "arrival", "item_idx": int(iid)}) + "\n")
    print(f"[stream] emitted {len(arrivals)} arrival events")
    return arrivals
