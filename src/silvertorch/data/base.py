"""Generic dataset abstraction.

To specialize SilverTorch for a new user/item recommendation domain, implement a
loader that returns a :class:`Dataset`. Nothing downstream (training, indexing,
serving) knows about MovieLens specifically — it only consumes this structure.

A :class:`Dataset` carries everything the system needs:

* contiguous integer user/item indices (0..N-1) plus their original ids,
* implicit-feedback interactions as parallel arrays (user_idx, item_idx, rating),
* per-item *categorical feature tokens* (e.g. ``"genre=Comedy"``) used by the
  Bloom index for feature filtering,
* a feature vocabulary (feature name -> sorted values) so the UI can offer
  filter controls,
* display metadata (item titles).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Dataset:
    name: str
    num_users: int
    num_items: int

    # Original (human-facing) ids, indexed by contiguous index.
    user_ids: list[str]
    item_ids: list[str]
    item_titles: list[str]

    # Categorical feature tokens per item, e.g. ["genre=Comedy", "decade=1990s"].
    # Consumed by the Bloom index. Empty list = no filterable attributes.
    item_features: list[list[str]]

    # feature_name -> sorted list of distinct values present in the corpus.
    feature_vocab: dict[str, list[str]] = field(default_factory=dict)

    # Interactions (parallel arrays, one row per observed user/item event).
    inter_user: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    inter_item: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    inter_rating: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))

    def __post_init__(self) -> None:
        assert len(self.item_features) == self.num_items
        assert len(self.item_titles) == self.num_items

    def items_seen_by_user(self, user_idx: int) -> set[int]:
        mask = self.inter_user == user_idx
        return set(self.inter_item[mask].tolist())


class DatasetLoader:
    """Interface for dataset loaders. Implement :meth:`load` for a new domain."""

    def load(self) -> Dataset:  # pragma: no cover - interface
        raise NotImplementedError
