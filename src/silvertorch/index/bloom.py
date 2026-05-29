"""Bloom index for feature filtering.

Each item gets an ``M``-bit signature: for every categorical feature token
(e.g. ``"genre=Comedy"``) we set ``K`` bits chosen by hashing. A query term for
``feature=value`` builds the same ``K`` bits ``QB``; an item matches when
``(VB & QB) == QB`` (all the term's bits are present). Bloom filters admit a
small false-positive rate by design — which the paper notes is fine, since later
ranking stages discard the rare extras.

Signatures are packed into 64-bit words and matched with vectorized bitwise AND,
the CPU analogue of the paper's ``and.b64`` warp trick. Complex filters compose
with AND / OR / NOT over the per-term match vectors.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch


def _hashes(token: str) -> tuple[int, int]:
    d = hashlib.md5(token.encode("utf-8")).digest()
    h1 = int.from_bytes(d[:8], "little")
    h2 = int.from_bytes(d[8:], "little") | 1  # keep h2 odd for good distribution
    return h1, h2


def _bit_positions(token: str, bits: int, hashes: int) -> list[int]:
    h1, h2 = _hashes(token)
    return [(h1 + i * h2) % bits for i in range(hashes)]


# ----------------------------------------------------------------- query AST
class Predicate:
    def eval(self, index: "BloomIndex", item_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@dataclass
class Term(Predicate):
    token: str  # e.g. "genre=Comedy"

    def eval(self, index: "BloomIndex", item_ids: torch.Tensor) -> torch.Tensor:
        return index._match_token(self.token, item_ids)


@dataclass
class And(Predicate):
    parts: list[Predicate]

    def eval(self, index, item_ids):
        out = torch.ones(item_ids.shape[0], dtype=torch.bool, device=item_ids.device)
        for p in self.parts:
            out &= p.eval(index, item_ids)
        return out


@dataclass
class Or(Predicate):
    parts: list[Predicate]

    def eval(self, index, item_ids):
        out = torch.zeros(item_ids.shape[0], dtype=torch.bool, device=item_ids.device)
        for p in self.parts:
            out |= p.eval(index, item_ids)
        return out


@dataclass
class Not(Predicate):
    part: Predicate

    def eval(self, index, item_ids):
        return ~self.part.eval(index, item_ids)


def predicate_from_filters(filters: dict[str, list[str]]) -> Predicate | None:
    """Build the common shape: AND across features, OR within a feature.

    ``{"genre": ["Comedy", "Action"], "decade": ["1990s"]}`` ->
    ``(genre=Comedy OR genre=Action) AND (decade=1990s)``.
    """
    groups: list[Predicate] = []
    for feature, values in filters.items():
        vals = [v for v in values if v]
        if not vals:
            continue
        terms = [Term(f"{feature}={v}") for v in vals]
        groups.append(terms[0] if len(terms) == 1 else Or(terms))
    if not groups:
        return None
    return groups[0] if len(groups) == 1 else And(groups)


@dataclass
class BloomIndex:
    signatures: torch.Tensor  # (N, W) int64 — bit patterns packed in 64-bit words
    bits: int
    hashes: int

    @property
    def words(self) -> int:
        return self.signatures.shape[1]

    @property
    def num_items(self) -> int:
        return self.signatures.shape[0]

    # -------------------------------------------------------------- build
    @classmethod
    def build(cls, item_features: list[list[str]], bits: int, hashes: int) -> "BloomIndex":
        words = (bits + 63) // 64
        sig = np.zeros((len(item_features), words), dtype=np.uint64)
        for i, toks in enumerate(item_features):
            for tok in toks:
                for pos in _bit_positions(tok, bits, hashes):
                    w, b = divmod(pos, 64)
                    sig[i, w] |= np.uint64(1) << np.uint64(b)
        # Reinterpret bits as int64 (torch lacks uint64); bit patterns are preserved.
        signatures = torch.from_numpy(sig.view(np.int64))
        return cls(signatures=signatures, bits=bits, hashes=hashes)

    def _token_bits(self, token: str) -> torch.Tensor:
        words = self.words
        qb = np.zeros(words, dtype=np.uint64)
        for pos in _bit_positions(token, self.bits, self.hashes):
            w, b = divmod(pos, 64)
            qb[w] |= np.uint64(1) << np.uint64(b)
        return torch.from_numpy(qb.view(np.int64)).to(self.signatures.device)

    def _match_token(self, token: str, item_ids: torch.Tensor) -> torch.Tensor:
        qb = self._token_bits(token)
        sig = self.signatures[item_ids]            # (M, W)
        return ((sig & qb) == qb).all(dim=1)       # all words must match

    def match(self, predicate: Predicate, item_ids: torch.Tensor) -> torch.Tensor:
        """Boolean keep-mask aligned to ``item_ids`` for the given predicate."""
        return predicate.eval(self, item_ids)
