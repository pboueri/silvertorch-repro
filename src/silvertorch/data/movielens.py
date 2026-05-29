"""MovieLens loader (ml-25m by default; also works for ml-1m / ml-100k formats).

Downloads the GroupLens zip on first use, parses ratings + movie metadata, and
maps everything onto the generic :class:`Dataset`. Genres and release decade are
exposed as filterable Bloom-index feature tokens.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ..config import DataConfig
from .base import Dataset, DatasetLoader

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


class MovieLensLoader(DatasetLoader):
    def __init__(self, cfg: DataConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------ download
    def _extract_dir(self) -> Path:
        return self.cfg.root / self.cfg.name

    def _ensure_downloaded(self) -> Path:
        target = self._extract_dir()
        for marker in ("ratings.csv", "ratings.dat", "u.data"):
            if (target / marker).exists():
                return target
        self.cfg.root.mkdir(parents=True, exist_ok=True)
        print(f"[data] downloading {self.cfg.url} ...")
        with httpx.stream("GET", self.cfg.url, follow_redirects=True, timeout=None) as r:
            r.raise_for_status()
            buf = io.BytesIO()
            total = int(r.headers.get("content-length", 0))
            done = 0
            for chunk in r.iter_bytes(chunk_size=1 << 20):
                buf.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r[data] {done/1e6:6.1f}/{total/1e6:.1f} MB", end="")
            print()
        print("[data] extracting ...")
        with zipfile.ZipFile(buf) as zf:
            zf.extractall(self.cfg.root)
        return target

    # ------------------------------------------------------------------ parsing
    def _read_tables(self, d: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        if (d / "u.data").exists():  # ml-100k legacy format
            return self._read_ml100k(d)
        if (d / "ratings.csv").exists():  # ml-25m / ml-20m / ml-latest
            ratings = pd.read_csv(d / "ratings.csv")
            movies = pd.read_csv(d / "movies.csv")
        else:  # ml-1m style :: separated .dat
            ratings = pd.read_csv(
                d / "ratings.dat", sep="::", engine="python",
                names=["userId", "movieId", "rating", "timestamp"],
                encoding="latin-1",
            )
            movies = pd.read_csv(
                d / "movies.dat", sep="::", engine="python",
                names=["movieId", "title", "genres"], encoding="latin-1",
            )
        return ratings, movies

    def _read_ml100k(self, d: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        ratings = pd.read_csv(
            d / "u.data", sep="\t", names=["userId", "movieId", "rating", "timestamp"]
        )
        genre_names = pd.read_csv(
            d / "u.genre", sep="|", names=["name", "gid"], encoding="latin-1"
        )["name"].tolist()
        cols = ["movieId", "title", "release", "video", "url"] + genre_names
        items = pd.read_csv(
            d / "u.item", sep="|", names=cols, encoding="latin-1"
        )
        # The 19 trailing columns are binary genre flags; join the active ones.
        def genres_for(row) -> str:
            on = [g for g in genre_names if g != "unknown" and row[g] == 1]
            return "|".join(on) if on else "(no genres listed)"

        movies = pd.DataFrame(
            {
                "movieId": items["movieId"],
                "title": items["title"],
                "genres": items.apply(genres_for, axis=1),
            }
        )
        return ratings, movies

    def load(self) -> Dataset:
        d = self._ensure_downloaded()
        ratings, movies = self._read_tables(d)

        if self.cfg.max_interactions and len(ratings) > self.cfg.max_interactions:
            ratings = ratings.sample(
                n=self.cfg.max_interactions, random_state=self.cfg.seed
            ).reset_index(drop=True)
            print(f"[data] subsampled to {len(ratings):,} interactions")

        # Keep only movies that actually appear in the (subsampled) ratings so the
        # item corpus matches what the model can learn.
        present = set(ratings["movieId"].unique())
        movies = movies[movies["movieId"].isin(present)].reset_index(drop=True)

        # Contiguous index maps.
        item_ids = movies["movieId"].astype(str).tolist()
        item_index = {int(m): i for i, m in enumerate(movies["movieId"].tolist())}
        user_orig = ratings["userId"].unique()
        user_index = {int(u): i for i, u in enumerate(user_orig)}
        user_ids = [str(u) for u in user_orig]

        # Item display + feature tokens.
        titles: list[str] = []
        item_features: list[list[str]] = []
        genre_vocab: set[str] = set()
        decade_vocab: set[str] = set()
        for title, genres in zip(movies["title"], movies["genres"]):
            titles.append(str(title))
            toks: list[str] = []
            for g in str(genres).split("|"):
                g = g.strip()
                if g and g != "(no genres listed)":
                    toks.append(f"genre={g}")
                    genre_vocab.add(g)
            m = _YEAR_RE.search(str(title))
            if m:
                decade = f"{(int(m.group(1)) // 10) * 10}s"
                toks.append(f"decade={decade}")
                decade_vocab.add(decade)
            item_features.append(toks)

        feature_vocab = {
            "genre": sorted(genre_vocab),
            "decade": sorted(decade_vocab, key=lambda s: int(s[:-1])),
        }

        inter_user = ratings["userId"].map(user_index).to_numpy(np.int64)
        inter_item = ratings["movieId"].map(item_index).to_numpy(np.int64)
        inter_rating = ratings["rating"].to_numpy(np.float32)

        print(
            f"[data] {len(user_ids):,} users, {len(item_ids):,} items, "
            f"{len(inter_user):,} interactions"
        )
        return Dataset(
            name=self.cfg.name,
            num_users=len(user_ids),
            num_items=len(item_ids),
            user_ids=user_ids,
            item_ids=item_ids,
            item_titles=titles,
            item_features=item_features,
            feature_vocab=feature_vocab,
            inter_user=inter_user,
            inter_item=inter_item,
            inter_rating=inter_rating,
        )


def get_loader(cfg: DataConfig) -> DatasetLoader:
    """Factory. Add new domains here (or import a custom loader)."""
    if cfg.name.startswith("ml-"):
        return MovieLensLoader(cfg)
    raise ValueError(f"No loader registered for dataset '{cfg.name}'")
