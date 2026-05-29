"""Serving API (separate process from the indexer).

Serves the SilverTorch model and renders the server-side UI. Supports **in-place
model updates**: the scheduled indexer POSTs ``/admin/reload`` after publishing a
new snapshot, and the API atomically swaps the live predictor under a lock — no
restart, no dropped requests.
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from ..config import Config, load_config
from ..index.snapshot import current_version, load_snapshot
from ..model import SilverTorchModel

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


class LiveModel:
    """Holds the live SilverTorchModel; supports atomic hot-swap to a new snapshot."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.model: SilverTorchModel | None = None
        self.version: str | None = None

    def load(self, version: str) -> None:
        model = load_snapshot(self.cfg.artifacts_dir, version, device=self.cfg.device)
        with self._lock:
            self.model = model
            self.version = version
        print(f"[api] loaded snapshot {version} ({model.num_items} items)")

    def reload_current(self) -> bool:
        v = current_version(self.cfg.artifacts_dir)
        if v and v != self.version:
            self.load(v)
            return True
        return False

    @property
    def ready(self) -> bool:
        return self.model is not None


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load_config()
    live = LiveModel(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            live.reload_current()
        except Exception as e:
            print(f"[api] no snapshot to load yet ({e}); start the indexer.")
        yield

    app = FastAPI(title="SilverTorch (local reproduction)", lifespan=lifespan)
    app.state.live = live
    app.state.cfg = cfg

    # ---------------------------------------------------------------- helpers
    def _status() -> dict:
        m = live.model if live.ready else None
        return {
            "ready": live.ready,
            "version": live.version,
            "num_users": m.num_users if m else 0,
            "num_items": m.num_items if m else 0,
            "n_active": m.n_active if m else 0,
            "n_fresh": m.n_fresh if m else 0,
            "tasks": m.tasks if m else [],
            "value_model": m.value_model_formula if m else "",
            "device": cfg.device,
        }

    def _recommend(user_id: str, genres: list[str], decades: list[str], exclude_seen: bool):
        live.reload_current()
        if not live.ready:
            return None, [], [], "No model loaded yet — start the indexer."
        m = live.model
        try:
            uidx = int(user_id)
        except ValueError:
            uidx = -1
        if not (0 <= uidx < m.num_users):
            return m, [], [], f"Unknown user '{user_id}' (try 0..{m.num_users - 1})."
        filters: dict[str, list[str]] = {}
        if genres:
            filters["genre"] = genres
        if decades:
            filters["decade"] = decades
        seen = set(m.user_history(uidx))
        recs = m.recommend(
            uidx, filters=filters or None, exclude_item_idx=seen if exclude_seen else None
        )
        history = [
            {"title": m.item_titles[i], "features": m.item_features[i]}
            for i in list(seen)[:20]
        ]
        return m, recs, history, None

    # ---------------------------------------------------------------- JSON API
    @app.get("/api/status")
    def status() -> JSONResponse:
        return JSONResponse(_status())

    @app.get("/api/recommend")
    def api_recommend(
        user: str,
        genre: list[str] = Query(default=[]),
        decade: list[str] = Query(default=[]),
        exclude_seen: bool = True,
    ) -> JSONResponse:
        snap, recs, _, err = _recommend(user, genre, decade, exclude_seen)
        if err:
            return JSONResponse({"error": err}, status_code=400)
        return JSONResponse(
            {
                "version": live.version,
                "user": user,
                "results": [r.__dict__ for r in recs],
            }
        )

    @app.post("/admin/reload")
    def admin_reload(payload: dict) -> JSONResponse:
        version = payload.get("version") or current_version(cfg.artifacts_dir)
        if not version:
            return JSONResponse({"error": "no version available"}, status_code=400)
        live.load(version)
        return JSONResponse({"loaded": version})

    # ---------------------------------------------------------------- SSR UI
    @app.get("/", response_class=HTMLResponse)
    def home(
        request: Request,
        user: str = "1",
        genre: list[str] = Query(default=[]),
        decade: list[str] = Query(default=[]),
        exclude_seen: str = "true",
    ) -> HTMLResponse:
        exclude = exclude_seen == "true"
        snap, recs, history, err = _recommend(user, genre, decade, exclude)
        vocab = snap.feature_vocab if snap else {}
        return TEMPLATES.TemplateResponse(
            request,
            "index.html",
            {
                "status": _status(),
                "user": user,
                "recs": recs,
                "history": history,
                "error": err,
                "vocab": vocab,
                "sel_genres": set(genre),
                "sel_decades": set(decade),
                "exclude_seen": exclude,
            },
        )

    return app


# For `uvicorn silvertorch.api.app:app`
app = create_app()
