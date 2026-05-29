"""Scheduled indexer service (separate process from the serving API).

Runs an initial full publish, then uses APScheduler to:
  * apply streaming arrivals into the fresh index every ``stream_interval_s``,
  * do a full index rebuild every ``full_publish_interval_s``.

A single shared ``Indexer`` keeps the heavy main-index tensors in memory; jobs
never overlap (``max_instances=1``).
"""

from __future__ import annotations

from apscheduler.schedulers.blocking import BlockingScheduler

from ..config import Config
from .publish import Indexer


def run_service(cfg: Config) -> None:
    indexer = Indexer(cfg)
    print("[indexer] initial full publish ...")
    indexer.full_publish()

    sched = BlockingScheduler(timezone="UTC")
    sched.add_job(
        indexer.stream_pass,
        "interval",
        seconds=cfg.indexer.stream_interval_s,
        max_instances=1,
        coalesce=True,
        id="stream",
    )
    sched.add_job(
        indexer.full_publish,
        "interval",
        seconds=cfg.indexer.full_publish_interval_s,
        max_instances=1,
        coalesce=True,
        id="full",
    )
    print(
        f"[indexer] scheduled: stream every {cfg.indexer.stream_interval_s}s, "
        f"full publish every {cfg.indexer.full_publish_interval_s}s. Ctrl-C to stop."
    )
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        print("\n[indexer] stopped.")
