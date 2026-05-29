"""Command-line entrypoint: ``silvertorch <command>``.

Commands
--------
train         Train the two-tower + OverArch model and cache the weights.
publish       Run one full publish (build snapshot, set CURRENT).
index         Run the scheduled indexer service (full publish + streaming).
serve         Run the model-serving API + server-side-rendered UI.
stream-emit   Simulate streaming arrivals (promote N holdout items).
"""

from __future__ import annotations

import argparse

from .config import load_config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="silvertorch", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("train", help="train + cache model weights")
    sub.add_parser("publish", help="run one full publish")
    sub.add_parser("index", help="run the scheduled indexer service")
    sub.add_parser("serve", help="run the serving API + UI")
    e = sub.add_parser("stream-emit", help="simulate streaming arrivals")
    e.add_argument("--n", type=int, default=50)

    args = p.parse_args(argv)
    cfg = load_config()

    if args.cmd == "train":
        from .data import get_loader
        from .indexer.publish import Indexer

        idx = Indexer(cfg)
        idx.ensure_trained()
        print("[cli] training complete; weights cached.")

    elif args.cmd == "publish":
        from .indexer.publish import publish_once

        v = publish_once(cfg)
        print(f"[cli] published {v}")

    elif args.cmd == "index":
        from .indexer.service import run_service

        run_service(cfg)

    elif args.cmd == "serve":
        import uvicorn

        print(f"[cli] serving on http://{cfg.serve.api_host}:{cfg.serve.api_port}")
        uvicorn.run(
            "silvertorch.api.app:app",
            host=cfg.serve.api_host,
            port=cfg.serve.api_port,
            log_level="info",
        )

    elif args.cmd == "stream-emit":
        from .indexer.stream import emit_arrivals

        emit_arrivals(cfg, args.n)


if __name__ == "__main__":
    main()
