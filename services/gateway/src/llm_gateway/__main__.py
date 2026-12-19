"""`llm-gateway`: run the gateway (and the built chat UI) with uvicorn."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import uvicorn

from llm_gateway.app import create_app
from llm_gateway.config import GatewayConfig

_PROBE_PATHS = ('"GET /metrics ', '"GET /healthz ')


class _HideProbes(logging.Filter):
    """Prometheus scrapes and health checks every few seconds would drown the access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(path in message for path in _PROBE_PATHS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-gateway", description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/gateway.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--ui-dir", type=Path, default=Path("ui/dist"), help="Built chat UI to serve at /."
    )
    parser.add_argument(
        "--keep-alive",
        type=float,
        default=30.0,
        help=(
            "Seconds to keep an idle client connection open. Keep it longer than the "
            "reverse proxy keep-alive so one connection is reused."
        ),
    )
    parser.add_argument(
        "--backlog", type=int, default=2048, help="Pending connection queue for burst traffic."
    )
    parser.add_argument(
        "--limit-concurrency",
        type=int,
        default=0,
        help=(
            "Maximum open client connections; 0 means no limit. Streaming replies "
            "hold a connection for their whole answer."
        ),
    )
    parser.add_argument(
        "--shutdown-timeout",
        type=float,
        default=30.0,
        help="Seconds to let in-flight streams finish on SIGTERM before closing them.",
    )
    parser.add_argument(
        "--forwarded-allow-ips",
        default=None,
        help=(
            "Proxy IPs whose X-Forwarded-* headers are trusted "
            "(default: FORWARDED_ALLOW_IPS or 127.0.0.1)."
        ),
    )
    return parser


def build_server_config(app: Any, args: argparse.Namespace) -> uvicorn.Config:
    """Uvicorn settings tuned for a server or VPS behind a reverse proxy.

    The gateway runs one worker on purpose: the response cache and the admission
    limits live in process memory, so several workers would each keep their own
    counters and multiply the real concurrency the model sees.
    """
    return uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        server_header=False,  # do not advertise the server stack
        proxy_headers=True,  # read X-Forwarded-* from nginx
        forwarded_allow_ips=args.forwarded_allow_ips,
        timeout_keep_alive=args.keep_alive,
        backlog=args.backlog,
        limit_concurrency=args.limit_concurrency or None,
        timeout_graceful_shutdown=args.shutdown_timeout,
    )


def main() -> None:
    args = build_parser().parse_args()
    app = create_app(GatewayConfig.load(args.config), ui_dir=args.ui_dir)
    config = build_server_config(app, args)  # configures logging
    logging.getLogger("uvicorn.access").addFilter(_HideProbes())
    uvicorn.Server(config).run()


if __name__ == "__main__":
    main()
