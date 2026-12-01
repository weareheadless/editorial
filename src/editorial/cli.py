"""Command line: run the service, or run one brief end to end."""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from .api import create_app
from .config import Settings
from .models import Brief, Post, PostState
from .orchestrator import Orchestrator
from .store import Store


def _settings() -> Settings:
    settings = Settings.from_env()
    settings.ensure_dirs()
    return settings


def _orchestrator(settings: Settings) -> tuple[Store, Orchestrator]:
    from .adapters import Registry
    from .providers import candidates as candidate_feed
    from .providers.research import build_discovery_chain
    from .providers.writer import build_writer

    store = Store(settings.db_path)
    registry = Registry(
        artifact_dir=settings.artifact_dir,
        enabled=settings.adapters,
        webhook_allowed_hosts=settings.webhook_allowed_hosts,
    )
    orchestrator = Orchestrator(
        store=store,
        settings=settings,
        writer=build_writer(settings),
        adapters=registry,
        candidate_source=candidate_feed.build_candidate_source(settings),
        discovery=build_discovery_chain(settings),
    )
    return store, orchestrator


def cmd_run(args: argparse.Namespace) -> int:
    settings = _settings()
    store, orchestrator = _orchestrator(settings)
    path = args.brief
    if path == "-":
        raw = sys.stdin.read()
    else:
        with open(path, encoding="utf-8") as handle:
            raw = handle.read()
    brief = Brief.model_validate_json(raw)
    # The API and MCP surfaces already treat the key as the identity of the
    # brief; the command line is how cron runs, so it must too. A second run in
    # the same week reports the existing post instead of buying another one.
    existing_id = store.find_idempotent(brief.tenant, brief.idempotency_key)
    post = store.get_post(existing_id) if existing_id else None
    if post is None:
        post = Post(
            id=f"post_{uuid.uuid4().hex[:16]}",
            tenant=brief.tenant,
            state=PostState.QUEUED,
            brief=brief,
        )
        store.create_post(post, idempotency_key=brief.idempotency_key)
        store.enqueue(f"job_{uuid.uuid4().hex[:12]}", post.id)
    result = orchestrator.run(post.id)
    payload = result.model_dump(mode="json")
    payload["events"] = store.events(result.id)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if result.state in {PostState.READY, PostState.PUBLISHED} else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = _settings()
    if args.port:
        settings.port = args.port
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=args.log_level)
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    settings = _settings()
    Store(settings.db_path)
    print(f"database ready: {settings.db_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="editorial")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API and the job worker")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=cmd_serve)

    run = sub.add_parser("run", help="run one brief synchronously")
    run.add_argument("brief", help="path to a brief JSON file, or - for stdin")
    run.set_defaults(func=cmd_run)

    init = sub.add_parser("init", help="create the database")
    init.set_defaults(func=cmd_init)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
