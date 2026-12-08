"""Command line: run the service, or run one brief end to end."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any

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


def cmd_publish(args: argparse.Namespace) -> int:
    """Publish a post that is already verified and sitting at `ready`.

    The weekly script writes with `publish: true` and never needs this. It exists
    because a two-language article is not always written in one sitting: the
    English edition can be ready and reviewed while the Spanish one is still being
    written, and publishing one locale at a time was the only way to run that.
    """
    settings = _settings()
    store, orchestrator = _orchestrator(settings)
    post = store.get_post(args.post)
    if post is None:
        print(f"no such post: {args.post}", file=sys.stderr)
        return 2
    result = orchestrator.publish(post.id)
    print(json.dumps({
        "post_id": result.id,
        "state": result.state.value,
        "error": result.error,
        "receipts": [{"locale": r.locale, "url": r.url, "verified": r.verified} for r in result.receipts],
    }, indent=2, ensure_ascii=False))
    return 0 if result.state in {PostState.PUBLISHED} else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Re-run verification on a post that already shipped.

    The receipt says a publish was verified. This is how anyone checks that
    claim later: it reloads the stored sources' text, re-runs the same
    deterministic checks, and reports what a live article can and cannot
    account for. An audit nobody can repeat is a claim, not an audit.
    """
    from .providers import verify as verifier

    settings = _settings()
    store = Store(settings.db_path)
    post = store.get_post(args.post)
    if post is None:
        print(f"no such post: {args.post}", file=sys.stderr)
        return 2
    locales = [args.locale] if args.locale else list(post.artifacts)
    if not locales:
        print(f"post {post.id} has no artifacts", file=sys.stderr)
        return 2
    report: dict[str, Any] = {"post_id": post.id, "state": post.state.value, "locales": {}}
    failures = 0
    for locale in locales:
        artifact = post.artifacts.get(locale)
        if artifact is None:
            report["locales"][locale] = {"error": "no artifact for this locale"}
            failures += 1
            continue
        store.rehydrate(artifact)
        missing_text = [source.id for source in artifact.sources if not source.text]
        issues = verifier.verify(artifact, context=post.brief.evidence.context)
        report["locales"][locale] = {
            "revision": artifact.revision,
            "content_hash": artifact.content_hash,
            "status": artifact.status,
            "words": artifact.word_count(),
            "claims": len(artifact.claims),
            "supported": sum(1 for c in artifact.claims if c.verdict == "supported"),
            "unsupported": [c.text[:160] for c in verifier.unsupported(artifact)],
            "issues": issues,
            # Sources kept from before the text was stored cannot be re-checked.
            # Said plainly, because silence here would read as "passed".
            "unreadable_sources": missing_text,
        }
        failures += len(issues)
    report["ok"] = failures == 0 and not any(
        row.get("unreadable_sources") for row in report["locales"].values()
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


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

    publish = sub.add_parser(
        "publish", help="publish a verified post that is waiting at ready"
    )
    publish.add_argument("post", help="post id")
    publish.set_defaults(func=cmd_publish)

    verify = sub.add_parser(
        "verify", help="re-run verification on a post that already shipped"
    )
    verify.add_argument("post", help="post id")
    verify.add_argument("--locale", default="", help="one locale, default all")
    verify.set_defaults(func=cmd_verify)

    init = sub.add_parser("init", help="create the database")
    init.set_defaults(func=cmd_init)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
