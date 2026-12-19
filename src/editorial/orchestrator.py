"""The pipeline: research → write → check the facts → publish.

There is nothing else in it. It used to have a commissioning editor before the
research, a review that could send a finished draft back, and an editor-in-chief
that could refuse it after that — five model calls and four opinions on one
article. None of them improved a piece; the input did. What remains is the work:
read the research, write the article, prove the facts, publish it.

The work is resumable. A worker can be killed while it researches, drafts or
verifies, and the next one continues rather than starting over: the sources it
read and the revisions it wrote are persisted as they are produced, so a restart
neither loses a completed stage nor pays for it twice. A stage that never
finished is retried; that is not duplication, it is the unit of work.
"""

from __future__ import annotations

import copy
import json
import math
import time
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Protocol

import httpx

from . import commissioning
from . import deliverables
from .deliverables import mode as deliverable_mode
from . import guides
from . import social as social_artifacts
from . import state
from . import translations
from .adapters import AdapterError, Registry
from .config import Settings
from .models import (
    Artifact,
    Coverage,
    Post,
    PostState,
    Source,
    Topic,
    Verdict,
    slugify,
    utcnow,
)
from .providers import candidates as candidate_feed
from .providers import images as image_provider
from .providers import judge as judge_provider
from .providers import llm
from .providers import quality_report
from .providers import research as research_provider
from .providers import translate as translate_provider
from .providers import verify as verifier
from .providers.review_stage import ReviewStage, writer_call_record
from .providers.commission import CommissionDecision
from .providers.evidence import EvidenceClient, EvidenceError, sources_from_manifest
from .providers import plan as plan_provider
from .providers.plan import decide
from .providers.reporting_packet import (
    ManifestExpectation,
    ReportingPacket,
    ReportingPacketInputs,
    build_reporting_packet,
)
from .providers.research import DeepSeekDiscovery
from .providers.voice import Voice, derive_voice, load_voice
from .providers.writer import (
    Writer,
    WriterError,
    WriterHold,
    restrict_internal_links,
    thin_sections,
)
from .store import Store

# States a finished post may hold without the run doing anything else. A resume
# is not an error: `ready` is a finished generation, `awaiting_approval` is one
# waiting for its owner, and `published` is one that is done.
SETTLED = {
    PostState.READY,
    PostState.AWAITING_APPROVAL,
    PostState.PUBLISHED,
    PostState.CANCELLED,
    PostState.HELD,
    PostState.FAILED,
}


class Hold(RuntimeError):
    """An editorial outcome, not a service failure."""


class Refused(Hold):
    """A piece this site should not publish, with the reason and the stage.

    Refusal is a publication decision, so it carries a typed reason: the caller
    can tell "we have no standing to cover this" from "the sources are not there
    yet", and only the second is worth another research pass. It is a ``Hold``
    so the existing held path — cancel the binding, report the reason, never
    retry unchanged — keeps working unchanged.
    """

    def __init__(self, verdict: Verdict, *, stage: str) -> None:
        self.verdict = verdict
        self.stage = stage
        super().__init__(
            f"declined at {stage} ({verdict.reason}): "
            f"{verdict.rationale or 'no reason given'}"
        )


class RetentionRefused(Hold):
    """Required retained source evidence is absent or corrupt in the Store.

    This is a publication-integrity refusal, not an outage: retrying unchanged
    cannot restore text that is no longer retained, and there is no writer,
    repair or research fallback. The message is safe to expose: it names only
    the count and source ids, never source text.
    """

    def __init__(self, issues: list[dict[str, str]], *, stage: str) -> None:
        self.issues = issues
        self.stage = stage
        ids = sorted(
            {
                str(issue.get("source_id") or "")
                for issue in issues
                if issue.get("source_id")
            }
        )
        detail = ""
        if ids:
            shown = ", ".join(ids[:4])
            detail = f" ({shown}{'...' if len(ids) > 4 else ''})"
        reason = (
            f"retained source evidence is missing or corrupt for "
            f"{len(issues)} source(s){detail}; this work cannot be verified or published"
        )
        self.refusal = {
            "decision": "refuse",
            "reason": "evidence_unavailable",
            "retryable": False,
            "rationale": reason,
        }
        super().__init__(reason)


class Timeout(RuntimeError):
    pass


class CommissioningProvider(Protocol):
    """Trusted host dependency that pins raw reporting-packet inputs per post.

    Editorial validates the returned inputs and builds the reporting packet
    itself. There is no tenant flag, settings key or brief field: a host either
    injects this dependency for pinned commissioning or leaves the legacy path
    unchanged.
    """

    def packet_inputs(self, post: Post) -> ReportingPacketInputs: ...


def _expired(value: str) -> bool:
    """Whether a manifest's own expiry has passed at the moment it is read.

    Not a refusal: a re-run of an assignment pinned last week is a legitimate
    operation and the digest is still exact. It is recorded, because evidence
    that is past its horizon should be visible in the result rather than
    discovered later.
    """
    if not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed <= utcnow()


class Orchestrator:
    def __init__(
        self,
        *,
        store: Store,
        settings: Settings,
        writer: Writer,
        adapters: Registry,
        candidate_source: candidate_feed.CandidateSource | None = None,
        discovery: DeepSeekDiscovery | None = None,
        evidence: EvidenceClient | None = None,
        translator: translate_provider.Translator | None = None,
        commissioning_provider: CommissioningProvider | None = None,
        quality_reviewer: Any = None,
        review_stage: Any = None,
        review_provider: Any = None,
        review_pin: Any = None,
        required_points: Any = None,
        extraction_transport: Any = None,
        review_transport: Any = None,
        on_event: Callable[[str, str, dict[str, Any]], None] | None = None,
    ):
        self.store = store
        self.settings = settings
        self.writer = writer
        self.adapters = adapters
        self.candidate_source = candidate_source or candidate_feed.NoCandidates()
        self.discovery = discovery
        # A localisation reads the parent artifact, never the research, so it is
        # a separate provider rather than a second author. Fake settings get the
        # deterministic one, exactly as the writer does.
        self.translator = (
            translator
            if translator is not None
            else translate_provider.build_translator(settings)
        )
        # The provider client is built from settings, and only refuses when a
        # brief actually names a manifest. A host with no provider configured is
        # not a degraded mode: it fails that post with `evidence_not_configured`
        # rather than drafting from nothing.
        self.evidence = evidence if evidence is not None else EvidenceClient.from_settings(settings)
        # Opt-in trusted commissioning dependency. Absent by default so every
        # existing host and legacy brief keeps its current pipeline unchanged.
        self.commissioning_provider = commissioning_provider
        # Opt-in independent extraction/claim-review-and-revise dependency.
        # Without it the commissioned draft stays held pending review.
        self.quality_reviewer = quality_reviewer or review_stage or review_provider
        self._review_pin = review_pin
        self._review_required_points = required_points
        self._review_extraction_transport = extraction_transport
        self._review_review_transport = review_transport
        self.on_event = on_event
        # Judge verdicts cached per post by sha256(claim + quote + source_id),
        # so a correction round does not pay to re-judge unchanged claims.
        self._judge_caches: dict[str, dict[str, dict[str, str]]] = {}

    # -- helpers ---------------------------------------------------------
    def _event(self, post: Post, event_type: str, **data: Any) -> None:
        self.store.add_event(post.id, event_type, data)
        if self.on_event:
            self.on_event(post.id, event_type, data)

    @contextmanager
    def _llm_events(
        self, post: Post, *, stage: str, locale: str
    ) -> Iterator[None]:
        """Record every model call that answers while this context is active."""

        def record(info: llm.CallInfo) -> None:
            self._event(
                post,
                "llm.call",
                stage=stage,
                locale=locale,
                provider=info.provider,
                model=info.model,
                elapsed_ms=info.elapsed_ms,
                skipped=list(info.skipped),
            )

        with llm.observe(record):
            yield

    def _verify_and_judge(
        self,
        post: Post,
        artifact: Artifact,
        *,
        context: str,
        round: int,
    ) -> list[str]:
        """Deterministic verification, then the quotation check on the gaps.

        The quotation check runs after the cheap deterministic check and before
        issues are read: only claims that are ``unassessed`` with a ``verbatim``
        quotation are candidates, and an answer that does not conform, a provider
        outage or no provider leaves the claim unassessed.
        """
        issues = verifier.verify(artifact, context=context)
        cache = self._judge_caches.setdefault(post.id, {})
        with self._llm_events(post, stage="judge", locale=artifact.locale):
            summary = judge_provider.judge_artifact(
                artifact,
                cache=cache,
                timeout=float(
                    getattr(
                        self.settings,
                        "llm_timeout_seconds",
                        llm.DEFAULT_TIMEOUT_SECONDS,
                    )
                ),
            )
        if summary.judged:
            self._event(
                post,
                "verification.judge",
                locale=artifact.locale,
                round=round,
                **summary.event(),
            )
        issues.extend(summary.issues)
        return issues

    def _move(self, post: Post, target: PostState) -> Post:
        if post.state == target:
            post.updated_at = utcnow()
            self.store.update_post(post)
            return post
        state.check(post.state, target)
        post.state = target
        post.updated_at = utcnow()
        self.store.update_post(post)
        self._event(post, f"state.{target.value}")
        return post

    def _ensure(self, post: Post, target: PostState) -> Post:
        """Move to a stage only when the post is not already there."""
        if post.state == target:
            return post
        return self._move(post, target)

    def _voice(self, post: Post) -> Voice:
        """A named profile when the caller has one, the site's own voice otherwise.

        A tenant is not asked to author a voice file. Its voice is what it says
        about itself, so a brief that names no profile gets a voice composed from
        its own facts; only a real publication with an editor's point of view
        keeps a file on disk.
        """
        if post.brief.voice and post.brief.voice != "default":
            return load_voice(self.settings.voice_dir, post.brief.voice)
        return derive_voice(post.brief)

    def _pick(self, post: Post) -> Topic:
        candidates = self.candidate_source.candidates(post.tenant, limit=10)
        if not candidates:
            raise Hold("mode=pick found no candidates for this tenant")
        chosen = candidates[0]
        self._event(post, "candidate.chosen", id=chosen.id, question=chosen.question)
        if (
            chosen.evidence.source_urls
            and not post.brief.evidence.source_urls
            # A brief that pins a manifest already names its evidence. Copying a
            # candidate's URLs into it would break the one-of-two rule the brief
            # is validated against, and a resumed post would then fail to load.
            and not post.brief.evidence.manifest_hash
        ):
            post.brief.evidence.source_urls = list(chosen.evidence.source_urls)
        return Topic(
            question=chosen.question,
            angle=chosen.angle,
            primary_keyword=chosen.primary_keyword,
            cluster=chosen.cluster,
        )

    def _unique_slug(self, post: Post, artifact: Artifact) -> str:
        # A brief that names the URL fixes the slug: the destination already
        # knows where the page lives, and a retry must not drift to "-2".
        from urllib.parse import urlparse

        target = urlparse(post.brief.target.url.strip())
        fixed = slugify(target.path.rstrip("/").rsplit("/", 1)[-1]) if target.path else ""
        if fixed:
            return fixed
        taken = {
            str(row.get("slug") or "")
            for row in self.store.published_index(post.tenant, post.brief.destination.adapter)
        }
        taken |= {
            str(item["slug"])
            for other in self.store.list_posts(post.tenant, limit=200)
            if other["id"] != post.id
            for item in [other["artifacts"].get(artifact.locale)]
            if item and item.get("slug")
        }
        base = artifact.slug or "post"
        candidate = base
        suffix = 2
        while candidate in taken:
            candidate = f"{base}-{suffix}"
            suffix += 1
        return candidate

    def _manifest_sources(self, post: Post) -> list[Source]:
        """The evidence a pinned manifest supplies, and nothing else.

        The brief named a digest; the provider answers the document it stored at
        that digest, and its passages become the sources. A passage the manifest
        does not quote adds no source — the piece is drafted from what was
        actually read, which is the same floor the URL and bundle paths have.
        """
        manifest_hash = post.brief.evidence.manifest_hash
        document = self.evidence.read(tenant=post.tenant, manifest_hash=manifest_hash)
        sources, summary = sources_from_manifest(document)
        pins = document.get("pins") or {}
        gaps = [
            {"field": str(row.get("field") or ""), "why": str(row.get("why") or "")}
            for row in (document.get("gaps") or [])
            if isinstance(row, dict)
        ]
        expires_at = str(document.get("expiresAt") or "")
        expired = _expired(expires_at)
        self._event(
            post,
            "evidence.manifest",
            hash=document.get("hash") or manifest_hash,
            manifest_id=document.get("id") or "",
            pins=pins,
            gaps=gaps,
            passages=summary["passages"],
            sources=summary["sources"],
            internal_withheld=summary["internal_withheld"],
            expired=expired,
        )
        # Recorded before the passage check, not after it: a post that holds
        # because the manifest carried nothing still has to name the
        # composition it held on, or the durable record of a held piece cannot
        # be traced back to the evidence someone would go and repair.
        post.evidence_source = {
            "kind": "manifest",
            "hash": document.get("hash") or manifest_hash,
            "id": document.get("id") or "",
            "purpose": document.get("purpose") or "",
            "pins": pins,
            "gaps": gaps,
            "created_at": document.get("createdAt") or "",
            "expires_at": expires_at,
            "expired": expired,
            **summary,
        }
        if not sources:
            named = ", ".join(sorted({row["field"] for row in gaps if row["field"]}))
            raise Hold(
                f"the pinned manifest {manifest_hash} names no readable passage"
                + (f"; it reports: {named}" if named else "")
            )
        return sources

    # -- trusted commissioning provider path ------------------------------
    def _stored_commission(self, post_id: str) -> dict[str, Any] | None:
        """Latest persisted ``commission/1`` decision for this post, if any."""
        found: dict[str, Any] | None = None
        for event in self.store.events(post_id):
            data = event.get("data")
            if (
                event.get("type") == "commission.decided"
                and isinstance(data, dict)
                and data.get("schema") == "commission/1"
            ):
                found = data
        return found

    def _uses_commissioning(self, post: Post) -> bool:
        """Whether this run must use the injected commissioning provider.

        A previously recorded commission keeps this path active even when the
        provider is now absent or the brief's kind/mode changed, so a restart
        fails closed instead of falling back to the adapter-only coverage
        decision, social/translation routing or picker.
        """
        if self._stored_commission(post.id) is not None:
            return True
        return bool(
            self.commissioning_provider is not None
            and post.brief.evidence.manifest_hash
        )

    def _commission_hold(
        self,
        post: Post,
        reason: str,
        *,
        refs: tuple[str, ...] = (),
        packet: ReportingPacket | None = None,
        decision: CommissionDecision | None = None,
        expected: ManifestExpectation | None = None,
        kind: str = "hold",
        plan: Mapping[str, Any] | None = None,
    ) -> Post:
        """Persist a safe non-clearance refusal for a commission outcome."""
        payload = commissioning.commission_refusal_payload(
            reason,
            refs=refs,
            packet=packet,
            decision=decision,
            expected=expected,
            kind=kind,
            plan=plan,
        )
        stage = "commission.review" if kind in {"review", "needs_reporting"} else "commission"
        if kind in {"review", "needs_reporting"}:
            if reason == "commission_reviewed":
                label = "commission draft reviewed and held for owner acceptance"
            elif reason == "commission_needs_reporting":
                label = (
                    "commission draft held as needs_reporting after independent review"
                )
            elif reason == "commission_review_failed":
                label = "commission review failed and held without revision"
            else:
                label = "commission draft held pending independent review"
            message = label
        else:
            message = f"commission {kind}: {reason}"
        return self._hold(post, message, refusal=payload, stage=stage)

    def _resolve_quality_reviewer(self) -> ReviewStage | None:
        """Configured independent review stage, or None for legacy pending hold."""
        configured = self.quality_reviewer
        direct = (
            self._review_pin,
            self._review_required_points,
            self._review_extraction_transport,
            self._review_review_transport,
        )
        if configured is None and not any(value is not None for value in direct):
            return None
        if configured is None:
            return ReviewStage(
                pin=self._review_pin,
                required_points=self._review_required_points,
                extraction_transport=self._review_extraction_transport,
                review_transport=self._review_review_transport,
            )
        if isinstance(configured, ReviewStage):
            return configured
        if hasattr(configured, "run") and hasattr(configured, "evaluate_round"):
            return configured
        raise ValueError("invalid_review_config")

    def _review_hold(
        self,
        post: Post,
        *,
        artifact: Artifact,
        status: str,
        packet: ReportingPacket,
        decision: CommissionDecision,
        expected: ManifestExpectation,
    ) -> Post:
        if status == "reviewed":
            reason, kind = "commission_reviewed", "review"
        elif status == "needs_reporting":
            reason, kind = "commission_needs_reporting", "needs_reporting"
        else:
            reason, kind = "commission_review_failed", "review"
        return self._commission_hold(
            post,
            reason,
            packet=packet,
            decision=decision,
            expected=expected,
            kind=kind,
        )

    def _commission_evidence_source(
        self, manifest: Mapping[str, Any], packet: ReportingPacket
    ) -> dict[str, Any]:
        """Manifest provenance recorded for selected compact reporting sources."""
        pins = manifest.get("pins") if isinstance(manifest.get("pins"), dict) else {}
        gaps = [
            {"field": str(row.get("field") or ""), "why": str(row.get("why") or "")}
            for row in (manifest.get("gaps") or [])
            if isinstance(row, dict)
        ]
        expires_at = str(manifest.get("expiresAt") or "")
        internal = sum(
            1
            for row in (manifest.get("passages") or [])
            if isinstance(row, dict) and row.get("internalUseOnly") is True
        )
        return {
            "kind": "manifest",
            "hash": manifest.get("hash") or "",
            "id": manifest.get("id") or "",
            "purpose": manifest.get("purpose") or "",
            "pins": pins,
            "gaps": gaps,
            "created_at": manifest.get("createdAt") or "",
            "expires_at": expires_at,
            "expired": _expired(expires_at),
            "passages": len(packet.selected_passage_ids),
            "sources": len(packet.sources),
            "internal_withheld": internal,
            "skipped_passages": 0,
        }

    def _plan_findings(self, raw: ReportingPacketInputs) -> list[Any]:
        """Findings available to the plan stage.

        The research adapter attaches validated active findings. Older manual
        inputs that only pin required facts still get a deterministic fallback
        plan from the fact statements, without making a model call.
        """
        attached = list(getattr(raw, "findings", ()) or ())
        if attached:
            return attached
        statements = commissioning._required_fact_statements(raw.provenance)
        derived: list[dict[str, Any]] = []
        for fact in raw.request.required_facts:
            statement = statements.get(fact.key, "")
            if not statement:
                continue
            derived.append(
                {
                    "finding_id": fact.key,
                    "statement": statement,
                    "what_changed": "",
                    "affected_segments": (),
                    "attribution_required": bool(fact.attribution_required),
                    "attribution": fact.attribution,
                }
            )
        return derived

    def _plan_target_urls_and_terms(
        self,
        post: Post,
        raw: ReportingPacketInputs,
        target: dict[str, str] | None,
    ) -> tuple[list[str], list[str]]:
        """Assignment target/prior-page URLs and topic terms for demand matching."""
        urls: list[str] = []
        metadata = post.brief.metadata if isinstance(post.brief.metadata, dict) else {}
        for value in (
            post.brief.target.url,
            metadata.get("prior_page_url"),
            metadata.get("target_url"),
        ):
            if isinstance(value, str) and value.strip():
                urls.append(value.strip())
        coverage = raw.request.coverage
        if coverage is not None:
            wanted = set()
            if target is not None:
                wanted.add(target.get("canonical_id", ""))
            if raw.request.explicit_target_canonical_id:
                wanted.add(raw.request.explicit_target_canonical_id)
            for item in getattr(coverage, "items", ()) or ():
                if target is not None and not wanted:
                    continue
                if target is not None and item.canonical_id not in wanted:
                    continue
                for alias in getattr(item, "aliases", ()) or ():
                    if isinstance(alias, str) and alias.strip():
                        urls.append(alias.strip())
        scope = raw.manifest.get("scope") if isinstance(raw.manifest, Mapping) else None
        terms: list[str] = []
        if isinstance(scope, Mapping):
            for key in ("market", "city"):
                value = scope.get(key)
                if isinstance(value, str) and value.strip():
                    terms.append(value.strip())
            topics = scope.get("topics")
            if isinstance(topics, (list, tuple)):
                terms.extend(str(item) for item in topics if str(item).strip())
        return list(dict.fromkeys(urls)), terms

    def _writer_plan_raw(self) -> tuple[str | None, Any]:
        """Raw content and parsed object from the writer's last plan attempt."""
        raw = getattr(self.writer, "last_plan_raw_response", None)
        parsed = getattr(self.writer, "last_plan_parsed", None)
        if isinstance(raw, str) and raw.strip():
            return raw, copy.deepcopy(parsed)
        response = getattr(self.writer, "last_plan_response", None)
        if isinstance(response, Mapping):
            choices = response.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                message = (
                    first.get("message") if isinstance(first, Mapping) else None
                )
                content = (
                    message.get("content") if isinstance(message, Mapping) else None
                )
                if isinstance(content, str):
                    return content, copy.deepcopy(parsed)
        if isinstance(parsed, (Mapping, list)):
            try:
                return json.dumps(parsed, ensure_ascii=False, sort_keys=True), copy.deepcopy(parsed)
            except (TypeError, ValueError):
                pass
        return None, copy.deepcopy(parsed)

    def _plan_stage(
        self,
        post: Post,
        *,
        raw: ReportingPacketInputs,
        writer_brief: Any,
        voice: Voice,
        locale: str,
        target: dict[str, str] | None,
        findings: list[Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Plan call with one bounded repair, or deterministic fallback."""
        conflicts = (
            tuple(getattr(raw.analysis, "unresolved_conflicts", ()) or ())
            if raw.analysis is not None
            else ()
        )
        target_urls, extra_terms = self._plan_target_urls_and_terms(
            post, raw, target
        )
        search_context = plan_provider.plan_search_context_from_brief(
            post.brief,
            getattr(raw, "search_demand", None),
            target_urls=target_urls,
            assignment_terms=extra_terms,
        )
        plan_method = getattr(self.writer, "plan", None)
        has_attached_findings = bool(getattr(raw, "findings", ()))
        plan: Any
        attempts: list[dict[str, Any]] = []
        if has_attached_findings and findings and callable(plan_method):
            repair: dict[str, Any] | None = None
            for attempt_no in (1, 2):
                exc: plan_provider.PlanValidationError | None = None
                try:
                    plan_kwargs = {
                        "brief": writer_brief,
                        "voice": voice,
                        "locale": locale,
                        "findings": findings,
                        "analysis": raw.analysis,
                        "search_demand": getattr(raw, "search_demand", None),
                        "target_urls": target_urls,
                        "assignment_terms": extra_terms,
                    }
                    if repair is not None:
                        plan_kwargs["repair"] = copy.deepcopy(repair)
                    plan = plan_method(**plan_kwargs)
                except plan_provider.PlanValidationError as caught:
                    exc = caught
                    plan = None
                if exc is None and not isinstance(plan, Mapping):
                    exc = plan_provider.PlanValidationError(
                        "invalid_plan",
                        "writer plan did not return an object",
                    )
                if exc is not None:
                    raw_response = getattr(exc, "raw_response", None)
                    parsed_plan = getattr(exc, "parsed_plan", None)
                    if raw_response is None and parsed_plan is None:
                        raw_response, parsed_plan = self._writer_plan_raw()
                    errors = [exc.to_dict()]
                    attempts.append(
                        {
                            "attempt": attempt_no,
                            "status": "invalid",
                            "raw_response": copy.deepcopy(raw_response),
                            "parsed_plan": copy.deepcopy(parsed_plan),
                            "errors": copy.deepcopy(errors),
                        }
                    )
                    if attempt_no == 1:
                        previous_raw = (
                            raw_response
                            if isinstance(raw_response, str)
                            and raw_response.strip()
                            else (
                                json.dumps(
                                    parsed_plan,
                                    ensure_ascii=False,
                                    sort_keys=True,
                                )
                                if parsed_plan is not None
                                else ""
                            )
                        )
                        repair = {
                            "attempt": 2,
                            "previous_raw": previous_raw,
                            "errors": copy.deepcopy(errors),
                        }
                        continue
                    invalid = plan_provider.invalid_plan_diagnostics(
                        attempts,
                        errors=errors,
                        search_context=search_context,
                    )
                    return invalid, attempts
                raw_response, parsed_plan = self._writer_plan_raw()
                if parsed_plan is None:
                    parsed_plan = copy.deepcopy(dict(plan))
                attempts.append(
                    {
                        "attempt": attempt_no,
                        "status": str(plan.get("status") or "accepted"),
                        "raw_response": copy.deepcopy(raw_response),
                        "parsed_plan": copy.deepcopy(parsed_plan),
                        "errors": [],
                    }
                )
                break
        else:
            plan = plan_provider.fallback_plan(
                brief=writer_brief,
                findings=findings,
                conflicts=conflicts,
                search_context=search_context,
            )
        if not isinstance(plan, Mapping):
            raise plan_provider.PlanValidationError(
                "invalid_plan", "writer plan did not return an object"
            )
        plan = copy.deepcopy(dict(plan))
        # Always record the demand context and matched ids, even when a custom
        # writer plan omitted the metadata.
        if plan.get("status") not in {"declined", "invalid"}:
            plan.setdefault("search_demand", search_context["summary"])
            plan.setdefault(
                "matched_opportunity_ids", search_context["matched_opportunity_ids"]
            )
            plan.setdefault(
                "informing_opportunity_ids",
                search_context["informing_opportunity_ids"],
            )
            plan.setdefault("search_queries", search_context["queries"])
            plan.setdefault(
                "matched_opportunities", search_context["matched_opportunities"]
            )
        return plan, attempts

    def _run_commissioned(
        self, post: Post, voice: Voice, guard: Callable[[], None]
    ) -> Post:
        """Commission before drafting from the injected trusted provider.

        The provider supplies raw manifest/request/provenance inputs for this
        pinned assignment; Editorial validates identity, constructs the packet,
        records a safe ``commission/1`` decision and uses only the selected
        compact sources. Reportable drafts are held pending independent review
        with no publication, approval or verified clearance enabled.
        """
        stored = self._stored_commission(post.id)
        provider = self.commissioning_provider
        if provider is None:
            return self._commission_hold(
                post, "commission_provider_missing", refs=("provider",)
            )
        problem = commissioning.validate_commission_post(post)
        if problem is not None:
            return self._commission_hold(post, problem[0], refs=problem[1])

        if post.sources:
            issues = self._retention_issues(list(post.sources))
            if issues:
                raise RetentionRefused(issues, stage="resume.sources")
        for existing in post.artifacts.values():
            if existing.sources:
                issues = self._retention_issues(list(existing.sources))
                if issues:
                    raise RetentionRefused(issues, stage="resume.artifact")

        try:
            raw = provider.packet_inputs(post)
        except Exception:  # noqa: BLE001 - fail closed without leaking provider detail
            return self._commission_hold(
                post, "commission_provider_failed", refs=("provider",)
            )
        problem = commissioning.validate_commission_inputs(post, raw)
        if problem is not None:
            return self._commission_hold(post, problem[0], refs=problem[1])
        assert isinstance(raw, ReportingPacketInputs)

        packet = build_reporting_packet(
            raw.manifest,
            expected=raw.expected,
            request=raw.request,
            provenance=raw.provenance,
        )
        if packet.hold is not None:
            return self._commission_hold(
                post,
                packet.hold.reason,
                refs=packet.hold.missing_refs,
                packet=packet,
                expected=raw.expected,
            )
        decision = packet.decision
        if decision is None:
            return self._commission_hold(
                post,
                "invalid_commission_decision",
                refs=("decision",),
                packet=packet,
                expected=raw.expected,
            )

        target, target_problem = commissioning.resolve_commission_target(
            decision, raw.request
        )
        if target_problem is not None:
            return self._commission_hold(
                post,
                target_problem,
                refs=("target",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )

        if stored is not None:
            stored_problem = commissioning.stored_commission_problem(
                stored,
                post_id=post.id,
                expected=raw.expected,
                manifest=raw.manifest,
                packet=packet,
                decision=decision,
                target=target,
            )
            if stored_problem is not None:
                return self._commission_hold(
                    post,
                    stored_problem,
                    refs=(
                        ("target",)
                        if stored_problem == "stale_target"
                        else ("packet_digest",)
                    ),
                    packet=packet,
                    decision=decision,
                    expected=raw.expected,
                )

        if not commissioning.stored_sources_match(post, packet):
            return self._commission_hold(
                post,
                "stored_sources_mismatch",
                refs=("post.sources",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )

        if decision.disposition in {"skip", "needs_reporting"}:
            if stored is None:
                self._event(
                    post,
                    "commission.decided",
                    **commissioning.commission_event_payload(
                        post,
                        raw.expected,
                        raw.manifest,
                        raw.request,
                        packet,
                        decision,
                    ),
                )
            return self._commission_hold(
                post,
                decision.reason,
                refs=decision.missing_refs,
                packet=packet,
                decision=decision,
                expected=raw.expected,
                kind=decision.disposition,
            )

        if commissioning.commission_target_conflict(
            post, raw.request, decision, target
        ):
            return self._commission_hold(
                post,
                "target_conflict",
                refs=("target",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )
        if (
            post.brief.format == "page_update"
            and decision.disposition != "update_existing"
        ):
            return self._commission_hold(
                post,
                "unresolved_target",
                refs=("target",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )
        writer_brief, context_problem = commissioning.commission_writer_brief(
            post,
            raw.request,
            target,
            raw.analysis,
            raw.companion_digest,
            provenance=raw.provenance,
        )
        if context_problem is not None:
            context_refs: tuple[str, ...] = ("brief",)
            if (
                context_problem == "bounded_analysis_overflow"
                and raw.analysis is not None
                and raw.analysis.overflow_fields
            ):
                context_refs = tuple(
                    f"analysis.{name}" for name in raw.analysis.overflow_fields
                )
            return self._commission_hold(
                post,
                context_problem,
                refs=context_refs,
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )
        for existing_locale, existing_artifact in post.artifacts.items():
            if existing_locale not in post.brief.locales or not commissioning.commission_artifact_bound(
                existing_artifact,
                locale=existing_locale,
                packet=packet,
                decision=decision,
                target=target,
            ):
                return self._commission_hold(
                    post,
                    "artifact_unbound",
                    refs=(f"artifact:{existing_locale}",),
                    packet=packet,
                    decision=decision,
                    expected=raw.expected,
                )
        if stored is None:
            self._event(
                post,
                "commission.decided",
                **commissioning.commission_event_payload(
                    post,
                    raw.expected,
                    raw.manifest,
                    raw.request,
                    packet,
                    decision,
                ),
            )

        if post.sources:
            sources = self._stored_sources(post)
        else:
            sources = list(packet.sources)
            post.sources = [
                Source(
                    id=source.id,
                    url=source.url,
                    final_url=source.final_url,
                    title=source.title,
                    publisher=source.publisher,
                    published_at=source.published_at,
                    fetched_at=source.fetched_at,
                    sha256=source.sha256,
                    passages=list(source.passages),
                    passage_ids=list(source.passage_ids),
                    excerpt_digest=source.excerpt_digest,
                )
                for source in sources
            ]
            self.store.put_sources(sources)
        post.evidence_source = self._commission_evidence_source(
            raw.manifest, packet
        )
        self.store.update_post(post)

        if target is not None:
            existing_url = (
                post.brief.target.url
                if post.brief.target.mode == "update"
                and (
                    not post.brief.target.external_id
                    or post.brief.target.external_id == target["canonical_id"]
                )
                else ""
            )
            coverage = Coverage(
                disposition="update_existing",
                existing_post_id=target["canonical_id"],
                existing_url=existing_url,
                similarity=1.0,
                rationale=decision.reason,
            )
        else:
            coverage = Coverage(
                disposition="new",
                similarity=0.0,
                rationale=decision.reason,
            )
        binding = commissioning.commission_record(packet, decision, target)
        if post.state in {
            PostState.PLANNING,
            PostState.QUEUED,
            PostState.RESEARCHING,
        }:
            self._move(post, PostState.DRAFTING)

        locale = post.brief.locales[0]
        try:
            review_stage = self._resolve_quality_reviewer()
        except Exception as exc:  # noqa: BLE001 - fail closed before the writer
            code = str(getattr(exc, "code", "") or "invalid_review_config")
            return self._commission_hold(
                post,
                "invalid_review_config",
                refs=(f"review.{code}",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )
        guard()
        findings = self._plan_findings(raw)
        existing_artifact = post.artifacts.get(locale)
        plan: dict[str, Any]
        plan_attempts: list[dict[str, Any]] = []
        if existing_artifact is not None:
            stored_plan = existing_artifact.editorial.get("plan")
            if isinstance(stored_plan, Mapping):
                plan = copy.deepcopy(dict(stored_plan))
                plan_attempts = copy.deepcopy(
                    list(
                        existing_artifact.editorial.get("plan_attempts")
                        or post.evidence_source.get("plan_attempts")
                        or []
                    )
                )
            else:
                target_urls, extra_terms = self._plan_target_urls_and_terms(
                    post, raw, target
                )
                search_context = plan_provider.plan_search_context_from_brief(
                    post.brief,
                    getattr(raw, "search_demand", None),
                    target_urls=target_urls,
                    assignment_terms=extra_terms,
                )
                conflicts = (
                    tuple(
                        getattr(raw.analysis, "unresolved_conflicts", ()) or ()
                    )
                    if raw.analysis is not None
                    else ()
                )
                plan = plan_provider.fallback_plan(
                    brief=writer_brief,
                    findings=findings,
                    conflicts=conflicts,
                    search_context=search_context,
                )
        else:
            try:
                plan, plan_attempts = self._plan_stage(
                    post,
                    raw=raw,
                    writer_brief=writer_brief,
                    voice=voice,
                    locale=locale,
                    target=target,
                    findings=findings,
                )
            except plan_provider.PlanValidationError as exc:
                self._event(
                    post,
                    "plan.invalid",
                    locale=locale,
                    code=exc.code,
                    detail=exc.detail,
                    refs=list(exc.refs),
                )
                return self._commission_hold(
                    post,
                    "invalid_plan",
                    refs=tuple(dict.fromkeys(("plan", *exc.refs))),
                    packet=packet,
                    decision=decision,
                    expected=raw.expected,
                )
        plan_raw_responses = [
            copy.deepcopy(item.get("raw_response")) for item in plan_attempts
        ]
        if plan.get("status") == "invalid":
            parsed_plan = copy.deepcopy(plan.get("parsed_plan"))
        elif plan_attempts:
            parsed_plan = copy.deepcopy(plan_attempts[-1].get("parsed_plan"))
        else:
            parsed_plan = copy.deepcopy(plan)
        if not isinstance(parsed_plan, Mapping):
            parsed_plan = copy.deepcopy(plan)
        post.evidence_source["plan_raw_responses"] = copy.deepcopy(
            plan_raw_responses
        )
        post.evidence_source["plan_parsed"] = copy.deepcopy(parsed_plan)
        post.evidence_source["plan_attempts"] = copy.deepcopy(plan_attempts)

        def record_plan_outcome() -> None:
            post.evidence_source["plan"] = copy.deepcopy(plan)
            self.store.update_post(post)

        if plan.get("status") == "invalid":
            record_plan_outcome()
            last_error = (
                dict(plan.get("errors")[-1])
                if isinstance(plan.get("errors"), list) and plan.get("errors")
                else {"code": "invalid_plan", "detail": "", "refs": []}
            )
            self._event(
                post,
                "plan.invalid",
                locale=locale,
                code=last_error.get("code", "invalid_plan"),
                detail=last_error.get("detail", ""),
                refs=list(last_error.get("refs") or []),
                attempts=len(plan_attempts),
            )
            return self._commission_hold(
                post,
                "invalid_plan",
                refs=tuple(
                    dict.fromkeys(("plan", *list(last_error.get("refs") or [])))
                ),
                packet=packet,
                decision=decision,
                expected=raw.expected,
                plan=plan,
            )
        if plan.get("status") == "declined":
            record_plan_outcome()
            self._event(
                post,
                "plan.declined",
                locale=locale,
                status="declined",
            )
            return self._commission_hold(
                post,
                "plan_declined",
                refs=("plan",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
                kind="skip",
                plan=plan,
            )
        writer_brief = commissioning.apply_plan_to_brief(writer_brief, plan)
        post.evidence_source["plan"] = copy.deepcopy(plan)
        post.evidence_source["plan_excluded_findings"] = copy.deepcopy(
            list(plan.get("excluded_findings") or [])
        )
        self.store.update_post(post)
        self._event(
            post,
            "plan.decided",
            locale=locale,
            status=plan.get("status"),
            target_words=plan.get("target_words"),
            included_finding_ids=list(plan.get("included_finding_ids") or []),
            excluded_finding_ids=list(plan.get("excluded_finding_ids") or []),
            conflict_finding_ids=list(plan.get("conflict_finding_ids") or []),
            matched_opportunity_ids=list(plan.get("matched_opportunity_ids") or []),
            informing_opportunity_ids=list(
                plan.get("informing_opportunity_ids") or []
            ),
            search_demand=copy.deepcopy(plan.get("search_demand")),
        )
        expected_sources = commissioning.source_identities(sources)
        if existing_artifact is None:
            writer_sources = [source.model_copy(deep=True) for source in sources]
            with self._llm_events(post, stage="draft", locale=locale):
                artifact = self.writer.write(
                    brief=writer_brief,
                    voice=voice,
                    locale=locale,
                    sources=writer_sources,
                )
            writer_problem = commissioning.writer_result_problem(
                artifact, locale, expected_sources
            )
            if writer_problem is not None:
                return self._commission_hold(
                    post,
                    writer_problem[0],
                    refs=writer_problem[1],
                    packet=packet,
                    decision=decision,
                    expected=raw.expected,
                )
            artifact.id = f"art_{post.id}_{locale}_r{artifact.revision}"
            artifact.post_id = post.id
            artifact.deliverable = post.brief.artifact_kind
            artifact.role = "original"
            artifact.parent_hash = ""
            artifact.content_hash = ""
            artifact.coverage = coverage
            artifact.editorial.update(
                {
                    "question": raw.request.reader_question.strip(),
                    "angle": post.brief.topic.angle,
                    "started_at": utcnow().isoformat(),
                    "plan": copy.deepcopy(plan),
                    "plan_raw_responses": copy.deepcopy(plan_raw_responses),
                    "plan_parsed": copy.deepcopy(parsed_plan),
                    "plan_attempts": copy.deepcopy(plan_attempts),
                }
            )
            artifact.editorial["commission"] = dict(binding)
            artifact.editorial["hold"] = {
                "reason": "independent_review_required",
                "review": "pending_independent_review",
            }
            artifact.status = "held"
            try:
                artifact.document = deliverables.document_for(artifact)
            except deliverables.DeliverableError:
                return self._commission_hold(
                    post,
                    "invalid_writer_result",
                    refs=("artifact.document",),
                    packet=packet,
                    decision=decision,
                    expected=raw.expected,
                )
            # Hold + commission binding are complete before the first save.
            self.store.put_artifact(artifact)
            post.artifacts[locale] = artifact

        artifact = post.artifacts.get(locale)
        if artifact is None:
            return self._commission_hold(
                post,
                "invalid_writer_result",
                refs=("artifact",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )
        if (
            artifact.editorial.get("plan") != plan
            or artifact.editorial.get("plan_raw_responses") != plan_raw_responses
            or artifact.editorial.get("plan_parsed") != parsed_plan
            or artifact.editorial.get("plan_attempts") != plan_attempts
        ):
            artifact.editorial["plan"] = copy.deepcopy(plan)
            artifact.editorial["plan_raw_responses"] = copy.deepcopy(
                plan_raw_responses
            )
            artifact.editorial["plan_parsed"] = copy.deepcopy(parsed_plan)
            artifact.editorial["plan_attempts"] = copy.deepcopy(plan_attempts)
            self.store.put_artifact(artifact)
        stored_review = artifact.editorial.get("review")
        if (
            isinstance(stored_review, dict)
            and stored_review.get("status") in {"reviewed", "needs_reporting", "failed"}
        ):
            return self._review_hold(
                post,
                artifact=artifact,
                status=str(stored_review["status"]),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )
        if review_stage is None:
            return self._commission_hold(
                post,
                "commission_review_required",
                packet=packet,
                decision=decision,
                expected=raw.expected,
                kind="review",
            )

        def bindings_for(current: Artifact) -> quality_report.QualityBindings:
            return quality_report.QualityBindings(
                commission_digest=str(decision.input_digest),
                packet_digest=str(packet.packet_digest),
                manifest_id=str(raw.expected.manifest_id),
                manifest_hash=str(raw.expected.manifest_hash),
                tenant=post.tenant,
                post_id=post.id,
                locale=locale,
                artifact_id=current.id,
                artifact_revision=int(current.revision),
            )

        def write_correction(
            previous: Artifact, issues: list[dict[str, Any]]
        ) -> tuple[Artifact, dict[str, Any]]:
            formatter = getattr(review_stage, "format_issue", None)
            if callable(formatter):
                formatted = [formatter(issue) for issue in issues]
            else:
                formatted = [
                    ReviewStage.format_issue(issue) for issue in issues
                ]
            writer_sources = [source.model_copy(deep=True) for source in sources]
            with self._llm_events(post, stage="correction", locale=locale):
                revised = self.writer.write(
                    brief=writer_brief,
                    voice=voice,
                    locale=locale,
                    sources=writer_sources,
                    previous=previous,
                    issues=formatted,
                )
            problem = commissioning.writer_result_problem(
                revised, locale, expected_sources
            )
            if problem is not None:
                raise WriterError(problem[0])
            revised.revision = previous.revision + 1
            revised.id = f"art_{post.id}_{locale}_r{revised.revision}"
            revised.post_id = post.id
            revised.deliverable = post.brief.artifact_kind
            revised.role = "original"
            revised.parent_hash = ""
            revised.content_hash = ""
            revised.coverage = previous.coverage.model_copy(deep=True)
            editorial = copy.deepcopy(previous.editorial)
            editorial.update(copy.deepcopy(revised.editorial))
            editorial["hold"] = {
                "reason": "independent_review_required",
                "review": "pending_independent_review",
            }
            revised.editorial = editorial
            revised.status = "held"
            try:
                revised.document = deliverables.document_for(revised)
            except deliverables.DeliverableError as exc:
                raise WriterError("invalid_correction_document") from exc
            # The corrected revision is persisted before its fresh review pays
            # for another paid round; a kill never loses it.
            self.store.put_artifact(revised)
            post.artifacts[locale] = revised
            return revised, writer_call_record(self.writer, issues=issues)

        max_rounds = max(0, int(post.brief.policy.fact_check_rounds))
        try:
            plan_required_points = plan_provider.required_points_from_plan(
                plan, findings
            )
        except Exception:
            return self._commission_hold(
                post,
                "invalid_plan",
                refs=("plan.required_points",),
                packet=packet,
                decision=decision,
                expected=raw.expected,
            )
        result = review_stage.run(
            artifact=artifact,
            sources=list(sources),
            bindings_factory=bindings_for,
            max_rounds=max_rounds,
            write_correction=write_correction,
            required_points=plan_required_points,
            target_words=plan.get("target_words"),
            thesis=str(plan.get("thesis") or ""),
            findings=findings,
        )
        final_artifact = result.get("artifact") or artifact
        outcome = str(result.get("status") or "failed")
        if outcome not in {"reviewed", "needs_reporting", "failed"}:
            outcome = "failed"
        report = result.get("report")
        rounds = copy.deepcopy(result.get("rounds") or [])
        issues = copy.deepcopy(result.get("issues") or [])
        final_artifact.status = outcome
        final_artifact.editorial["review"] = {
            "status": outcome,
            "required_points": copy.deepcopy(plan_required_points),
            "rounds": rounds,
            "issues": issues,
            "style_warnings": copy.deepcopy(result.get("style_warnings") or []),
            "report": copy.deepcopy(report),
            "report_validation": copy.deepcopy(result.get("report_validation")),
            "review_input_digest": (
                report.get("bindings", {}).get("review_input_digest")
                if isinstance(report, Mapping)
                and isinstance(report.get("bindings"), Mapping)
                else None
            ),
            "max_rounds": max_rounds,
            "corrections": sum(
                1
                for row in rounds
                if isinstance(row, Mapping) and "correction" in row
            ),
            "discarded": sum(
                1
                for row in rounds
                if isinstance(row, Mapping)
                and row.get("outcome") == "discarded"
            ),
        }
        final_artifact.editorial["hold"] = {
            "reason": {
                "reviewed": "independent_review_passed",
                "needs_reporting": "independent_review_needs_reporting",
                "failed": "independent_review_failed",
            }[outcome],
            "review": outcome,
        }
        if outcome == "needs_reporting":
            final_artifact.editorial["hold"]["issues"] = copy.deepcopy(issues)
        self.store.put_artifact(final_artifact)
        post.artifacts[locale] = final_artifact
        for round_record in rounds:
            if not isinstance(round_record, Mapping):
                continue
            self._event(
                post,
                "review.round",
                locale=locale,
                round=round_record.get("round"),
                status=round_record.get("status"),
                outcome=round_record.get("outcome"),
                verdict_counts=copy.deepcopy(round_record.get("verdict_counts")),
                extraction=copy.deepcopy(round_record.get("extraction")),
                review=copy.deepcopy(round_record.get("review")),
                correction=copy.deepcopy(round_record.get("correction")),
                discarded=round_record.get("outcome") == "discarded",
                discarded_reason=round_record.get("discarded_reason"),
                retry=round_record.get("retry"),
            )
        self._event(
            post,
            "review.completed",
            locale=locale,
            status=outcome,
            rounds=len(rounds),
            corrections=int(final_artifact.editorial["review"]["corrections"]),
            blockers=list((report or {}).get("blockers") or []),
            report_hash=(report or {}).get("report_hash"),
        )
        return self._review_hold(
            post,
            artifact=final_artifact,
            status=outcome,
            packet=packet,
            decision=decision,
            expected=raw.expected,
        )

    # -- persisted stage results -----------------------------------------
    def _retained_sources(self, post: Post) -> list[Source]:
        """Every source whose retained text this post or its artifacts rely on."""
        sources: list[Source] = []
        seen: set[tuple[str, str, str]] = set()
        candidates = list(post.sources)
        for artifact in post.artifacts.values():
            candidates.extend(artifact.sources)
        for source in candidates:
            key = (source.id, source.excerpt_digest, source.sha256)
            if key in seen:
                continue
            seen.add(key)
            sources.append(source)
        return sources

    def _retention_issues(self, sources: list[Source]) -> list[dict[str, str]]:
        return self.store.check_retained_evidence(sources)

    def _hold_for_retention(
        self, post: Post, issues: list[dict[str, str]], *, stage: str
    ) -> Post:
        """Refuse a stale or unverifiable piece without destroying receipts."""
        if post.state == PostState.PUBLISHED and not state.can(
            post.state, PostState.HELD
        ):
            # The state machine has one legal route back to a hold: through the
            # publishing state (used only for an update revision). Receipts and
            # artifact history are left intact.
            self._move(post, PostState.PUBLISHING)
        for artifact in post.artifacts.values():
            if artifact.status in {"verified", "incomplete"}:
                # Withdraw verified clearance while keeping the document, hash
                # and any earlier receipt readable as history.
                artifact.status = "held"
                self.store.put_artifact(artifact)
        if post.state == PostState.PUBLISHING or post.receipts:
            # A hold must not hide which locales already landed; reconciliation
            # of existing receipts stays visible without inventing new writes.
            post.delivery = self._delivery_state(post)
        refusal = RetentionRefused(issues, stage=stage)
        return self._hold(
            post, str(refusal), refusal=refusal.refusal, stage=stage
        )

    def _stored_sources(self, post: Post) -> list[Source]:
        """The sources a previous attempt read, with their text restored.

        Research is the expensive stage. A worker killed after it does not buy it
        again; the source list is part of the post and the text is content
        addressed in the store. Integrity was checked against the Store by the
        caller before this reuse; cached source text/passages are never trusted.
        """
        sources: list[Source] = []
        for source in post.sources:
            copy = source.model_copy(deep=True)
            # Restore canonical text AND passage ids/texts from the Store row.
            # The post row's cached passages are not trusted even when the
            # Store row itself proves valid.
            self.store.restore_source(copy)
            sources.append(copy)
        return sources

    def enforce_observed_retention(self, post: Post) -> Post:
        """Return a detached, read-only observation projection.

        GET/replay must not write to the Store, overwrite an active worker or
        rewrite published history. When missing/corrupt evidence affects a
        result that would otherwise convey new readiness or verified clearance,
        the returned copy is projected to a non-clearance ``held``/refusal
        result with verified/incomplete artifacts withdrawn to ``held``. The
        stored post, artifacts, job lease, events and receipts are untouched;
        approval, resume and publish are what persist a refusal through their
        own mutation paths.

        Published history keeps its state, outcome, delivery and receipts. If it
        carries stale verified/incomplete artifact clearance, that clearance is
        withdrawn in the projection and the refusal is attached without
        changing the historical state.
        """
        issues = self._retention_issues(self._retained_sources(post))
        if not issues:
            return post
        projection = post.model_copy(deep=True)
        refusal = RetentionRefused(issues, stage="generation.observe")
        refusal_payload = {**refusal.refusal, "stage": "generation.observe"}
        cleared_clearance = False
        for artifact in projection.artifacts.values():
            if artifact.status in {"verified", "incomplete"}:
                artifact.status = "held"
                cleared_clearance = True
        if post.state == PostState.PUBLISHED:
            # Historical truth: state, outcome, delivery and receipts stay as
            # recorded. Only residual verified/incomplete clearance is withdrawn
            # and the missing-evidence refusal is noted on this projection.
            projection.refusal = refusal_payload
            projection.error = str(refusal)[:2000]
            return projection
        ready_or_awaiting = post.state in {
            PostState.READY,
            PostState.AWAITING_APPROVAL,
        }
        if not (ready_or_awaiting or cleared_clearance):
            # Terminal or non-clearance work (a draft/drafting observation with
            # no verified artifact) is not newly conveying clearance.
            return post
        if state.can(projection.state, PostState.HELD):
            projection.state = PostState.HELD
        projection.outcome = "held" if projection.artifacts else "needs_input"
        projection.error = str(refusal)[:2000]
        projection.refusal = refusal_payload
        if post.state == PostState.PUBLISHING or projection.receipts:
            # Keep receipt-backed delivery state truthful in the projection.
            projection.delivery = self._delivery_state(post)
        return projection

    def _persist_draft(self, post: Post, artifact: Artifact) -> None:
        """Store a draft the moment it exists, so a kill cannot lose it."""
        artifact.post_id = post.id
        artifact.deliverable = post.brief.artifact_kind
        artifact.role = "localisation" if post.brief.kind == "translation" else "original"
        artifact.parent_hash = post.brief.parent_artifact_hash
        artifact.status = "draft"
        artifact.content_hash = ""
        self.store.put_artifact(artifact)
        post.artifacts[artifact.locale] = artifact

    # -- pipeline --------------------------------------------------------
    def run(self, post_id: str) -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if post.state in SETTLED:
            return post
        started = time.monotonic()
        locales = max(1, len(post.brief.locales))
        declared = post.brief.policy.total_deadline_seconds(len(post.brief.locales))
        # A deadline shorter than one model call across the provider chain would
        # abort a slow but progressing generation after it answered. Floor each
        # locale at the worst-case chat call wall time.
        call_ceiling = int(
            math.ceil(
                llm.call_wall_seconds(
                    float(
                        getattr(
                            self.settings,
                            "llm_timeout_seconds",
                            llm.DEFAULT_TIMEOUT_SECONDS,
                        )
                    )
                )
            )
        )
        budget = max(declared, call_ceiling * locales)
        deadline = started + budget

        def guard() -> None:
            if time.monotonic() > deadline:
                raise Timeout(f"the editorial deadline of {budget}s was exceeded")

        try:
            # A publish that was interrupted is resumed as a publish. Re-entering
            # planning would re-write an artifact the destination may already
            # hold, and would change the hash the first locale was delivered at.
            if post.state == PostState.PUBLISHING:
                return self.publish(post.id)
            # A recorded commission (or a pinned post with the injected
            # provider) owns the route before social/translation/pick can read
            # a changed kind or mode and bypass the commissioning guard.
            commissioned = self._uses_commissioning(post)
            if not commissioned:
                if self._is_social(post.brief) and not self._social_to_draft(post.brief):
                    return self._run_social(post)
                # A localisation is derived from its parent artifact: no
                # research, no second author, no new sources. It runs before
                # planning because there is nothing to plan or look up.
                if post.brief.kind == "translation":
                    return self._run_translation(post)

            if post.state == PostState.QUEUED:
                self._move(post, PostState.PLANNING)
            if post.brief.mode == "pick" and not commissioned:
                post.brief.topic = self._pick(post)
            guard()
            voice = self._voice(post)
            if commissioned:
                return self._run_commissioned(post, voice, guard)
            coverage = decide(
                post.brief,
                index=self.store.published_index(post.tenant, post.brief.destination.adapter),
                locale=post.brief.locales[0],
            )
            self._event(post, "coverage.decided", **coverage.model_dump())
            if coverage.disposition == "no_publish":
                raise Hold(coverage.rationale)
            if post.brief.format == "page_update" and coverage.disposition != "update_existing":
                raise Hold("format=page_update needs an existing target or a close match")

            if post.sources:
                # Reusing a previous research pass is only sound while the
                # Store still holds the required text; a missing/corrupt row is
                # a hold, never a reason to research, repair or draft again.
                issues = self._retention_issues(list(post.sources))
                if issues:
                    raise RetentionRefused(issues, stage="resume.sources")
            # Any stored artifact is checked before research or a single locale
            # is drafted/reused, so one stale artifact cannot cause research,
            # writer or repair calls before the hold is raised.
            for existing in post.artifacts.values():
                if existing.sources:
                    issues = self._retention_issues(list(existing.sources))
                    if issues:
                        raise RetentionRefused(issues, stage="resume.artifact")
            sources = self._stored_sources(post)
            if not sources:
                if post.state == PostState.PLANNING:
                    self._move(post, PostState.RESEARCHING)
                if post.brief.evidence.manifest_hash:
                    # The caller pinned the evidence instead of fetching it. A
                    # failure here is operational, not an editorial outcome: the
                    # post must not continue with an empty evidence set.
                    sources = self._manifest_sources(post)
                    errors: list[str] = []
                else:
                    sources, errors = research_provider.gather(
                        post.brief, discovery=self.discovery
                    )
                self._event(
                    post,
                    "research.done",
                    sources=[
                        {"id": s.id, "url": s.url, "title": s.title} for s in sources
                    ],
                    errors=errors,
                )
                if len(sources) < max(1, post.brief.evidence.min_sources):
                    raise Hold(
                        f"only {len(sources)} readable source(s); "
                        f"the brief requires {post.brief.evidence.min_sources}"
                    )
                # The source list and the text each source was read as are kept
                # before drafting. A restart reads them back rather than paying
                # for the same pages again.
                post.sources = [
                    Source(
                        id=s.id,
                        url=s.url,
                        final_url=s.final_url,
                        title=s.title,
                        publisher=s.publisher,
                        published_at=s.published_at,
                        fetched_at=s.fetched_at,
                        sha256=s.sha256,
                        passages=list(s.passages),
                        passage_ids=list(s.passage_ids),
                        excerpt_digest=s.excerpt_digest,
                    )
                    for s in sources
                ]
                self.store.put_sources(sources)
                self.store.update_post(post)
            guard()

            # The deliverable kind is the mode, resolved once for the post: it
            # decides which steps exist at all (a body, pictures, a word floor,
            # a slug) and the writer decides which instruction block to use.
            mode = deliverable_mode(post.brief.artifact_kind)
            for locale in post.brief.locales:
                guard()
                artifact = post.artifacts.get(locale)
                if (
                    artifact is not None
                    and artifact.content_hash
                    and artifact.status in {"verified", "incomplete", "published"}
                ):
                    # A completed locale is not drafted again. This is the other
                    # half of resume: the work that finished stays finished.
                    continue
                if (
                    artifact is None
                    and self._is_social(post.brief)
                    and locale in post.brief.social.copy_by_locale
                ):
                    # One brief, two kinds of locale: the copy the caller
                    # supplied is verified as it always was, and the writer is
                    # not asked to write over it. The locale without copy falls
                    # through to the shared draft below.
                    self._ensure(post, PostState.DRAFTING)
                    self._verify_social_copy(post, locale)
                    continue
                if artifact is None:
                    self._ensure(post, PostState.DRAFTING)
                    with self._llm_events(post, stage="draft", locale=locale):
                        artifact = self.writer.write(
                            brief=post.brief,
                            voice=voice,
                            locale=locale,
                            sources=sources,
                        )
                    artifact.id = f"art_{post.id}_{locale}_r{artifact.revision}"
                    artifact.editorial.update(
                        {
                            "question": post.brief.topic.question,
                            "angle": post.brief.topic.angle,
                            "started_at": utcnow().isoformat(),
                        }
                    )
                    self._persist_draft(post, artifact)
                elif post.state in {PostState.PLANNING, PostState.RESEARCHING}:
                    # A stored draft can be reached from planning only by way of
                    # drafting; there is no planning → verifying edge.
                    self._move(post, PostState.DRAFTING)
                if post.brief.artifact_kind == "guide":
                    # Resolved on every pass, not only on the draft that first
                    # wrote it: a stored draft with a reference the manifest does
                    # not carry must not become publishable by being resumed.
                    artifact = self._prepare_guide(post, artifact, sources)
                self._ensure(post, PostState.VERIFYING)
                if not artifact.content_hash:
                    # A draft restored from the store carries no source text (an
                    # artifact never does); put it back so the resumed check is
                    # the same check.
                    self.store.rehydrate(artifact)
                # A copy mode (a caption, an edition, page fields) asserts what
                # its claims say it asserts. When it asserts nothing — a button
                # label, a heading — there is nothing to hold, and the evidence
                # records "none" rather than inventing a pass.
                if mode.writes_body or artifact.claims:
                    artifact = self._verify_loop(post, artifact, voice)

                if mode.writes_body:
                    # The caller's paths are the only internal ones that exist on
                    # the site. An invented one would ship a broken link.
                    body, removed_links = restrict_internal_links(
                        artifact.body_markdown, post.brief.requirements.must_link
                    )
                    if removed_links:
                        artifact.body_markdown = body
                        self._event(
                            post,
                            "artifact.links",
                            locale=locale,
                            removed=removed_links[:6],
                        )

                if mode.plans_images:
                    # Pictures are chosen once, here, so every connector renders
                    # the same piece. Markers in the body point at the asset list.
                    body, assets = image_provider.plan_images(
                        brief=post.brief,
                        locale=locale,
                        body=artifact.body_markdown,
                        tenant=post.tenant,
                        seed=f"{post.id}:{artifact.revision}",
                        queries=artifact.editorial.get("image_queries") or {},
                        alts=artifact.editorial.get("image_alts") or {},
                    )
                    if body != artifact.body_markdown:
                        artifact.body_markdown = body
                    artifact.assets = assets
                    if assets:
                        artifact.editorial["images"] = {
                            "source": "unsplash",
                            "count": len(assets),
                            "inline": sum(
                                1 for asset in assets if asset.get("role") == "inline"
                            ),
                        }
                        self._event(
                            post,
                            "artifact.images",
                            locale=locale,
                            count=len(assets),
                            ids=[asset.get("id") for asset in assets],
                        )
                elif not mode.writes_body:
                    artifact.assets = []

                # A draft far below the requested length is not a piece that can
                # publish. This is the only length rule left: the writer was told
                # what it was writing, and there is no second opinion waiting to
                # send it back. A caption is not short of an article's words.
                if mode.word_floor and (
                    artifact.word_count() < int(post.brief.policy.min_words * 0.6)
                ):
                    raise Hold(
                        f"{locale} draft is {artifact.word_count()} words, below the "
                        f"{post.brief.policy.min_words} requested"
                    )

                if mode.renders_as_page:
                    artifact.slug = self._unique_slug(post, artifact)
                artifact.content_hash = artifact.fingerprint()
                gaps = verifier.gaps(artifact)
                artifact.status = "verified" if not gaps else "incomplete"
                artifact.evidence = self._artifact_evidence(artifact)
                artifact.coverage = coverage
                artifact.editorial["finished_at"] = utcnow().isoformat()
                artifact.meta_title = artifact.meta_title or artifact.title
                artifact.meta_description = artifact.meta_description or artifact.excerpt
                artifact.document = deliverables.document_for(artifact)
                self.store.put_artifact(artifact)
                post.artifacts[locale] = artifact
                self._event(
                    post,
                    "artifact.verified",
                    locale=locale,
                    revision=artifact.revision,
                    content_hash=artifact.content_hash,
                    claims=len(artifact.claims),
                    unassessed=len(gaps),
                    words=artifact.word_count(),
                )

            self._ensure(post, PostState.VERIFYING)
            return self._settle(post)

        except Refused as exc:
            return self._hold(post, str(exc), refusal=exc.verdict, stage=exc.stage)
        except RetentionRefused as exc:
            return self._hold_for_retention(post, exc.issues, stage=exc.stage)
        except Hold as exc:
            return self._hold(post, str(exc))
        except WriterHold as exc:
            return self._hold(post, str(exc))
        except (
            Timeout,
            WriterError,
            AdapterError,
            research_provider.ResearchError,
            translations.TranslationError,
        ) as exc:
            return self._fail(post, str(exc))
        except EvidenceError as exc:
            # A pinned manifest that could not be read is an outage, not an
            # empty evidence set. The code travels with the failure so the lane
            # can tell a timeout from a wiring problem without reading prose.
            return self._fail(post, str(exc))
        except Exception as exc:  # noqa: BLE001 - one bad post must not stop the worker
            return self._fail(post, f"{type(exc).__name__}: {exc}")

    def _run_social(self, post: Post) -> Post:
        """A social post whose copy all arrived grounded: verify and hold.

        The copy arrived grounded; the service's job is to refuse it when the
        claim is unsupported, the copy drifted, or the brand has no right to
        promote the subject. Locales the brief did not supply are not part of
        this path: they are drafted by the same writer an article uses, in the
        normal loop, so they carry sources, claims, a hash and (with a manifest)
        pinned evidence. That is why this path only runs when nothing is left to
        write.
        """
        if post.state == PostState.QUEUED:
            self._move(post, PostState.PLANNING)
        if post.state in {PostState.PLANNING, PostState.RESEARCHING}:
            self._move(post, PostState.DRAFTING)
        for locale in post.brief.locales:
            self._verify_social_copy(post, locale)
        self._ensure(post, PostState.VERIFYING)
        self._record_evidence(post)
        post.outcome = self._outcome(post)
        post.delivery = {"state": "not_requested"}
        self.store.update_post(post)
        self._move(post, PostState.READY)
        return self.store.get_post(post.id) or post

    @staticmethod
    def _is_social(brief: Brief) -> bool:
        """Is this a social brief, under either spelling of the request?"""
        return brief.format == "social" or brief.artifact_kind == "social_copy"

    @staticmethod
    def _social_to_draft(brief: Brief) -> list[str]:
        """The locales the writer has to write, because the caller supplied none.

        A locale with copy is verified; a locale without is drafted. The two may
        sit in one brief, and the writer never touches the one that arrived
        grounded.
        """
        if not Orchestrator._is_social(brief):
            return []
        return [
            locale
            for locale in brief.locales
            if locale not in brief.social.copy_by_locale
        ]

    def _verify_social_copy(self, post: Post, locale: str) -> Artifact:
        """Verify one supplied locale, exactly as the social lane always has."""
        if locale not in post.brief.social.copy_by_locale:
            raise Hold(f"{locale} has no commissioned copy")
        artifact = social_artifacts.build_artifact(post.brief, locale, post.id)
        issues = social_artifacts.verify(post.brief, artifact, locale)
        artifact.deliverable = "social_copy"
        artifact.document = deliverables.document_for(artifact)
        social_claims = artifact.social.claims if artifact.social else []
        supported = sum(1 for claim in social_claims if claim.verdict == "supported")
        unsupported = sum(1 for claim in social_claims if claim.verdict != "supported")
        artifact.evidence = {
            "status": "unsupported" if unsupported else ("supported" if supported else "none"),
            "supported": supported,
            "unassessed": 0,
            "unsupported": unsupported,
            "needs_input": [],
            "advisory": list(artifact.social.uncited) if artifact.social else [],
        }
        if issues:
            artifact.status = "held"
            artifact.editorial["social_issues"] = issues
            self.store.put_artifact(artifact)
            post.artifacts[locale] = artifact
            raise Hold("; ".join(f"{i['code']}: {i['detail']}" for i in issues))
        artifact.content_hash = artifact.fingerprint()
        artifact.status = "verified"
        self.store.put_artifact(artifact)
        post.artifacts[locale] = artifact
        self._event(
            post,
            "artifact.verified",
            locale=locale,
            revision=artifact.revision,
            content_hash=artifact.content_hash,
            claims=len(artifact.social.claims) if artifact.social else 0,
            surface="social",
        )
        return artifact

    # -- the guide deliverable -------------------------------------------
    def _prepare_guide(
        self, post: Post, artifact: Artifact, sources: list[Source]
    ) -> Artifact:
        """Resolve the guide's paragraph references, or hold the post.

        A guide names the passage behind each paragraph. That reference is only a
        reference if this run was given the passage: one that names something the
        manifest does not carry is not dropped and is not support, it is a guide
        that cannot ship. The destination's own floor (four sections, two
        paragraphs each) is checked here too, because a guide that cannot be
        written into the item is not a delivered guide.
        """
        pinned = bool(post.brief.evidence.manifest_hash)
        sections = guides.guide_sections(artifact.document) or guides.sections_from_body(
            artifact.body_markdown
        )
        try:
            sections, report = guides.resolve(sections, sources, pinned=pinned)
            problems = guides.shape_problems(sections)
            if problems:
                raise guides.GuideError("; ".join(problems))
        except guides.GuideError as exc:
            artifact.editorial["guide"] = {
                "status": "refused",
                "namespace": "manifest_passage" if pinned else "source",
                "reason": str(exc)[:600],
            }
            # The draft is kept, and kept as held: it is the only thing a person
            # can read to see which reference was refused. It is not a draft that
            # can be resumed into a publish.
            artifact.status = "held"
            artifact.post_id = post.id
            artifact.evidence = self._artifact_evidence(artifact)
            self.store.put_artifact(artifact)
            post.artifacts[artifact.locale] = artifact
            raise Hold(f"{artifact.locale} guide: {exc}") from exc
        artifact.document = {"sections": sections}
        # One representation: the body a reader-facing connector renders and the
        # typed document a CMS stores are built from the same sections.
        artifact.body_markdown = guides.body_from_sections(sections)
        artifact.editorial["guide"] = {"status": "resolved", **report}
        self._event(
            post,
            "guide.references",
            locale=artifact.locale,
            namespace=report["namespace"],
            sections=report["sections"],
            paragraphs=report["paragraphs"],
            references=len(report["references"]),
            unreferenced=report["unreferenced_paragraphs"],
        )
        return artifact

    def _settle(self, post: Post) -> Post:
        """Finish a generated post: record the evidence, then obey the policy.

        Shared by the generation pipeline and the localisation pass so the two
        cannot disagree about what "ready", approval and publishing mean.
        """
        self._record_evidence(post)
        if post.brief.policy.publish:
            if post.brief.policy.approval == "owner":
                post.outcome = self._outcome(post)
                post.delivery = {"state": "pending", "reason": "awaiting owner approval"}
                self.store.update_post(post)
                self._move(post, PostState.AWAITING_APPROVAL)
                self._event(post, "approval.requested", policy="owner")
            else:
                # The brief asked the pipeline to publish. That is a grant the
                # creating caller had to hold; a resumed job must not acquire
                # a permission the request never had.
                if post.authority and not post.authority.get("publish"):
                    raise state.TransitionError(
                        "this post was created without permission to publish"
                    )
                post.outcome = self._outcome(post)
                self.store.update_post(post)
                return self.publish(post.id)
        else:
            post.outcome = self._outcome(post)
            post.delivery = {"state": "not_requested"}
            self.store.update_post(post)
            self._move(post, PostState.READY)
        return self.store.get_post(post.id) or post

    def _run_translation(self, post: Post) -> Post:
        """Derive one locale from the artifact the brief names, and prove parity.

        Nothing is researched and nothing is written from evidence: the parent
        artifact is the input. The parent is found by its content hash in this
        tenant's store, its sources are copied rather than re-read, and its
        references are carried onto the Spanish document instead of being taken
        from the translator. What the translator supplies is text.
        """
        locale = post.brief.locales[0]
        parent = self.store.artifact_by_hash(post.tenant, post.brief.parent_artifact_hash)
        if parent is None:
            raise Hold(
                f"no artifact with content hash {post.brief.parent_artifact_hash!r} "
                f"is stored for tenant {post.tenant!r}, so there is nothing to localise"
            )
        issues = self._retention_issues(list(parent.sources))
        if issues:
            raise RetentionRefused(issues, stage="translation.parent")
        if post.state == PostState.QUEUED:
            self._move(post, PostState.PLANNING)
        self._event(
            post,
            "translation.parent",
            parent_artifact=parent.id,
            parent_locale=parent.locale,
            content_hash=parent.content_hash,
        )
        if post.state in {PostState.PLANNING, PostState.RESEARCHING}:
            self._move(post, PostState.DRAFTING)
        self._ensure(post, PostState.VERIFYING)

        # The stored text a claim is checked against is the parent's, so it is
        # put back here: rehydrating the parent is not reading anything new.
        parent = self.store.rehydrate(parent)
        with self._llm_events(post, stage="translation", locale=locale):
            answer = self.translator.translate(parent=parent, brief=post.brief, locale=locale)
        artifact = translations.build(
            parent=parent, answer=answer, brief=post.brief, locale=locale
        )
        artifact.post_id = post.id
        artifact.id = f"art_{post.id}_{locale}_r{artifact.revision}"
        artifact.editorial.update(
            {
                "question": post.brief.topic.question,
                "angle": post.brief.topic.angle,
                "started_at": utcnow().isoformat(),
            }
        )
        parity = artifact.editorial.get("parity") or {}
        issues = self._verify_and_judge(
            post, artifact, context=post.brief.evidence.context, round=0
        )
        # A localisation is the same page in another locale, so the slug is the
        # parent's. `-2` would be a second URL for a page that already has one.
        artifact.slug = artifact.slug or parent.slug
        artifact.content_hash = artifact.fingerprint()
        gaps = verifier.gaps(artifact)
        artifact.evidence = self._artifact_evidence(artifact)
        artifact.coverage = Coverage(
            disposition="update_existing",
            existing_post_id=parent.post_id,
            similarity=1.0,
            rationale="a localisation is the same page in another locale",
        )
        artifact.editorial["finished_at"] = utcnow().isoformat()
        artifact.meta_title = artifact.meta_title or artifact.title
        artifact.meta_description = artifact.meta_description or artifact.excerpt
        artifact.status = (
            "verified"
            if not gaps and parity.get("status") == "verified"
            else "incomplete"
        )
        artifact.document = deliverables.document_for(artifact)
        self.store.put_artifact(artifact)
        post.artifacts[locale] = artifact
        self._event(
            post,
            "artifact.verified",
            locale=locale,
            revision=artifact.revision,
            content_hash=artifact.content_hash,
            claims=len(artifact.claims),
            unassessed=len(gaps),
            words=artifact.word_count(),
            role=artifact.role,
            parent_hash=artifact.parent_hash,
            parity=parity.get("status", ""),
            parity_missing=(parity.get("missing") or {}),
        )
        if parity.get("status") != "verified":
            missing = parity.get("missing") or {}
            reasons = []
            if missing.get("figures"):
                reasons.append(
                    "figures the English edition states and the localisation does not: "
                    + ", ".join(
                        f"{row['value']:g}{'%' if row.get('percent') else ''}"
                        for row in missing["figures"][:6]
                    )
                )
            if missing.get("claims"):
                reasons.append(
                    f"{len(missing['claims'])} English claim(s) with no counterpart"
                )
            if missing.get("sections") or missing.get("paragraphs"):
                reasons.append(
                    f"{missing.get('sections', 0)} section(s) and "
                    f"{missing.get('paragraphs', 0)} paragraph(s) were dropped"
                )
            if (
                missing.get("extra_sections")
                or missing.get("extra_paragraphs")
                or missing.get("extra_claims")
            ):
                reasons.append(
                    "the localisation carries material the English edition does not: "
                    f"{missing.get('extra_sections', 0)} section(s), "
                    f"{missing.get('extra_paragraphs', 0)} paragraph(s), "
                    f"{missing.get('extra_claims', 0)} claim(s)"
                )
            artifact.status = "held"
            artifact.editorial["hold"] = {
                "reason": "parity incomplete",
                "issues": reasons,
            }
            self.store.put_artifact(artifact)
            post.artifacts[locale] = artifact
            self._record_evidence(post)
            raise Hold(
                f"{locale} localisation is not in parity with {parent.content_hash}: "
                + ("; ".join(reasons) or "the parity check did not pass")
            )
        if verifier.unsupported(artifact):
            artifact, issues, omission_failure = self._final_omission_pass(
                post,
                artifact,
                context=post.brief.evidence.context,
                voice=self._voice(post),
                attempt=0,
                issues=issues,
            )
            if omission_failure or issues:
                base_reason = f"{len(issues)} unproved fact(s) in the localisation"
                reason = (
                    f"{omission_failure}; {base_reason}"
                    if omission_failure and issues
                    else (omission_failure or base_reason)
                )
                reasons = [str(issue)[:300] for issue in issues] or (
                    [omission_failure] if omission_failure else []
                )
                artifact.status = "held"
                artifact.editorial["hold"] = {
                    "reason": reason,
                    "issues": reasons,
                    "unsupported": [
                        {
                            "text": claim.text[:300],
                            "source_id": claim.source_id,
                            "note": claim.note,
                        }
                        for claim in verifier.unsupported(artifact)
                    ],
                }
                self.store.put_artifact(artifact)
                post.artifacts[locale] = artifact
                self._record_evidence(post)
                raise Hold(f"{locale} has {reason}")
            gaps = verifier.gaps(artifact)
            artifact.content_hash = artifact.fingerprint()
            artifact.evidence = self._artifact_evidence(artifact)
            artifact.status = "verified" if not gaps else "incomplete"
            if (
                isinstance(artifact.document, dict)
                and artifact.document.get("kind") == "translation"
                and isinstance(artifact.document.get("document"), dict)
                and isinstance(
                    artifact.document["document"].get("sections"), list
                )
            ):
                artifact.document = {
                    "sections": artifact.document["document"]["sections"]
                }
            artifact.document = deliverables.document_for(artifact)
            self.store.put_artifact(artifact)
            post.artifacts[locale] = artifact
            self._event(
                post,
                "artifact.verified",
                locale=locale,
                revision=artifact.revision,
                content_hash=artifact.content_hash,
                claims=len(artifact.claims),
                unassessed=len(gaps),
                words=artifact.word_count(),
                role=artifact.role,
                parent_hash=artifact.parent_hash,
                parity=parity.get("status", ""),
                parity_missing=(parity.get("missing") or {}),
            )
        return self._settle(post)

    def _final_omission_pass(
        self,
        post: Post,
        artifact: Artifact,
        *,
        context: str,
        voice: Voice,
        attempt: int,
        issues: list[str],
    ) -> tuple[Artifact, list[str], str | None]:
        """One last chance to publish: remove the sentences that failed.

        A correction round is allowed to rewrite, and a rewrite can introduce
        new unproved statements. Once the declared rounds are exhausted, one
        omission-only pass cuts the offending sentences deterministically when
        they map to whole body sentences, or asks the writer for an exact
        deletion when they do not. The guard permits only claims that were
        already accepted before the pass, re-verifies the result, and keeps the
        existing word floor. Anything else still holds.
        """
        pending = [
            claim
            for claim in artifact.claims
            if claim.support == "unsupported" and claim.verdict != "removed"
        ]
        if not pending:
            return artifact, issues, None
        allowed = {
            verifier.claim_identity(claim)
            for claim in artifact.claims
            if claim.verdict != "removed" and claim.support != "unsupported"
        }
        unsupported_keys = {verifier.claim_identity(claim) for claim in pending}
        prior = artifact.model_copy(deep=True)
        deterministic = True
        removed_sentences = verifier.remove_claim_sentences(artifact, pending)
        if removed_sentences is None:
            deterministic = False
            sentences = [claim.text for claim in pending]
            omission_issue = (
                "OMISSION ONLY: return the same article with exactly these "
                "sentences removed, no other change, and no new claims: "
                + " | ".join(sentences[:20])
            )
            write_kwargs = {
                "brief": post.brief,
                "voice": voice,
                "locale": artifact.locale,
                "sources": artifact.sources,
                "previous": artifact,
                "issues": [omission_issue],
                "omit_sentences": sentences,
            }
            try:
                artifact = self.writer.write(**write_kwargs)
            except TypeError as exc:
                if "omit_sentences" not in str(exc):
                    raise
                write_kwargs.pop("omit_sentences")
                artifact = self.writer.write(**write_kwargs)
            active_keys = {
                verifier.claim_identity(claim)
                for claim in artifact.claims
                if claim.verdict != "removed"
            }
            removed_claims = [
                claim
                for claim in pending
                if verifier.claim_identity(claim) not in active_keys
            ]
            removed_sentences = [claim.text for claim in removed_claims]
        else:
            removed_claims = list(pending)
        self._event(
            post,
            "correction.omitted",
            locale=artifact.locale,
            removed=len(removed_claims),
            sentences=[sentence[:120] for sentence in removed_sentences],
        )
        active = [
            claim for claim in artifact.claims if claim.verdict != "removed"
        ]
        new_claims = [
            claim
            for claim in active
            if verifier.claim_identity(claim) not in allowed
            and verifier.claim_identity(claim) not in unsupported_keys
        ]
        left_unproved = [
            claim
            for claim in active
            if verifier.claim_identity(claim) not in allowed
            and verifier.claim_identity(claim) in unsupported_keys
        ]
        if new_claims or left_unproved:
            parts = []
            if new_claims:
                parts.append(
                    "omission pass introduced a new claim: "
                    + "; ".join(claim.text[:120] for claim in new_claims)
                )
            if left_unproved:
                parts.append(
                    "omission pass left an unproved claim in place: "
                    + "; ".join(claim.text[:120] for claim in left_unproved)
                )
            failure = "; ".join(parts)
            if not deterministic:
                # The writer's rejected rewrite is not the draft to keep.
                artifact = prior
            return artifact, issues, failure
        artifact.post_id = post.id
        artifact.revision += 1
        artifact.id = f"art_{post.id}_{artifact.locale}_r{artifact.revision}"
        artifact.status = "draft"
        artifact.content_hash = ""
        self.store.put_artifact(artifact)
        post.artifacts[artifact.locale] = artifact
        rechecked = self._verify_and_judge(
            post, artifact, context=context, round=attempt + 1
        )
        self._event(
            post,
            "verification.pass",
            locale=artifact.locale,
            round=attempt + 1,
            issues=len(rechecked),
            unsupported=[
                claim.text[:120] for claim in verifier.unsupported(artifact)
            ],
        )
        mode = deliverable_mode(artifact.deliverable or post.brief.artifact_kind)
        floor = int(post.brief.policy.min_words * 0.6)
        if mode.word_floor and artifact.word_count() < floor:
            return (
                artifact,
                rechecked,
                f"omission pass left the draft at {artifact.word_count()} words, "
                f"below the {post.brief.policy.min_words} requested word floor",
            )
        return artifact, rechecked, None

    def _verify_loop(self, post: Post, artifact: Artifact, voice: Voice) -> Artifact:
        import re

        from .providers import figures as figure_values

        max_alternates = 3
        max_excerpt = 240
        stopwords = frozenset(
            {
                "the", "and", "for", "with", "from", "that", "this", "these",
                "those", "are", "was", "were", "has", "have", "had", "been",
                "being", "its", "their", "they", "them", "there", "here",
                "into", "onto", "over", "under", "about", "after", "before",
                "during", "between", "through", "while", "when", "where",
                "which", "who", "whom", "what", "why", "how", "than", "then",
                "also", "more", "most", "less", "least", "some", "any", "all",
                "each", "every", "not", "but", "or", "nor", "per", "percent",
                "percentage", "said", "says", "according", "reported", "reports",
                "report", "el", "la", "los", "las", "un", "una", "unos", "unas",
                "de", "del", "al", "y", "o", "en", "por", "para", "con", "sin",
                "que", "se", "su", "sus", "es", "son", "fue", "fueron", "como",
                "mas", "más", "entre", "sobre", "durante", "segun", "según",
                "ciento", "dijo", "le", "les", "des", "du", "et", "ou", "dans",
                "sur", "avec", "sans", "qui", "est", "sont", "une", "un", "au",
                "aux", "ce", "cette", "ces", "par", "selon", "pourcent", "cent",
            }
        )
        token_pattern = re.compile(r"[^\W_]+", re.UNICODE)
        sentence_break = re.compile(r"(?<=[.!?])(?:\s+|\n+)|(?:\n+)")
        analysis_cache: dict[str, tuple[set[float], set[str]]] = {}

        def meaningful_terms(text: str) -> set[str]:
            terms: set[str] = set()
            for token in token_pattern.findall((text or "").casefold()):
                if len(token) < 3 or any(char.isdigit() for char in token):
                    continue
                if token in stopwords:
                    continue
                terms.add(token)
            return terms

        def analysis(source: Source) -> tuple[set[float], set[str]]:
            if source.id not in analysis_cache:
                text = source.text or ""
                analysis_cache[source.id] = (
                    figure_values.values(text, years=True) if text else set(),
                    meaningful_terms(text),
                )
            return analysis_cache[source.id]

        def sentence_spans(text: str) -> list[tuple[int, int]]:
            spans: list[tuple[int, int]] = []
            cursor = 0
            for match in sentence_break.finditer(text):
                left, right = cursor, match.start()
                while left < right and text[left].isspace():
                    left += 1
                while right > left and text[right - 1].isspace():
                    right -= 1
                if right > left:
                    spans.append((left, right))
                cursor = match.end()
            left, right = cursor, len(text)
            while left < right and text[left].isspace():
                left += 1
            while right > left and text[right - 1].isspace():
                right -= 1
            if right > left:
                spans.append((left, right))
            return spans

        def best_excerpt(
            text: str, wanted_figures: set[float], wanted_terms: set[str]
        ) -> str:
            if not text:
                return ""

            def score(piece: str) -> tuple[int, int]:
                values = {
                    value for value, _ in figure_values.figures(piece, years=True)
                }
                figure_hits = (
                    len(values & wanted_figures) if wanted_figures else 0
                )
                term_hits = (
                    len(meaningful_terms(piece) & wanted_terms)
                    if wanted_terms
                    else 0
                )
                return figure_hits, term_hits

            def valid(figure_hits: int, term_hits: int) -> bool:
                if wanted_figures and not figure_hits:
                    return False
                if wanted_terms and not term_hits:
                    return False
                return True

            def window(start: int, end: int) -> str:
                masked = figure_values._without_identifiers(text)
                figure_spans: list[tuple[int, int]] = []
                if wanted_figures:
                    for match in figure_values.NUMBER.finditer(masked):
                        raw = match.group(0)
                        if not raw.strip():
                            continue
                        values = {
                            value
                            for value, _ in figure_values.figures(raw, years=True)
                        }
                        if not values & wanted_figures:
                            continue
                        left, right = match.start(), match.end()
                        while left < right and text[left].isspace():
                            left += 1
                        while right > left and text[right - 1].isspace():
                            right -= 1
                        if left >= start and right <= end and right > left:
                            figure_spans.append((left, right))
                term_spans: list[tuple[int, int]] = []
                if wanted_terms:
                    for match in token_pattern.finditer(text):
                        if match.start() < start or match.end() > end:
                            continue
                        if match.group(0).casefold() in wanted_terms:
                            term_spans.append((match.start(), match.end()))

                piece = text[start:end].strip()
                if end - start <= max_excerpt:
                    figure_hits, term_hits = score(piece)
                    if valid(figure_hits, term_hits):
                        return piece

                starts = {start, max(start, end - max_excerpt)}
                for fig_start, _fig_end in figure_spans:
                    starts.add(max(start, min(fig_start - 20, end - max_excerpt)))
                    starts.add(max(start, min(fig_start, end - max_excerpt)))
                for term_start, _term_end in term_spans:
                    starts.add(max(start, min(term_start - 40, end - max_excerpt)))
                    starts.add(max(start, min(term_start, end - max_excerpt)))
                for fig_start, fig_end in figure_spans:
                    for term_start, term_end in term_spans:
                        low = min(fig_start, term_start)
                        high = max(fig_end, term_end)
                        if high - low <= max_excerpt:
                            starts.add(
                                max(start, min(low - 5, end - max_excerpt))
                            )
                            starts.add(
                                max(
                                    start,
                                    min(
                                        high - max_excerpt + 5,
                                        end - max_excerpt,
                                    ),
                                )
                            )

                best: tuple[tuple[int, int, int], str] | None = None
                for raw_start in starts:
                    left = max(start, min(raw_start, max(start, end - max_excerpt)))
                    right = min(end, left + max_excerpt)
                    candidate = text[left:right].strip()
                    if not candidate:
                        continue
                    figure_hits, term_hits = score(candidate)
                    if not valid(figure_hits, term_hits):
                        continue
                    key = (figure_hits, term_hits, -len(candidate))
                    if best is None or key > best[0]:
                        best = (key, candidate)
                return best[1] if best is not None else ""

            spans = sentence_spans(text)
            best_span: tuple[tuple[int, int, int], int, int] | None = None
            for start_index in range(len(spans)):
                for width in (1, 2, 3):
                    end_index = start_index + width - 1
                    if end_index >= len(spans):
                        break
                    left, right = spans[start_index][0], spans[end_index][1]
                    if right - left > max_excerpt * 2:
                        break
                    figure_hits, term_hits = score(text[left:right])
                    if not valid(figure_hits, term_hits):
                        continue
                    key = (figure_hits, term_hits, -(right - left))
                    if best_span is None or key > best_span[0]:
                        best_span = (key, left, right)
            if best_span is not None:
                excerpt = window(best_span[1], best_span[2])
                if excerpt:
                    return excerpt
            return window(0, len(text))

        def hint_for(claim) -> str:
            cited = next(
                (source for source in artifact.sources if source.id == claim.source_id),
                None,
            )
            cited_text = cited.text if cited is not None else ""
            cited_values = (
                figure_values.values(cited_text, years=True) if cited_text else set()
            )
            missing: list[tuple[float, bool]] = []
            seen_missing: set[float] = set()
            for value, percent in figure_values.figures(claim.text, years=True):
                if value in cited_values or value in seen_missing:
                    continue
                seen_missing.add(value)
                missing.append((value, percent))
            missing_values = {value for value, _percent in missing}
            claim_terms = meaningful_terms(claim.text)

            ranked: list[
                tuple[
                    tuple[int, int, int, int],
                    Source,
                    set[float],
                    set[str],
                ]
            ] = []
            for index, source in enumerate(artifact.sources):
                if source.id == claim.source_id or not source.text:
                    continue
                values, terms = analysis(source)
                if missing_values:
                    matched_figures = missing_values & values
                    if not matched_figures:
                        continue
                    overlap = claim_terms & terms
                    if claim_terms and not overlap:
                        continue
                else:
                    overlap = claim_terms & terms
                    if not overlap or len(overlap) < min(2, len(claim_terms)):
                        continue
                    matched_figures = set()
                rank = (
                    1
                    if missing_values and matched_figures >= missing_values
                    else 0,
                    len(matched_figures),
                    len(overlap),
                    -index,
                )
                ranked.append((rank, source, matched_figures, overlap))
            ranked.sort(key=lambda row: row[0], reverse=True)
            alternates: list[tuple[str, str]] = []
            for _rank, source, matched_figures, overlap in ranked:
                if len(alternates) >= max_alternates:
                    break
                excerpt = best_excerpt(source.text, matched_figures, overlap)
                if excerpt:
                    alternates.append((source.id, excerpt))

            parts = [
                "Verify the whole claim against one cited source or omit it; "
                "preserve unaffected passages and avoid new facts.",
                "Every claim must carry a quote copied verbatim from its cited "
                "source, at least 24 characters, in the source's language.",
            ]
            if missing:
                shown = ", ".join(
                    f"{value:g}{'%' if percent else ''}"
                    for value, percent in missing[:6]
                )
                parts.append(f"Missing figures: {shown}.")
            if alternates:
                rendered = "; ".join(
                    f'{source_id}: "{excerpt}"'
                    for source_id, excerpt in alternates
                )
                parts.append(
                    "Candidate source(s) containing the missing evidence (not "
                    "reassigned; cite one only if it supports the whole claim): "
                    + rendered
                )
            return " ".join(parts)

        def correction_issues(
            current_artifact: Artifact, current_issues: list[str]
        ) -> list[str]:
            try:
                analysis_cache.clear()
                pending = list(verifier.unsupported(current_artifact))
                augmented: list[str] = []
                for issue in current_issues:
                    hint = ""
                    for index, claim in enumerate(pending):
                        if issue.startswith(f"{claim.text[:120]!r}:"):
                            hint = hint_for(claim)
                            pending.pop(index)
                            break
                    augmented.append(f"{issue} {hint}".strip())
                for claim in pending:
                    augmented.append(
                        (
                            f"{claim.text[:120]!r}: {claim.note} "
                            f"({claim.source_id}) {hint_for(claim)}"
                        ).strip()
                    )
                return augmented
            except Exception:
                return list(current_issues)

        rounds = max(0, post.brief.policy.fact_check_rounds)
        context = post.brief.evidence.context
        issues = self._verify_and_judge(
            post, artifact, context=context, round=0
        )
        self._event(
            post,
            "verification.pass",
            locale=artifact.locale,
            round=0,
            issues=len(issues),
            unsupported=[claim.text[:120] for claim in verifier.unsupported(artifact)],
        )
        attempt = 0
        while issues and attempt < rounds:
            attempt += 1
            with self._llm_events(
                post, stage="correction", locale=artifact.locale
            ):
                artifact = self.writer.write(
                    brief=post.brief,
                    voice=voice,
                    locale=artifact.locale,
                    sources=artifact.sources,
                    previous=artifact,
                    issues=correction_issues(artifact, issues),
                )
            artifact.post_id = post.id
            artifact.revision += 1
            artifact.id = f"art_{post.id}_{artifact.locale}_r{artifact.revision}"
            artifact.deliverable = post.brief.artifact_kind
            # Each rewrite is stored before the next paid round, so a kill
            # during a correction does not throw the correction away.
            artifact.status = "draft"
            artifact.content_hash = ""
            self.store.put_artifact(artifact)
            post.artifacts[artifact.locale] = artifact
            issues = self._verify_and_judge(
                post, artifact, context=context, round=attempt
            )
            self._event(
                post,
                "verification.pass",
                locale=artifact.locale,
                round=attempt,
                issues=len(issues),
                unsupported=[claim.text[:120] for claim in verifier.unsupported(artifact)],
            )
        if issues:
            artifact, issues, omission_failure = self._final_omission_pass(
                post,
                artifact,
                context=context,
                voice=voice,
                attempt=attempt,
                issues=issues,
            )
            if not omission_failure and not issues:
                return artifact
            # The draft is kept before the post is held. A hold is an editorial
            # outcome, and the only way to review one is to read what was refused
            # — otherwise "held" is a word and the reason for the decision
            # disappears with the process.
            base_reason = (
                f"{len(issues)} unproved fact(s) after {attempt} correction round(s)"
            )
            reason = (
                f"{omission_failure}; {base_reason}"
                if omission_failure and issues
                else (omission_failure or base_reason)
            )
            artifact.status = "held"
            artifact.editorial["hold"] = {
                "reason": reason,
                "issues": [str(issue)[:300] for issue in issues]
                or ([omission_failure] if omission_failure else []),
                "unsupported": [
                    {"text": claim.text[:300], "source_id": claim.source_id,
                     "note": claim.note}
                    for claim in verifier.unsupported(artifact)
                ],
            }
            artifact.post_id = post.id
            self.store.put_artifact(artifact)
            post.artifacts[artifact.locale] = artifact
            self._record_evidence(post)
            raise Hold(f"{artifact.locale} has {reason}")
        return artifact

    # -- the four results -------------------------------------------------
    def _artifact_evidence(self, artifact: Artifact) -> dict[str, Any]:
        """What the checks established about one artifact."""
        counts = {"supported": 0, "unassessed": 0, "unsupported": 0}
        for claim in artifact.claims:
            if claim.verdict == "removed":
                continue
            if claim.support in counts:
                counts[claim.support] += 1
        gaps = verifier.gaps(artifact)
        if counts["unsupported"]:
            status = "unsupported"
        elif counts["unassessed"]:
            status = "partial"
        elif counts["supported"]:
            status = "supported"
        else:
            status = "none"
        evidence: dict[str, Any] = {
            "status": status,
            **counts,
            "needs_input": gaps[:20],
        }
        # A guide's references and a localisation's parity are evidence checks
        # with their own record. They travel with the counts rather than instead
        # of them: neither replaces the claim check, and neither is a promise.
        if artifact.editorial.get("guide"):
            evidence["guide"] = dict(artifact.editorial["guide"])
        parity = artifact.editorial.get("parity")
        if parity:
            evidence["parity"] = dict(parity)
            for row in (parity.get("missing") or {}).get("figures") or []:
                evidence["needs_input"].append(
                    {
                        "locale": artifact.locale,
                        "assertion": f"{row['value']:g}{'%' if row.get('percent') else ''}",
                        "why": "the English artifact states this figure; the localisation does not",
                        "check": "parity",
                    }
                )
            for index in (parity.get("missing") or {}).get("claims") or []:
                evidence["needs_input"].append(
                    {
                        "locale": artifact.locale,
                        "assertion": f"claim {index}",
                        "why": "the English artifact carries this claim; the localisation does not",
                        "check": "parity",
                    }
                )
        return evidence

    def _record_evidence(self, post: Post) -> None:
        """What the checks established, kept apart from what the destination did.

        An ``unassessed`` assertion is not a failure and not a proof: it is a gap
        the caller can read. Recording it here is what stops an incomplete result
        from being described as verified.
        """
        counts = {"supported": 0, "unassessed": 0, "unsupported": 0, "removed": 0}
        needs: list[dict[str, Any]] = []
        advisory: list[dict[str, Any]] = []
        for artifact in post.artifacts.values():
            evidence = artifact.evidence or self._artifact_evidence(artifact)
            for name in ("supported", "unassessed", "unsupported"):
                counts[name] += int(evidence.get(name) or 0)
            needs.extend(evidence.get("needs_input") or [])
            advisory.extend(artifact.evidence.get("advisory") or [])
            advisory.extend(artifact.editorial.get("advisory") or [])
        if not any(counts.values()):
            status = "none"
        elif counts["unsupported"]:
            status = "unsupported"
        elif counts["unassessed"]:
            status = "partial"
        else:
            status = "supported"
        post.evidence = {
            "status": status,
            "supported": counts["supported"],
            "unassessed": counts["unassessed"],
            "unsupported": counts["unsupported"],
            "needs_input": needs[:50],
            "advisory": advisory[:50],
            "locales": {
                locale: dict(artifact.evidence)
                for locale, artifact in sorted(post.artifacts.items())
            },
        }

    def _outcome(self, post: Post) -> str:
        evidence = post.evidence or {}
        if evidence.get("status") == "partial":
            return "completed_with_gaps"
        if not post.artifacts:
            return "needs_input"
        return "completed"

    def _delivery_state(self, post: Post) -> dict[str, Any]:
        delivered = []
        missing = []
        receipts = []
        for locale in post.brief.locales:
            artifact = post.artifacts.get(locale)
            receipt = None
            if artifact is not None:
                receipt = self.store.receipt_for(post.id, locale, artifact.content_hash)
            if receipt is not None:
                delivered.append(locale)
                receipts.append(
                    {
                        "locale": locale,
                        "content_hash": receipt.revision,
                        "url": receipt.url,
                        "external_id": receipt.external_id,
                        "verified": receipt.verified,
                    }
                )
            else:
                missing.append(locale)
        if not missing:
            state_name = "delivered"
        elif delivered:
            state_name = "partial"
        else:
            state_name = "pending"
        return {
            "state": state_name,
            "locales": {locale: "delivered" for locale in delivered}
            | {locale: "missing" for locale in missing},
            "receipts": receipts,
        }

    def _hold(
        self,
        post: Post,
        reason: str,
        *,
        refusal: Verdict | dict[str, Any] | None = None,
        stage: str = "",
    ) -> Post:
        post.error = reason[:2000]
        if refusal is not None:
            # The typed reason travels in the post, not just in its prose, so the
            # caller can tell a standing problem from a research gap. The prose
            # stays as the human-readable summary.
            payload = (
                refusal.model_dump() if isinstance(refusal, Verdict) else dict(refusal)
            )
            post.refusal = {**payload, "stage": stage}
        self._record_evidence(post)
        post.outcome = "held" if post.artifacts else "needs_input"
        self.store.update_post(post)
        self._move(post, PostState.HELD)
        post.error = reason[:2000]
        self.store.update_post(post)
        self._event(post, "held", reason=reason[:2000], refusal=post.refusal or {})
        return post

    def _fail(self, post: Post, reason: str) -> Post:
        post.error = reason[:2000]
        post.outcome = "failed"
        if state.can(post.state, PostState.FAILED):
            self._move(post, PostState.FAILED)
        else:
            post.state = PostState.FAILED
            post.updated_at = utcnow()
            self.store.update_post(post)
        self._event(post, "failed", reason=reason[:2000])
        return post

    # -- explicit actions ------------------------------------------------
    def _approval_gate(self, post: Post) -> None:
        """An owner-approval post publishes only against a recorded approval.

        The approval names the exact artifacts it approved. A post revised after
        approval is a different piece, and publishing it on the old consent — or
        with no consent at all — is the bypass the audit reproduced.
        """
        if post.brief.policy.approval != "owner":
            return
        approval = post.approval or {}
        if not approval.get("approved_at"):
            raise state.TransitionError(
                f"post {post.id} requires owner approval before it can publish"
            )
        hashes = approval.get("hashes") or {}
        for locale in post.brief.locales:
            artifact = post.artifacts.get(locale)
            if artifact is None:
                continue
            if hashes.get(locale) != artifact.content_hash:
                raise state.TransitionError(
                    f"the {locale} artifact changed after approval; approve the new hash"
                )

    def approve(self, post_id: str, *, approved_by: str, reference: str = "") -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if post.state != PostState.AWAITING_APPROVAL:
            raise state.TransitionError(
                f"post {post_id} is {post.state.value}, not awaiting_approval"
            )
        issues = self._retention_issues(self._retained_sources(post))
        if issues:
            return self._hold_for_retention(post, issues, stage="approval")
        post.approval = {
            "approved_by": approved_by,
            "reference": reference,
            "hashes": {
                locale: artifact.content_hash
                for locale, artifact in post.artifacts.items()
                if artifact.content_hash
            },
            "approved_at": utcnow().isoformat(),
        }
        post.updated_at = utcnow()
        self.store.update_post(post)
        self._event(post, "approved", approved_by=approved_by, reference=reference)
        if post.brief.policy.publish:
            return self.publish(post_id)
        post.delivery = {"state": "not_requested"}
        self.store.update_post(post)
        self._move(post, PostState.READY)
        return post

    def publish(self, post_id: str) -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        allowed = {
            PostState.READY,
            PostState.VERIFYING,
            PostState.PUBLISHING,
            # An owner-approval post is publishable only once its approval is
            # recorded; `_approval_gate` is what decides that, so the state list
            # does not have to be a second opinion on consent.
            PostState.AWAITING_APPROVAL,
        }
        # A revision of an article that is already live can be applied again: the
        # first pass may have shipped and still need a correction, and the update
        # path replaces the post rather than creating a second one. A *new* post
        # is never re-published this way, because that would duplicate it.
        if post.brief.target.mode == "update":
            allowed.add(PostState.PUBLISHED)
        if post.state not in allowed:
            raise state.TransitionError(f"post {post_id} is {post.state.value}, not ready to publish")
        if not post.artifacts:
            raise state.TransitionError(f"post {post_id} has no verified artifact")
        # The authorisation the creating caller held is used where it belongs:
        # when the *request itself* asks to publish. An explicit publish call is
        # authorised by the caller making it, which the service checks.
        self._approval_gate(post)
        # A new destination write is allowed only while every source whose text
        # backs the post still proves itself in the Store. Already-receipted
        # locales are not new effects, and their receipts are deliberately kept.
        pending_locales = [
            locale
            for locale in post.brief.locales
            if post.artifacts.get(locale) is not None
            and self.store.receipt_for(
                post.id, locale, post.artifacts[locale].content_hash
            )
            is None
        ]
        if pending_locales:
            issues = self._retention_issues(self._retained_sources(post))
            if issues:
                return self._hold_for_retention(post, issues, stage="publish")
        if post.state != PostState.PUBLISHING:
            self._move(post, PostState.PUBLISHING)
        adapter = self.adapters.get(post.brief.destination.adapter)
        try:
            for locale in post.brief.locales:
                artifact = post.artifacts.get(locale)
                if artifact is None:
                    raise state.TransitionError(
                        f"post {post_id} has no artifact for {locale}"
                    )
                # Delivery is idempotent per locale and content hash. A locale
                # that already landed at exactly this revision is not handed to
                # the destination again; that is how a retry published the
                # English edition twice.
                already = self.store.receipt_for(post.id, locale, artifact.content_hash)
                if already is not None:
                    self._event(
                        post,
                        "published.already",
                        locale=locale,
                        revision=already.revision,
                        url=already.url,
                    )
                    continue
                result = adapter.publish(
                    post=post, artifact=artifact, destination=post.brief.destination
                )
                # The receipt is the destination's statement that it stored this
                # artifact. A receipt at another revision is an error, not a
                # warning: the thing a reader would see is not the thing that was
                # reviewed.
                if not result.verified or result.revision != artifact.content_hash:
                    raise AdapterError(
                        f"{result.adapter} stored {result.revision or 'no revision'!r} "
                        f"for {locale}, not {artifact.content_hash!r}"
                    )
                self.store.add_receipt(result)
                post.receipts.append(result)
                artifact.status = "published"
                self.store.put_artifact(artifact)
                self._event(
                    post,
                    "published",
                    locale=locale,
                    adapter=result.adapter,
                    url=result.url,
                    external_id=result.external_id,
                    verified=result.verified,
                    revision=result.revision,
                )
        except AdapterError as exc:
            post.delivery = self._delivery_state(post)
            return self._fail(post, str(exc))
        except Exception as exc:  # noqa: BLE001
            post.delivery = self._delivery_state(post)
            return self._fail(post, f"publish failed: {type(exc).__name__}: {exc}")
        post.delivery = self._delivery_state(post)
        self.store.update_post(post)
        self._move(post, PostState.PUBLISHED)
        self._callback(post)
        return self.store.get_post(post.id) or post

    def cancel(self, post_id: str, reason: str = "") -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if post.state.terminal:
            return post
        post.outcome = "cancelled"
        self._move(post, PostState.CANCELLED)
        self._event(post, "cancelled", reason=reason)
        return post

    def retry(self, post_id: str, reason: str = "") -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if post.state not in {PostState.FAILED, PostState.HELD}:
            raise state.TransitionError(
                f"only failed or held posts can be retried, not {post.state.value}"
            )
        if (post.refusal or {}).get("terminal") is True:
            raise state.TransitionError(
                "this commission decision is terminal and cannot be retried"
            )
        post.state = PostState.QUEUED
        post.error = ""
        post.outcome = ""
        post.delivery = {"state": "not_requested"}
        post.updated_at = utcnow()
        self.store.update_post(post)
        job = self.store.job_for_post(post.id)
        job_id = str(job["id"]) if job else f"job_{uuid.uuid4().hex[:12]}"
        self.store.enqueue(job_id, post.id)
        self._event(post, "requeued", reason=reason)
        return post

    def _callback(self, post: Post) -> None:
        url = post.brief.callback_url
        if not url:
            return
        try:
            httpx.post(
                url,
                json={"event": "post.published", "post": post.model_dump(mode="json")},
                timeout=self.settings.callback_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            self._event(post, "callback.failed", url=url, error=str(exc))
