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

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import httpx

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
from .providers import research as research_provider
from .providers import translate as translate_provider
from .providers import verify as verifier
from .providers.evidence import EvidenceClient, EvidenceError, sources_from_manifest
from .providers.plan import decide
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


class Timeout(RuntimeError):
    pass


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
        self.on_event = on_event

    # -- helpers ---------------------------------------------------------
    def _event(self, post: Post, event_type: str, **data: Any) -> None:
        self.store.add_event(post.id, event_type, data)
        if self.on_event:
            self.on_event(post.id, event_type, data)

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

    # -- persisted stage results -----------------------------------------
    def _stored_sources(self, post: Post) -> list[Source]:
        """The sources a previous attempt read, with their text restored.

        Research is the expensive stage. A worker killed after it does not buy it
        again; the source list is part of the post and the text is content
        addressed in the store.
        """
        sources: list[Source] = []
        for source in post.sources:
            if not source.text:
                source.text = self.store.load_source_text(source)
            sources.append(source)
        return sources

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
        budget = post.brief.policy.total_deadline_seconds(len(post.brief.locales))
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
            if self._is_social(post.brief) and not self._social_to_draft(post.brief):
                return self._run_social(post)
            # A localisation is derived from its parent artifact: no research, no
            # second author, no new sources. It runs before planning because
            # there is nothing to plan and nothing to look up.
            if post.brief.kind == "translation":
                return self._run_translation(post)

            if post.state == PostState.QUEUED:
                self._move(post, PostState.PLANNING)
            if post.brief.mode == "pick":
                post.brief.topic = self._pick(post)
            guard()
            voice = self._voice(post)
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
        verifier.verify(artifact, context=post.brief.evidence.context)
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
        return self._settle(post)

    def _verify_loop(self, post: Post, artifact: Artifact, voice: Voice) -> Artifact:
        rounds = max(0, post.brief.policy.fact_check_rounds)
        context = post.brief.evidence.context
        issues = verifier.verify(artifact, context=context)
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
            artifact = self.writer.write(
                brief=post.brief,
                voice=voice,
                locale=artifact.locale,
                sources=artifact.sources,
                previous=artifact,
                issues=issues,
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
            issues = verifier.verify(artifact, context=context)
            self._event(
                post,
                "verification.pass",
                locale=artifact.locale,
                round=attempt,
                issues=len(issues),
                unsupported=[claim.text[:120] for claim in verifier.unsupported(artifact)],
            )
        if issues:
            # The draft is kept before the post is held. A hold is an editorial
            # outcome, and the only way to review one is to read what was refused
            # — otherwise "held" is a word and the reason for the decision
            # disappears with the process.
            artifact.status = "held"
            artifact.editorial["hold"] = {
                "reason": f"{len(issues)} unproved fact(s) after {attempt} correction round(s)",
                "issues": [str(issue)[:300] for issue in issues],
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
            raise Hold(
                f"{artifact.locale} has {len(issues)} unproved fact(s) after "
                f"{attempt} correction round(s)"
            )
        return artifact

    # -- the four results -------------------------------------------------
    def _artifact_evidence(self, artifact: Artifact) -> dict[str, Any]:
        """What the checks established about one artifact."""
        counts = {"supported": 0, "unassessed": 0, "unsupported": 0}
        for claim in artifact.claims:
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
        refusal: Verdict | None = None,
        stage: str = "",
    ) -> Post:
        post.error = reason[:2000]
        if refusal is not None:
            # The typed reason travels in the post, not just in its prose, so the
            # caller can tell a standing problem from a research gap. The prose
            # stays as the human-readable summary.
            post.refusal = {**refusal.model_dump(), "stage": stage}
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
