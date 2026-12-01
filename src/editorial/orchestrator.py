"""The pipeline: research → plan → draft → verify → package → approve → publish."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from . import social as social_artifacts
from . import state
from .adapters import AdapterError, Registry
from .config import Settings
from .models import Artifact, Brief, Coverage, Plan, Post, PostState, Topic, Verdict, slugify, utcnow
from .providers import candidates as candidate_feed
from .providers import images as image_provider
from .providers import research as research_provider
from .providers import verify as verifier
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
        on_event: Callable[[str, str, dict[str, Any]], None] | None = None,
    ):
        self.store = store
        self.settings = settings
        self.writer = writer
        self.adapters = adapters
        self.candidate_source = candidate_source or candidate_feed.NoCandidates()
        self.discovery = discovery
        self.on_event = on_event

    # -- helpers ---------------------------------------------------------
    def _event(self, post: Post, event_type: str, **data: Any) -> None:
        self.store.add_event(post.id, event_type, data)
        if self.on_event:
            self.on_event(post.id, event_type, data)

    def _move(self, post: Post, target: PostState) -> Post:
        state.check(post.state, target)
        post.state = target
        post.updated_at = utcnow()
        self.store.update_post(post)
        self._event(post, f"state.{target.value}")
        return post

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
        if chosen.evidence.source_urls and not post.brief.evidence.source_urls:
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

    # -- pipeline --------------------------------------------------------
    def run(self, post_id: str) -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if post.state.terminal:
            return post
        started = time.monotonic()
        budget = post.brief.policy.total_deadline_seconds(len(post.brief.locales))
        deadline = started + budget

        def guard() -> None:
            if time.monotonic() > deadline:
                raise Timeout(
                    f"the editorial deadline of {budget}s was exceeded"
                )

        try:
            if post.brief.format == "social":
                return self._run_social(post)

            # Plan and commission before spending anything on research.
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

            plan = self._commission(post, voice)
            guard()

            self._move(post, PostState.RESEARCHING)
            sources, errors = research_provider.gather(post.brief, discovery=self.discovery)
            self._event(
                post,
                "research.done",
                sources=[{"id": s.id, "url": s.url, "title": s.title} for s in sources],
                errors=errors,
            )
            if len(sources) < max(1, post.brief.evidence.min_sources):
                raise Hold(
                    f"only {len(sources)} readable source(s); "
                    f"the brief requires {post.brief.evidence.min_sources}"
                )
            # The text each source was read as, kept so this post's verification
            # can be repeated after it publishes. Without it the audit trail ended
            # at the receipt and re-checking a live article reported every claim
            # as unverified, because the text was never stored.
            self.store.put_sources(sources)
            guard()

            self._move(post, PostState.DRAFTING)
            for locale in post.brief.locales:
                guard()
                if post.state != PostState.DRAFTING:
                    self._move(post, PostState.DRAFTING)
                artifact = self.writer.write(
                    brief=post.brief,
                    voice=voice,
                    locale=locale,
                    sources=sources,
                    coverage=coverage,
                    plan=plan,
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
                self._move(post, PostState.VERIFYING)
                artifact = self._verify_loop(post, artifact, voice, plan)

                # The opportunity's instruction is a spec, not a mood. A review
                # against the commission catches a piece that touches its
                # subject without delivering what it was assigned.
                #
                # This runs for every article, not only when the brief happens
                # to name an action or an audience. It used to be conditional on
                # exactly that, so a brief built without either skipped the
                # review entirely and a flat survey of quotations passed every
                # gate — which is what shipped in 2026-W49. A check that can be
                # switched off by an absent field is not a gate.
                review_gaps: list[str] = []
                if post.brief.format == "article":
                    review_gaps = self.writer.review(
                        brief=post.brief,
                        voice=voice,
                        locale=locale,
                        artifact=artifact,
                        plan=plan,
                    )
                    for link in post.brief.requirements.must_link:
                        if link not in artifact.body_markdown:
                            review_gaps.append(f"The required link {link} is missing.")
                    self._event(
                        post,
                        "artifact.review",
                        locale=locale,
                        gaps=len(review_gaps),
                        sample=review_gaps[:5],
                    )

                thin = thin_sections(artifact.body_markdown, 90)
                target_words = int(post.brief.policy.min_words * 0.9)
                under_target = artifact.word_count() < target_words
                # A brief gap is always worth a rewrite. Depth only applies to
                # a real article; a short fixture is not a thin guide.
                needs_rewrite = bool(review_gaps) or (
                    post.brief.policy.min_words >= 200 and (under_target or bool(thin))
                )
                if needs_rewrite:
                    issues = list(review_gaps)
                    if under_target:
                        issues.append(
                            f"The draft has {artifact.word_count()} words; the brief asks for "
                            f"at least {post.brief.policy.min_words}. Teach each step instead of "
                            "summarising it."
                        )
                    issues.extend(
                        f"Section « {heading} » has {words} words: develop it rather than "
                        "announcing it."
                        for heading, words in thin[:12]
                    )
                    artifact = self.writer.write(
                        brief=post.brief,
                        voice=voice,
                        locale=locale,
                        sources=artifact.sources,
                        coverage=coverage,
                        plan=plan,
                        previous=artifact,
                        issues=issues,
                    )
                    artifact.post_id = post.id
                    artifact.revision += 1
                    # The id is the primary key, so it carries the revision. A
                    # rewrite that reused `art_{post}_{locale}` collided with
                    # the artifact it was replacing and failed the run with
                    # "UNIQUE constraint failed: artifacts.id" — the first time
                    # the review gate asked for a rewrite, which is why it went
                    # unnoticed until the gate was made to always run.
                    artifact.id = f"art_{post.id}_{locale}_r{artifact.revision}"
                    artifact = self._verify_loop(post, artifact, voice, plan)
                    self._event(
                        post,
                        "artifact.depth",
                        locale=locale,
                        words=artifact.word_count(),
                        thin=len(thin),
                        review_gaps=len(review_gaps),
                    )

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

                # Pictures are chosen once, here, so every connector renders the
                # same piece. Markers in the body point at the asset list.
                body, assets = image_provider.plan_images(
                    brief=post.brief,
                    locale=locale,
                    body=artifact.body_markdown,
                    tenant=post.tenant,
                    seed=f"{post.id}:{artifact.revision}",
                    queries=artifact.editorial.get("image_queries") or {},
                )
                if body != artifact.body_markdown:
                    artifact.body_markdown = body
                artifact.assets = assets
                if assets:
                    artifact.editorial["images"] = {
                        "source": "unsplash",
                        "count": len(assets),
                        "inline": sum(1 for asset in assets if asset.get("role") == "inline"),
                    }
                    self._event(
                        post,
                        "artifact.images",
                        locale=locale,
                        count=len(assets),
                        ids=[asset.get("id") for asset in assets],
                    )

                if artifact.word_count() < int(post.brief.policy.min_words * 0.6):
                    raise Hold(
                        f"{locale} draft is {artifact.word_count()} words, below the "
                        f"{post.brief.policy.min_words} requested"
                    )

                # The editor-in-chief. Every mechanical check has passed by now:
                # the quotes are verbatim, the shape conforms, the length is met.
                # This is the only stage that can say no to a competent article
                # that is not worth publishing, and without it such an article
                # always ran. Only an article faces this: a requested metadata or
                # page change has no publication judgement to make.
                verdict = Verdict()
                if post.brief.format == "article":
                    verdict = self.writer.verdict(
                        brief=post.brief,
                        voice=voice,
                        locale=locale,
                        artifact=artifact,
                        plan=plan,
                    )
                self._event(
                    post,
                    "artifact.verdict",
                    locale=locale,
                    decision=verdict.decision,
                    reason=verdict.reason,
                    rationale=verdict.rationale[:300],
                )
                if verdict.refused:
                    # The draft is retained before it is refused, so the owner and
                    # the operator can read what was declined rather than only
                    # being told that something was.
                    artifact.status = "held"
                    artifact.editorial["refusal"] = verdict.model_dump()
                    artifact.editorial["finished_at"] = utcnow().isoformat()
                    self.store.put_artifact(artifact)
                    post.artifacts[locale] = artifact
                    raise Refused(verdict, stage=f"verdict/{locale}")

                artifact.slug = self._unique_slug(post, artifact)
                artifact.content_hash = artifact.fingerprint()
                artifact.status = "verified"
                artifact.editorial["finished_at"] = utcnow().isoformat()
                artifact.coverage = coverage
                artifact.meta_title = artifact.meta_title or artifact.title
                artifact.meta_description = artifact.meta_description or artifact.excerpt
                self.store.put_artifact(artifact)
                post.artifacts[locale] = artifact
                self._event(
                    post,
                    "artifact.verified",
                    locale=locale,
                    revision=artifact.revision,
                    content_hash=artifact.content_hash,
                    claims=len(artifact.claims),
                    words=artifact.word_count(),
                )

            if post.brief.policy.publish:
                if post.brief.policy.approval == "owner":
                    self._move(post, PostState.AWAITING_APPROVAL)
                    self._event(post, "approval.requested", policy="owner")
                else:
                    self.publish(post.id)
            else:
                self._move(post, PostState.READY)
            return self.store.get_post(post.id) or post

        except Refused as exc:
            return self._hold(post, str(exc), refusal=exc.verdict, stage=exc.stage)
        except Hold as exc:
            return self._hold(post, str(exc))
        except WriterHold as exc:
            return self._hold(post, str(exc))
        except (Timeout, WriterError, AdapterError, research_provider.ResearchError) as exc:
            return self._fail(post, str(exc))
        except Exception as exc:  # noqa: BLE001 - one bad post must not stop the worker
            return self._fail(post, f"{type(exc).__name__}: {exc}")

    def _run_social(self, post: Post) -> Post:
        """A social post carries no research and no draft: verify and hold.

        The copy arrived grounded; the service's job is to refuse it when the
        claim is unsupported, the copy drifted, or the brand has no right to
        promote the subject.
        """
        self._move(post, PostState.PLANNING)
        self._move(post, PostState.DRAFTING)
        for locale in post.brief.locales:
            if locale not in post.brief.social.copy_by_locale:
                raise Hold(f"{locale} has no commissioned copy")
            artifact = social_artifacts.build_artifact(post.brief, locale, post.id)
            issues = social_artifacts.verify(post.brief, artifact, locale)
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
        self._move(post, PostState.VERIFYING)
        self._move(post, PostState.READY)
        return self.store.get_post(post.id) or post

    def _commission(self, post: Post, voice: Voice) -> Plan | None:
        """Ask the assignment editor before any research is bought.

        Cheap refusal is the whole point of doing this first: a subject this
        site has no standing to publish is declined in one call, instead of
        after a research pass and a draft that then has to be thrown away.

        Only an article is commissioned. A metadata rewrite or an edit to an
        existing page is not a piece that runs or does not run: the owner asked
        for it, and there is no publication judgement to make about whether it
        should exist.
        """
        if post.brief.format != "article":
            return None
        plan: Plan | None = None
        for locale in post.brief.locales[:1]:
            plan, verdict = self.writer.commission(
                brief=post.brief, voice=voice, locale=locale
            )
            self._event(
                post,
                "commission.decided",
                locale=locale,
                decision=verdict.decision,
                reason=verdict.reason,
                rationale=verdict.rationale[:300],
                shape=plan.shape if plan is not None else "",
                thesis=(plan.thesis if plan is not None else "")[:300],
            )
            if verdict.refused or plan is None:
                raise Refused(verdict, stage=f"commission/{locale}")
        return plan

    def _verify_loop(self, post: Post, artifact: Artifact, voice: Voice, plan: Plan | None = None) -> Artifact:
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
                coverage=artifact.coverage,
                plan=plan,
                previous=artifact,
                issues=issues,
            )
            artifact.post_id = post.id
            artifact.revision += 1
            artifact.id = f"art_{post.id}_{artifact.locale}_r{artifact.revision}"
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
            if post.brief.policy.on_unverified == "hold":
                # The draft is kept before the post is held. A hold is an
                # editorial outcome, and the only way to review one is to read
                # what was refused — otherwise "held" is a word and the evidence
                # for the decision disappears with the process.
                artifact.status = "held"
                artifact.editorial["hold"] = {
                    "reason": f"{len(issues)} unsupported claim(s) after {attempt} correction round(s)",
                    "unsupported": [
                        {"text": claim.text[:300], "quote": claim.quote[:300],
                         "source_id": claim.source_id, "note": claim.note}
                        for claim in verifier.unsupported(artifact)
                    ],
                }
                artifact.post_id = post.id
                self.store.put_artifact(artifact)
                post.artifacts[artifact.locale] = artifact
                raise Hold(
                    f"{artifact.locale} still has {len(issues)} unsupported claim(s) "
                    f"after {attempt} correction round(s)"
                )
            removed = verifier.strip(artifact)
            remaining = verifier.verify(artifact, context=context)
            self._event(
                post,
                "verification.stripped",
                locale=artifact.locale,
                removed=[claim.text[:120] for claim in removed],
                remaining=len(remaining),
            )
            if remaining:
                raise Hold(
                    f"{artifact.locale} still has {len(remaining)} unsupported claim(s) "
                    "after stripping"
                )
        return artifact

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
        self._move(post, PostState.HELD)
        post.error = reason[:2000]
        self.store.update_post(post)
        self._event(post, "held", reason=reason[:2000], refusal=post.refusal or {})
        return post

    def _fail(self, post: Post, reason: str) -> Post:
        post.error = reason[:2000]
        if state.can(post.state, PostState.FAILED):
            self._move(post, PostState.FAILED)
        else:
            post.state = PostState.FAILED
            post.updated_at = utcnow()
            self.store.update_post(post)
        self._event(post, "failed", reason=reason[:2000])
        return post

    # -- explicit actions ------------------------------------------------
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
            "approved_at": utcnow().isoformat(),
        }
        post.updated_at = utcnow()
        self.store.update_post(post)
        self._event(post, "approved", approved_by=approved_by, reference=reference)
        post.state = PostState.READY
        self.store.update_post(post)
        return self.publish(post_id)

    def publish(self, post_id: str) -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if post.state not in {PostState.READY, PostState.VERIFYING, PostState.PUBLISHING}:
            raise state.TransitionError(f"post {post_id} is {post.state.value}, not ready to publish")
        if not post.artifacts:
            raise state.TransitionError(f"post {post_id} has no verified artifact")
        if post.state != PostState.PUBLISHING:
            self._move(post, PostState.PUBLISHING)
        adapter = self.adapters.get(post.brief.destination.adapter)
        try:
            for locale in post.brief.locales:
                artifact = post.artifacts[locale]
                result = adapter.publish(
                    post=post, artifact=artifact, destination=post.brief.destination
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
            return self._fail(post, str(exc))
        except Exception as exc:  # noqa: BLE001
            return self._fail(post, f"publish failed: {type(exc).__name__}: {exc}")
        self._move(post, PostState.PUBLISHED)
        self._callback(post)
        return self.store.get_post(post.id) or post

    def cancel(self, post_id: str, reason: str = "") -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if post.state.terminal:
            return post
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
