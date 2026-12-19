"""Pure commissioning bindings and validations for trusted provider runs.

Nothing here reads the Store, calls a provider or writer, writes an event or
holds a post. :class:`editorial.orchestrator.Orchestrator` owns every effect:
fetches the raw inputs, builds the reporting packet, records ``commission/1``,
retains sources, drafts once and holds for independent review. These helpers
only validate identity and shape, bind the exact target/question/source
identities, and build safe decision payloads.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .models import Artifact, Brief, Post, Source
from .providers.commission import CommissionDecision, CommissionRequest, Scope
from .providers.reporting_packet import (
    ANALYSIS_PROMPT_MAX_CHARS,
    BoundedResearchAnalysis,
    ManifestExpectation,
    ProvenanceRegistry,
    ReportingPacket,
    ReportingPacketInputs,
    bounded_analysis_problem,
    render_bounded_analysis,
)


def blank(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def validate_commission_post(
    post: Post,
) -> tuple[str, tuple[str, ...]] | None:
    """This slice commissions one original article or draft-only guide, one locale."""
    if len(post.brief.locales) != 1:
        return ("unsupported_locale_set", ("brief.locales",))
    if (
        post.brief.kind != post.brief.artifact_kind
        or post.brief.kind not in {"article", "guide"}
    ):
        return ("unsupported_deliverable", ("brief.deliverable",))
    return None


def validate_commission_inputs(
    post: Post, raw: Any
) -> tuple[str, tuple[str, ...]] | None:
    """Check provider inputs belong to this post before building a packet."""
    if not isinstance(raw, ReportingPacketInputs):
        return ("invalid_commission_inputs", ("provider",))
    expected = raw.expected
    request = raw.request
    provenance = raw.provenance
    manifest = raw.manifest
    if not isinstance(expected, ManifestExpectation):
        return ("invalid_commission_inputs", ("expected",))
    if not isinstance(request, CommissionRequest):
        return ("invalid_commission_inputs", ("request",))
    if not isinstance(provenance, ProvenanceRegistry):
        return ("invalid_commission_inputs", ("provenance",))
    if not isinstance(manifest, Mapping):
        return ("invalid_commission_inputs", ("manifest",))
    if blank(raw.assignment_id) or raw.assignment_id != post.id:
        return ("assignment_mismatch", ("assignment_id",))
    if (
        not isinstance(request.scope, Scope)
        or not isinstance(provenance.scope, Scope)
    ):
        return ("invalid_commission_inputs", ("scope",))
    if not isinstance(
        request.reader_question, str
    ) or not isinstance(request.topic_identity, str):
        return ("invalid_commission_inputs", ("request",))
    target_fields = (
        request.explicit_target_canonical_id,
        request.explicit_target_revision,
    )
    if any(not isinstance(value, str) for value in target_fields):
        return ("invalid_commission_inputs", ("request",))
    brief_target_id = (
        post.brief.target.external_id.strip()
        if post.brief.target.mode == "update"
        else ""
    )
    explicit_target_id = request.explicit_target_canonical_id.strip()
    if (
        brief_target_id
        and explicit_target_id
        and brief_target_id != explicit_target_id
    ):
        return ("target_conflict", ("target",))
    if (
        expected.tenant_id != post.tenant
        or request.scope.tenant != post.tenant
        or provenance.scope.tenant != post.tenant
        or manifest.get("tenantId") != post.tenant
    ):
        return ("cross_tenant_input", ("post.tenant",))
    if (
        expected.site_id != post.brief.destination.site_id
        or request.scope.site != post.brief.destination.site_id
        or provenance.scope.site != post.brief.destination.site_id
        or manifest.get("siteId") != post.brief.destination.site_id
    ):
        return ("scope_mismatch", ("post.destination.site_id",))
    pinned_hash = post.brief.evidence.manifest_hash
    if expected.manifest_hash != pinned_hash or manifest.get("hash") != pinned_hash:
        return ("manifest_identity_mismatch", ("manifest.hash",))
    if blank(expected.manifest_id) or manifest.get("id") != expected.manifest_id:
        return ("manifest_identity_mismatch", ("manifest.id",))
    if (
        blank(expected.purpose)
        or manifest.get("purpose") != expected.purpose
        or manifest.get("purpose") != post.brief.artifact_kind
    ):
        return ("manifest_identity_mismatch", ("manifest.purpose",))
    metadata = post.brief.metadata if isinstance(post.brief.metadata, dict) else {}
    question_pins = [
        value
        for value in (post.brief.topic.question, metadata.get("reader_question"))
        if isinstance(value, str) and value.strip()
    ]
    for pin in question_pins:
        if " ".join(pin.split()) != " ".join(request.reader_question.split()):
            return ("assignment_mismatch", ("request.reader_question",))
    topic_pin = metadata.get("topic_identity")
    if (
        isinstance(topic_pin, str)
        and topic_pin.strip()
        and topic_pin.strip() != request.topic_identity.strip()
    ):
        return ("assignment_mismatch", ("request.topic_identity",))
    if raw.analysis is not None:
        analysis_problem = bounded_analysis_problem(
            raw.analysis,
            tenant_id=post.tenant,
            site_id=post.brief.destination.site_id,
            manifest_hash=pinned_hash,
            evidence_snapshot_id=request.evidence_snapshot_id,
            companion_digest=raw.companion_digest,
        )
        if analysis_problem is not None:
            return analysis_problem
    return None


def resolve_commission_target(
    decision: CommissionDecision, request: CommissionRequest
) -> tuple[dict[str, str] | None, str | None]:
    """Resolve an update's exact canonical target against current coverage."""
    if decision.disposition == "update_existing":
        target = decision.target
        if (
            target is None
            or blank(target.canonical_id)
            or blank(target.revision)
        ):
            return None, "unresolved_target"
        coverage = request.coverage
        if coverage is None:
            return None, "unresolved_target"
        revisions = {
            item.revision
            for item in coverage.items
            if item.canonical_id == target.canonical_id
        }
        if revisions != {target.revision}:
            return None, "stale_target"
        if (
            isinstance(request.explicit_target_canonical_id, str)
            and request.explicit_target_canonical_id
            and request.explicit_target_canonical_id != target.canonical_id
        ):
            return None, "target_conflict"
        if (
            isinstance(request.explicit_target_revision, str)
            and request.explicit_target_revision
            and request.explicit_target_revision != target.revision
        ):
            return None, "target_conflict"
        return (
            {
                "canonical_id": target.canonical_id,
                "revision": target.revision,
            },
            None,
        )
    if decision.target is not None:
        return None, "invalid_decision"
    return None, None


def commission_target_conflict(
    post: Post,
    request: CommissionRequest,
    decision: CommissionDecision,
    target: dict[str, str] | None,
) -> bool:
    brief_target = post.brief.target
    explicit: list[str] = []
    if brief_target.mode == "update" and brief_target.external_id.strip():
        explicit.append(brief_target.external_id.strip())
    if (
        isinstance(request.explicit_target_canonical_id, str)
        and request.explicit_target_canonical_id.strip()
    ):
        explicit.append(request.explicit_target_canonical_id.strip())
    if len(set(explicit)) > 1:
        return True
    if target is not None and explicit and explicit[0] != target["canonical_id"]:
        return True
    if brief_target.mode == "update" and decision.disposition == "new":
        return True
    if brief_target.mode == "new" and decision.disposition == "update_existing":
        return True
    if decision.disposition == "update_existing" and target is None:
        return True
    return False


def _required_fact_statements(provenance: Any) -> dict[str, str]:
    statements: dict[str, str] = {}
    if provenance is None:
        return statements
    records = getattr(provenance, "records", None)
    if not isinstance(records, Mapping):
        return statements
    for entries in records.values():
        if isinstance(entries, (str, bytes)):
            continue
        for record in entries or ():
            fact = getattr(record, "fact", None)
            key = getattr(fact, "key", None)
            value = getattr(fact, "value", None)
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                statements.setdefault(key, " ".join(value.split()))
    return statements


def _attribution_context(
    request: CommissionRequest, provenance: Any = None
) -> str:
    required = [
        fact
        for fact in request.required_facts
        if getattr(fact, "attribution_required", False) is True
    ]
    if not required:
        return ""
    statements = _required_fact_statements(provenance)
    lines = [
        "Attribution-required facts:",
        "- State each fact below only with in-text attribution naming who reported it and whom they cited; never present it as your own assertion. Name the origin of a fact in the prose (for example, \"<origin> says\"); name the publisher only when the publisher is reporting its own account or when distinguishing competing accounts in a disclosed conflict. The publisher remains recorded in the source list. Consecutive facts from the same source within a paragraph may share one attribution at the passage start when each later fact clearly refers back to it, but name the source at least once in every paragraph that carries attributed facts and refer back only within that paragraph.",
    ]
    for fact in required:
        attribution = " ".join(str(getattr(fact, "attribution", "") or "").split())
        statement = statements.get(fact.key, "")
        if statement:
            lines.append(
                f"- fact: {statement} | attribution: {attribution}"
            )
        else:
            lines.append(
                f"- fact_key: {fact.key} | attribution: {attribution}"
            )
    return "\n".join(lines)


def commission_writer_brief(
    post: Post,
    request: CommissionRequest,
    target: dict[str, str] | None,
    analysis: BoundedResearchAnalysis | None = None,
    companion_digest: str = "",
    provenance: ProvenanceRegistry | None = None,
) -> tuple[Brief | None, str | None]:
    """Copy the brief with bounded trusted target/question context.

    Optional bounded research analysis is non-fact context only; it is rendered
    as labelled data after the trusted assignment lines and never replaces or
    promotes the selected evidence. Mandatory contrary evidence/unknowns that
    could not be preserved whole hold the draft before any writer call.
    """
    question = request.reader_question.strip()
    lines = [
        "Trusted assignment context:",
        f"- assigned_question: {question}",
        f"- topic_identity: {request.topic_identity.strip()}",
    ]
    if target is not None:
        lines.append(f"- target_id: {target['canonical_id']}")
        lines.append(f"- target_revision: {target['revision']}")
    context = "\n".join(lines)
    if len(context) > 1200:
        return None, "assignment_context_too_long"
    attribution_block = _attribution_context(request, provenance)
    if attribution_block:
        context = f"{context}\n\n{attribution_block}"
        if len(context) > 8000:
            return None, "attribution_context_too_long"
    if analysis is not None:
        analysis_problem = bounded_analysis_problem(
            analysis,
            tenant_id=post.tenant,
            site_id=post.brief.destination.site_id,
            manifest_hash=post.brief.evidence.manifest_hash,
            evidence_snapshot_id=request.evidence_snapshot_id,
            companion_digest=companion_digest,
        )
        if analysis_problem is not None:
            return None, analysis_problem[0]
        if analysis.overflow_fields:
            return None, "bounded_analysis_overflow"
        block = render_bounded_analysis(analysis)
        if len(block) > ANALYSIS_PROMPT_MAX_CHARS:
            return None, "analysis_too_long"
        context = f"{context}\n\n{block}"
        if analysis.unresolved_conflicts:
            context = (
                context
                + "\n\nUnresolved conflicts: present the competing accounts "
                "for each conflict and do not resolve them."
            )
    brief = post.brief.model_copy(deep=True)
    brief.topic.question = question
    action = brief.requirements.action.strip()
    brief.requirements.action = f"{action}\n\n{context}".strip() if action else context
    return brief, None


def render_plan_context(plan: Mapping[str, Any]) -> str:
    """Render the accepted plan as labelled data for the writer prompt.

    The plan is guidance for angle, structure, thesis and target length.
    Matched search demand inside it is audience context, never evidence.
    """
    payload = {
        "status": plan.get("status"),
        "thesis": plan.get("thesis"),
        "patterns": copy.deepcopy(list(plan.get("patterns") or [])),
        "sections": [
            {
                "purpose": section.get("purpose"),
                "reader_decision": section.get("reader_decision"),
                "finding_ids": list(section.get("finding_ids") or []),
                "keep": section.get("keep"),
                "illustrative_finding_id": section.get("illustrative_finding_id"),
                "word_budget": section.get("word_budget"),
                **(
                    {"conflicts": list(section.get("conflicts") or [])}
                    if section.get("conflicts")
                    else {}
                ),
            }
            for section in (plan.get("sections") or [])
            if isinstance(section, Mapping)
        ],
        "excluded": copy.deepcopy(list(plan.get("excluded") or [])),
        "target_words": plan.get("target_words"),
        "matched_opportunity_ids": list(
            plan.get("matched_opportunity_ids") or []
        ),
        "informing_opportunity_ids": list(
            plan.get("informing_opportunity_ids") or []
        ),
        "search_demand": copy.deepcopy(plan.get("search_demand")),
        "search_opportunities": copy.deepcopy(
            list(plan.get("matched_opportunities") or [])
        ),
    }
    return (
        "Editorial plan for this piece (write to this plan: lead with its "
        "thesis for this reader and use one illustrative case per pattern "
        "instead of every case; search-demand values are audience context, "
        "never evidence for a claim):\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )


def apply_plan_to_brief(brief: Brief, plan: Mapping[str, Any]) -> Brief:
    """Return a writer brief carrying the accepted plan in trusted context."""
    if plan.get("status") == "declined":
        return brief.model_copy(deep=True)
    updated = brief.model_copy(deep=True)
    block = render_plan_context(plan)
    action = updated.requirements.action.strip()
    updated.requirements.action = f"{action}\n\n{block}".strip() if action else block
    return updated


def commission_record(
    packet: ReportingPacket,
    decision: CommissionDecision,
    target: dict[str, str] | None,
) -> dict[str, Any]:
    return {
        "schema": "commission/1",
        "packet_digest": packet.packet_digest,
        "input_digest": decision.input_digest,
        "disposition": decision.disposition,
        "reason": decision.reason,
        "target": target,
        "target_id": decision.target_id,
        "target_revision": decision.target_revision,
        "review": "pending_independent_review",
    }


def source_identities(sources: Sequence[Source]) -> list[dict[str, Any]]:
    """Serialisable snapshot of exact source identities at this instant."""
    return [copy.deepcopy(source.model_dump()) for source in sources]


def commission_artifact_bound(
    artifact: Artifact,
    *,
    locale: str,
    packet: ReportingPacket,
    decision: CommissionDecision,
    target: dict[str, str] | None,
) -> bool:
    """A resumed draft must already be bound to this commission."""
    if artifact.locale != locale or artifact.status not in {
        "held",
        "reviewed",
        "needs_reporting",
        "failed",
    }:
        return False
    if artifact.role != "original" or artifact.parent_hash:
        return False
    commission = artifact.editorial.get("commission")
    if not isinstance(commission, dict):
        return False
    if commission != commission_record(packet, decision, target):
        return False
    hold = artifact.editorial.get("hold")
    if artifact.status == "held":
        if not isinstance(hold, dict) or hold != {
            "reason": "independent_review_required",
            "review": "pending_independent_review",
        }:
            return False
    elif not isinstance(hold, dict) or hold.get("review") != artifact.status:
        return False
    if target is None:
        if (
            artifact.coverage.disposition != "new"
            or artifact.coverage.existing_post_id
        ):
            return False
    elif (
        artifact.coverage.disposition != "update_existing"
        or artifact.coverage.existing_post_id != target["canonical_id"]
    ):
        return False
    try:
        return source_identities(artifact.sources) == source_identities(packet.sources)
    except Exception:  # noqa: BLE001 - malformed stored draft fails closed
        return False


def writer_result_problem(
    artifact: Any, locale: str, expected_sources: list[dict[str, Any]]
) -> tuple[str, tuple[str, ...]] | None:
    """Validate returned locale/original/source identity against the snapshot."""
    if not isinstance(artifact, Artifact):
        return ("invalid_writer_result", ("artifact",))
    if artifact.locale != locale:
        return ("writer_locale_mismatch", ("artifact.locale",))
    if artifact.role != "original" or artifact.parent_hash:
        return ("writer_result_mismatch", ("artifact.role",))
    if not isinstance(artifact.sources, list):
        return ("writer_source_mismatch", ("artifact.sources",))
    try:
        actual = source_identities(artifact.sources)
    except Exception:  # noqa: BLE001 - malformed writer result fails closed
        return ("writer_source_mismatch", ("artifact.sources",))
    if actual != expected_sources:
        return ("writer_source_mismatch", ("artifact.sources",))
    return None


def commission_event_payload(
    post: Post,
    expected: ManifestExpectation,
    manifest: Mapping[str, Any],
    request: CommissionRequest,
    packet: ReportingPacket,
    decision: CommissionDecision,
) -> dict[str, Any]:
    decision_dict = decision.to_dict()
    target = decision_dict.get("target")
    return {
        "schema": "commission/1",
        "tenant": post.tenant,
        "site": request.scope.site,
        "assignment_id": post.id,
        "manifest_id": expected.manifest_id,
        "manifest_hash": manifest.get("hash") or "",
        "purpose": manifest.get("purpose") or "",
        "packet_digest": packet.packet_digest,
        "input_digest": decision.input_digest,
        "disposition": decision.disposition,
        "reason": decision.reason,
        "decision": decision_dict,
        "target": target,
        "target_id": decision.target_id,
        "target_revision": decision.target_revision,
        "missing_refs": list(decision.missing_refs),
        "terminal": decision.disposition in {"skip", "needs_reporting"},
    }


def commission_refusal_payload(
    reason: str,
    *,
    refs: tuple[str, ...] = (),
    packet: ReportingPacket | None = None,
    decision: CommissionDecision | None = None,
    expected: ManifestExpectation | None = None,
    kind: str = "hold",
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target = None
    if decision is not None and decision.target is not None:
        target = {
            "canonical_id": decision.target.canonical_id,
            "revision": decision.target.revision,
        }
    payload = {
        "decision": "hold" if kind == "review" else kind,
        "reason": reason,
        "retryable": False,
        "terminal": kind in {"skip", "needs_reporting"},
        "missing_refs": list(refs),
        "commission": {
            "schema": "commission/1",
            "packet_digest": packet.packet_digest if packet is not None else "",
            "input_digest": decision.input_digest if decision is not None else "",
            "disposition": decision.disposition if decision is not None else "",
            "reason": reason,
            "missing_refs": list(decision.missing_refs)
            if decision is not None
            else list(refs),
            "target": target,
            "target_id": decision.target_id if decision is not None else "",
            "target_revision": (
                decision.target_revision if decision is not None else ""
            ),
            "manifest_id": expected.manifest_id if expected is not None else "",
            "manifest_hash": (
                expected.manifest_hash if expected is not None else ""
            ),
            "purpose": expected.purpose if expected is not None else "",
        },
    }
    if plan is not None:
        payload["plan"] = copy.deepcopy(dict(plan))
    return payload


def stored_sources_match(post: Post, packet: ReportingPacket) -> bool:
    """Whether every stored source list is exactly the selected packet."""
    try:
        expected = source_identities(packet.sources)
        if post.sources and source_identities(post.sources) != expected:
            return False
        if post.artifacts and not post.sources:
            return False
        for artifact in post.artifacts.values():
            if source_identities(artifact.sources) != expected:
                return False
    except Exception:  # noqa: BLE001 - malformed stored sources fail closed
        return False
    return True


def stored_commission_problem(
    stored: Mapping[str, Any],
    *,
    post_id: str,
    expected: ManifestExpectation,
    manifest: Mapping[str, Any],
    packet: ReportingPacket,
    decision: CommissionDecision,
    target: dict[str, str] | None,
) -> str | None:
    """Check a previously recorded commission still binds today's exact result."""
    stored_target = stored.get("target")
    stored_disposition = stored.get("disposition")
    if stored_disposition == "update_existing":
        if (
            not isinstance(stored_target, dict)
            or target is None
            or stored_target.get("canonical_id") != target["canonical_id"]
            or stored_target.get("revision") != target["revision"]
        ):
            return "stale_target"
    elif stored_target not in (None, {}):
        return "stale_target"
    if (
        stored.get("assignment_id") != post_id
        or stored.get("manifest_id") != expected.manifest_id
        or stored.get("manifest_hash") != manifest.get("hash")
        or stored.get("packet_digest") != packet.packet_digest
        or stored.get("decision") != decision.to_dict()
    ):
        return "commission_changed"
    return None


__all__ = [
    "apply_plan_to_brief",
    "blank",
    "commission_artifact_bound",
    "render_plan_context",
    "commission_event_payload",
    "commission_record",
    "commission_refusal_payload",
    "commission_target_conflict",
    "commission_writer_brief",
    "resolve_commission_target",
    "source_identities",
    "stored_commission_problem",
    "stored_sources_match",
    "validate_commission_inputs",
    "validate_commission_post",
    "writer_result_problem",
]
