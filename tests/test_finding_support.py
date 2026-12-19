"""Offline tests for provider finding support judgments and story narrowing.

The paired fixture is a synthetic ``market-intelligence/1`` capture in the
exact provider support shape (origin labels, issuer/original_reporting/
republication roles, verbatim quotes, code-point spans and support-aware
finding ids).  No live provider, network, credential, writer or destination is
used; the writer-prompt proof injects one bounded fake transport only.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from editorial.models import PASSAGE_CHAR_LIMIT
from editorial.prompts import WRITER_GUIDANCE
from editorial.providers import research_commissioning as rc
from editorial.providers.commission import (
    Authority,
    CoverageSnapshot,
    Scope,
)
from editorial.providers.reporting_packet import (
    build_reporting_packet,
    canonical_json,
)
from tests import document_set_comparison as dsc
from tests.dec7_bounded_transport import BoundedSingleUseTransport
from tests.test_document_set_comparison import (
    _bounded_coverage_eval,
    _config,
    _profile_file,
    _sha,
    _write_paired,
)

ROOT = Path(__file__).resolve().parents[1]
RUN4C_SUPPORT_FIXTURE = (
    ROOT / "tests" / "fixtures" / "run4c_support_paired.json"
)
SUPPORT_FIXTURE = (
    ROOT / "tests" / "fixtures" / "research_api" / "support_paired.json"
)
TENANT = "t_api_fixture"
SITE = "s_api_fixture"
TOPIC = "cinderport:inner-harbour-berthing-fees:2027"
RUN_ID = "run_api_fixture_support_sources"
PINNED_MODEL = "recording-offline"
SUPPORT_FIELDS = (
    "ref",
    "sourceId",
    "url",
    "contentHash",
    "quote",
    "quoteDigest",
    "start",
    "end",
    "origin",
    "role",
)


def _load_support() -> dict:
    return json.loads(SUPPORT_FIXTURE.read_text(encoding="utf-8"))


def _underlying_pair(fixture: dict) -> dict:
    """Pairs keyed by provider finding id for scenario assertions."""
    return {
        row["findingId"]: row
        for row in fixture["companion"]["body"]["report"]["findings"]
    }


def _normalized_origin(value: str) -> str:
    return " ".join(value.casefold().split())


def _adapter_kwargs(fixture: dict, **overrides) -> dict:
    companion_digest = "sha256:" + hashlib.sha256(
        canonical_json(fixture["companion"]["body"]).encode("utf-8")
    ).hexdigest()
    values = {
        "tenant": TENANT,
        "site_id": SITE,
        "run_id": fixture["runId"],
        "profile_revision": 4,
        "profile_hash": fixture["companion"]["body"]["assignment"]["profile"][
            "hash"
        ],
        "assignment_id": "post_support",
        "purpose": "article",
        "topic_identity": TOPIC,
        "profile_id": "p_cinderport_desk",
        "context_expiry": datetime(2027, 4, 6, 10, 0, tzinfo=timezone.utc),
        "as_of": datetime(2027, 4, 5, 10, 0, tzinfo=timezone.utc),
        "expected_companion_digest": companion_digest,
    }
    values.update(overrides)
    return values


def _complete_empty_coverage() -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id="cov_support",
        revision="cov_r1",
        scope=Scope(TENANT, SITE),
        items=(),
        complete=True,
    )


def _run_adapter(fixture: dict, *, coverage: CoverageSnapshot | None = None):
    return rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(
            fixture,
            coverage=coverage or _complete_empty_coverage(),
        ),
    )


def _recompute_support_ids(fixture: dict) -> None:
    """Recompute support-aware companion finding ids after a test mutation."""
    companion = fixture["companion"]["body"]
    read_by_ref = {row["ref"]: row for row in companion["readSources"]}
    for finding in companion["report"]["findings"]:
        source_ids = [
            read_by_ref[ref]["sourceId"] for ref in finding["sourceRefs"]
        ]
        finding["findingId"] = rc._stable_finding_id(
            statement=finding["statement"],
            what_changed=finding["whatChanged"],
            affected_segments=finding["affectedSegments"],
            confidence=finding["confidence"],
            source_ids=source_ids,
            support=finding.get("support"),
        )


def _refresh_companion_digest(fixture: dict) -> None:
    legacy = fixture["legacy"]["body"]
    fixture["companion"]["body"]["researchResultDigest"] = (
        "sha256:"
        + hashlib.sha256(canonical_json(legacy).encode("utf-8")).hexdigest()
    )


def _write_support_corpus(base: Path, fixture: dict) -> Path:
    corpus = base / "corpus"
    (corpus / "raw").mkdir(parents=True)
    (corpus / "extracted").mkdir()
    sources = []
    documents = []
    for index, source in enumerate(fixture["legacy"]["body"]["sources"], 1):
        doc_id = f"d{index}"
        data = source["excerpt"].encode("utf-8")
        rel_raw = f"raw/{doc_id}.txt"
        rel_ext = f"extracted/{doc_id}.txt"
        (corpus / rel_raw).write_bytes(data)
        (corpus / rel_ext).write_bytes(data)
        digest = _sha(data)
        documents.append((rel_raw, data))
        documents.append((rel_ext, data))
        sources.append(
            {
                "id": doc_id,
                "cited_url": source["url"],
                "usable": True,
                "exclusion_reason": None,
                "fetch": {
                    "http_status": 200,
                    "final_url": source["url"],
                    "fetched_at_utc": source["fetchedAt"],
                    "raw_path": rel_raw,
                    "raw_sha256": digest,
                },
                "source_metadata": {
                    "canonical_url": source["url"],
                    "published_at_utc": source["publishedAt"],
                    "modified_at_utc": source["publishedAt"],
                },
                "temporal_check": {"status": "pre_cutoff"},
                "extracted_body": {"path": rel_ext, "sha256": digest},
            }
        )
    manifest = {
        "cutoff_utc": "2027-04-05T09:00:00Z",
        "summary": {
            "usable_ids": [row["id"] for row in sources],
            "excluded_ids": [],
        },
        "sources": sources,
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (corpus / "manifest.json").write_bytes(manifest_bytes)
    lines = [f"{_sha(manifest_bytes)}  ./manifest.json"]
    lines += [f"{_sha(data)}  ./{rel}" for rel, data in documents]
    (corpus / "checksums.sha256").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return corpus


def _setup_support_harness(tmp_path: Path, fixture: dict | None = None):
    fixture = copy.deepcopy(fixture or _load_support())
    profile = _profile_file(tmp_path)
    fixture["companion"]["body"]["assignment"]["profile"] = {
        "revision": 1,
        "hash": "sha256:" + _sha(profile.read_bytes()),
    }
    corpus = _write_support_corpus(tmp_path, fixture)
    config, prior = _config(
        tmp_path,
        profile=profile,
        manifest_sha=_sha((corpus / "manifest.json").read_bytes()),
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    paired_path = _write_paired(tmp_path, fixture)
    return config_path, corpus, prior, paired_path, fixture


class _TrustedCounter:
    def __init__(self, bound: int = 8000):
        self.bound = bound
        self.requests: list[str] = []

    def __call__(self, canonical: str) -> int:
        parsed = json.loads(canonical)
        assert set(parsed) == {"system", "user", "payload", "model"}
        self.requests.append(canonical)
        return self.bound


class _RecordingInner:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[dict] = []

    def __call__(self, request: dict) -> dict:
        from tests import dec7_replay

        self.calls.append(copy.deepcopy(request))
        payload = (
            dec7_replay.plan_payload_from_request(request)
            if dec7_replay.is_plan_request(request)
            else self.payload
        )
        return {
            "model": PINNED_MODEL,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(payload)},
                }
            ],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": 700,
                "total_tokens": 1600,
            },
        }


def _held_draft_payload(quote: str, source_id: str) -> dict:
    return {
        "title": "Cinderport berthing support verification",
        "dek": "Recorded transport response; held pending independent review.",
        "slug": "cinderport-berthing-support-verification",
        "excerpt": "Recorded transport response; held pending review.",
        "body_markdown": (
            "## What the notices state\n\n"
            + quote
            + "\n\n## Review status\n\n"
            "This synthetic recording exercises the commissioned writer only "
            "and remains held pending independent review."
        ),
        "meta_title": "Cinderport berthing support verification",
        "meta_description": "Synthetic recording for the support evidence path.",
        "claims": [
            {
                "text": "The notice states the inner-harbour berthing fee.",
                "quote": quote,
                "source_id": source_id,
            }
        ],
    }


def test_support_gate_keeps_plain_and_attribution_required_findings():
    fixture = _load_support()
    pairs = _underlying_pair(fixture)
    issuer_id = next(
        fid
        for fid, row in pairs.items()
        if row["support"][0]["role"] == "issuer"
    )
    repub_id = next(
        fid
        for fid, row in pairs.items()
        if row["support"][0]["role"] == "republication"
    )
    same_origin_id = next(
        fid
        for fid, row in pairs.items()
        if len(row["support"]) == 2
        and len({_normalized_origin(s["origin"]) for s in row["support"]}) == 1
        and all(s["role"] == "original_reporting" for s in row["support"])
        and len({s["origin"] for s in row["support"]}) == 2
    )
    separate_origin_id = next(
        fid
        for fid, row in pairs.items()
        if len(row["support"]) == 2
        and len({_normalized_origin(s["origin"]) for s in row["support"]}) == 2
        and all(s["role"] == "original_reporting" for s in row["support"])
    )
    issuer_origin_shared_id = next(
        fid
        for fid, row in pairs.items()
        if fid not in {issuer_id, repub_id, same_origin_id, separate_origin_id}
    )
    assert len({issuer_id, repub_id, same_origin_id, separate_origin_id, issuer_origin_shared_id}) == 5

    result = _run_adapter(fixture)
    assert result.status == "consideration"
    assert result.inputs is not None
    assert {row.finding_id for row in result.material.findings} == {
        issuer_id,
        repub_id,
        same_origin_id,
        separate_origin_id,
        issuer_origin_shared_id,
    }
    assert result.material.excluded_findings == ()

    expected_authority = Authority(
        scope="cinderport harbour authority",
        identity=issuer_id,
    )
    by_finding = {
        finding.finding_id: finding for finding in result.material.findings
    }
    assert (
        by_finding[issuer_id].attribution_required,
        by_finding[issuer_id].attribution,
    ) == (False, "")
    assert (
        by_finding[separate_origin_id].attribution_required,
        by_finding[separate_origin_id].attribution,
    ) == (False, "")
    assert by_finding[repub_id].attribution_required is True
    assert by_finding[repub_id].attribution == "Regional Wire"
    assert by_finding[same_origin_id].attribution_required is True
    assert (
        by_finding[same_origin_id].attribution
        == "Cinderport Municipal Record Office"
    )
    assert by_finding[issuer_origin_shared_id].attribution_required is True
    assert by_finding[issuer_origin_shared_id].attribution == (
        "Other Register (origin: cinderport HARBOUR authority)"
    )

    authorities = {
        fact.key: fact.controlling_authority
        for fact in result.inputs.request.required_facts
    }
    issuer_fact_key = next(
        key
        for key, authority in authorities.items()
        if authority == expected_authority
    )
    assert set(authorities.values()) == {expected_authority, None}
    assert len(authorities) == 5
    attributed_facts = {
        fact.attribution
        for fact in result.inputs.request.required_facts
        if fact.attribution_required
    }
    assert attributed_facts == {
        "Regional Wire",
        "Cinderport Municipal Record Office",
        "Other Register (origin: cinderport HARBOUR authority)",
    }
    assert {
        fact.controlling_authority is None and fact.attribution_required
        for fact in result.inputs.request.required_facts
    } == {True, False}
    for fact in result.inputs.request.required_facts:
        if fact.attribution_required:
            assert fact.controlling_authority is None
            assert fact.attribution
        else:
            assert fact.attribution == ""

    passages = [row["passageId"] for row in result.inputs.manifest["passages"]]
    assert passages == [
        "ev_issuer_notice",
        "ev_regional_wire",
        "ev_municipal_41",
        "ev_municipal_42",
        "ev_harbour_gazette",
        "ev_other_register",
    ]

    records = [
        record
        for entries in result.inputs.provenance.records.values()
        for record in entries
    ]
    issuer_records = [
        record
        for record in records
        if record.fact.key == issuer_fact_key
    ]
    assert [(r.eligibility, r.authority) for r in issuer_records] == [
        ("primary", expected_authority)
    ]
    assert issuer_records[0].root == (
        f"research_origin:{RUN_ID}:cinderport harbour authority"
    )
    other_records = [
        record for record in records if record.fact.key != issuer_fact_key
    ]
    assert {record.eligibility for record in other_records} == {"primary"}
    assert {record.authority for record in other_records} == {None}
    assert {record.root for record in other_records} == {
        f"research_origin:{RUN_ID}:cinderport municipal record office",
        f"research_origin:{RUN_ID}:harbour gazette",
        f"research_origin:{RUN_ID}:cinderport harbour authority",
        f"research_origin:{RUN_ID}:regional wire",
    }

    # The real policy proceeds on all supported findings, one-root facts with
    # attribution, to an actionable new.
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"
    assert packet.decision.reason == "new_topic_uncovered"
    assert len(result.inputs.request.required_facts) == 5
    assert result.material.what_changed == tuple(
        row["statement"]
        for row in fixture["companion"]["body"]["report"]["findings"]
    )


@pytest.mark.parametrize(
    ("mutation", "expected_reason", "expected_ref"),
    [
        (
            lambda f: f["companion"]["body"]["report"]["findings"][0]["support"][
                0
            ].__setitem__("quoteDigest", "sha256:" + "0" * 64),
            "support_invalid",
            "report.findings[0].support[0].quoteDigest",
        ),
        (
            lambda f: f["companion"]["body"]["report"]["findings"][0]["support"][
                0
            ].__setitem__("contentHash", "sha256:" + "1" * 64),
            "support_binding_mismatch",
            "report.findings[0].support[0]",
        ),
        (
            lambda f: f["companion"]["body"]["report"]["findings"][0]["support"][
                0
            ].__setitem__("start", 1),
            "support_invalid",
            "report.findings[0].support[0].span",
        ),
        (
            lambda f: f["companion"]["body"]["report"]["findings"][2]["support"].pop(),
            "support_binding_mismatch",
            "report.findings[2].support",
        ),
    ],
)
def test_tampered_support_fields_fail_closed(
    mutation, expected_reason: str, expected_ref: str
):
    fixture = _load_support()
    mutation(fixture)
    result = build_result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture),
    )
    assert build_result.status == "hold"
    assert build_result.reason == expected_reason
    assert expected_ref in build_result.missing_refs
    assert build_result.inputs is None
    assert build_result.facts == ()


def test_no_support_finding_is_excluded_and_recorded_reasons_flow_through_harness(
    tmp_path: Path,
):
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    excluded_finding = companion["report"]["findings"][0]
    excluded_finding.pop("support")
    repub_finding = next(
        row
        for row in companion["report"]["findings"]
        if row is not excluded_finding and row["support"][0]["role"] == "republication"
    )
    _recompute_support_ids(fixture)
    excluded_id = excluded_finding["findingId"]
    remaining_ids = {
        row["findingId"]
        for row in companion["report"]["findings"]
        if row is not excluded_finding
    }

    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    assert {row.finding_id for row in result.material.findings} == remaining_ids
    assert {
        (row.finding_id, row.issue) for row in result.material.excluded_findings
    } == {(excluded_id, "missing_reporting")}
    kept_repub = next(
        row
        for row in result.material.findings
        if row.finding_id == repub_finding["findingId"]
    )
    assert kept_repub.attribution_required is True
    assert kept_repub.attribution == "Regional Wire"
    assert len(result.inputs.request.required_facts) == len(remaining_ids)
    passages = {
        row["passageId"] for row in result.inputs.manifest["passages"]
    }
    assert "ev_issuer_notice" not in passages
    assert "ev_regional_wire" in passages
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"

    # The same recorded exclusion appears through the document-set harness,
    # whose incomplete coverage still reaches genuine terminal needs_reporting
    # before any writer/review model call.
    config_path, corpus, prior, paired_path, _ = _setup_support_harness(
        tmp_path, fixture
    )
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert report["status"] == "no_draft"
    assert report["blockers"] == []
    assert report["assessment"]["disposition"] == "needs_reporting"
    assert report["assessment"]["reason"] == "unknown_coverage"
    assert report["assessment"]["terminal"] is True
    recorded = report["assessment"]["excluded_findings"]
    assert {(row["finding_id"], row["issue"]) for row in recorded} == {
        (excluded_id, "missing_reporting"),
    }
    assert report["provider_result"]["excluded_findings"] == recorded
    assert report["review_inputs"]["required_points"] == []
    assert prepared is not None
    terminal = dsc.run_prepared_draft(
        prepared, tmp_path / "no-support-work", model_transport=object()
    )
    assert terminal["refusal_decision"] == "needs_reporting"
    assert terminal["refusal_reason"] == "unknown_coverage"
    assert terminal["artifact_revision"] is None
    assert terminal["model_calls"] == 0


def test_two_support_quotes_for_one_ref_are_kept_as_one_root_and_reach_passage():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "republication"
    )
    finding["support"][0]["role"] = "original_reporting"
    support = finding["support"][0]
    second_quote = "Regional Wire separately reported the same berthing fee change."
    second_start = 500
    finding["support"].append(
        {
            **support,
            "quote": second_quote,
            "quoteDigest": "sha256:"
            + hashlib.sha256(second_quote.encode("utf-8")).hexdigest(),
            "start": second_start,
            "end": second_start + len(second_quote),
        }
    )
    _recompute_support_ids(fixture)
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    kept = next(
        row for row in result.material.findings if row.finding_id == finding["findingId"]
    )
    assert kept.attribution_required is True
    assert kept.attribution == "Regional Wire"
    assert len(kept.support) == 2
    passage = next(
        row
        for row in result.inputs.manifest["passages"]
        if row["passageId"] == support["ref"]
    )
    assert support["quote"] in passage["quote"]
    assert second_quote in passage["quote"]
    assert len(passage["quote"]) <= PASSAGE_CHAR_LIMIT
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"
    source_passage = next(
        source for source in packet.sources if source.id == support["sourceId"]
    )
    assert any(
        support["quote"] in text and second_quote in text
        for text in source_passage.passages
    )


def test_identical_duplicate_support_entry_is_rejected():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "republication"
    )
    finding["support"].append(copy.deepcopy(finding["support"][0]))
    _recompute_support_ids(fixture)
    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture),
    )
    assert result.status == "hold"
    assert result.reason == "support_invalid"
    assert result.inputs is None


def test_source_ref_without_support_entry_is_rejected():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if len(row["support"]) == 2 and len(row["sourceRefs"]) == 2
    )
    finding["support"].pop()
    _recompute_support_ids(fixture)
    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture),
    )
    assert result.status == "hold"
    assert result.reason == "support_binding_mismatch"
    assert result.inputs is None


def test_support_quote_outside_retained_excerpt_is_accepted_and_reaches_writer_passage():
    fixture = _load_support()
    legacy = fixture["legacy"]["body"]
    companion = fixture["companion"]["body"]
    issuer = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "issuer"
    )
    support = issuer["support"][0]
    original_quote = support["quote"]
    source = next(
        row
        for row in legacy["sources"]
        if row["sourceId"] == support["sourceId"]
    )
    binding = next(
        row for row in companion["readSources"] if row["ref"] == support["ref"]
    )
    # The companion retains only a bounded selection (prefix) of the full
    # document; the provider verified the support quote later in that full
    # document, outside the retained excerpt.
    retained_excerpt = original_quote[:40]
    selection_start = 12
    source["excerpt"] = retained_excerpt
    binding["excerptDigest"] = (
        "sha256:" + hashlib.sha256(retained_excerpt.encode("utf-8")).hexdigest()
    )
    binding["selection"] = {
        "kind": "selected_passage",
        "unit": "unicode_code_point",
        "start": selection_start,
        "end": selection_start + len(retained_excerpt),
    }
    support["start"] = selection_start + len(retained_excerpt) + 25
    support["end"] = support["start"] + len(original_quote)
    _recompute_support_ids(fixture)
    _refresh_companion_digest(fixture)

    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    assert issuer["findingId"] in {
        row.finding_id for row in result.material.findings
    }
    passage = next(
        row
        for row in result.inputs.manifest["passages"]
        if row["passageId"] == support["ref"]
    )
    assert original_quote in passage["quote"]
    assert retained_excerpt in passage["quote"]
    assert len(passage["quote"]) <= PASSAGE_CHAR_LIMIT
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"
    issuer_source = next(
        row for row in packet.sources if row.id == support["sourceId"]
    )
    assert any(original_quote in text for text in issuer_source.passages)


def test_support_quote_inside_excerpt_with_wrong_text_is_rejected():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    issuer = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "issuer"
    )
    support = issuer["support"][0]
    wrong_quote = support["quote"][:-1] + "!"
    assert len(wrong_quote) == len(support["quote"])
    assert wrong_quote != support["quote"]
    support["quote"] = wrong_quote
    support["quoteDigest"] = (
        "sha256:" + hashlib.sha256(wrong_quote.encode("utf-8")).hexdigest()
    )
    _recompute_support_ids(fixture)
    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture),
    )
    assert result.status == "hold"
    assert result.reason == "support_binding_mismatch"
    assert "report.findings[0].support[0].span" in result.missing_refs
    assert result.inputs is None


def test_writer_prompt_and_review_inputs_carry_attribution_and_all_supported_findings(
    tmp_path: Path, monkeypatch
):
    from editorial.providers import llm

    def deny_live(*_args, **_kwargs):
        raise AssertionError("ambient model call must not be reached")

    monkeypatch.setattr(llm, "chat", deny_live)
    monkeypatch.setattr(llm, "chain", deny_live)
    monkeypatch.setattr(llm, "resolve_providers", deny_live)
    monkeypatch.setattr(llm, "gateway_chat_completion", deny_live)

    fixture = _load_support()
    pairs = _underlying_pair(fixture)
    supported_ids = set(pairs)
    assert len(supported_ids) == 5
    repub_id = next(
        fid
        for fid, row in pairs.items()
        if row["support"][0]["role"] == "republication"
    )
    same_origin_id = next(
        fid
        for fid, row in pairs.items()
        if len(row["support"]) == 2
        and len({_normalized_origin(s["origin"]) for s in row["support"]}) == 1
        and all(s["role"] == "original_reporting" for s in row["support"])
    )
    issuer_origin_shared_id = next(
        fid
        for fid, row in pairs.items()
        if fid
        not in {
            repub_id,
            same_origin_id,
            next(
                f
                for f, r in pairs.items()
                if r["support"][0]["role"] == "issuer"
            ),
            next(
                f
                for f, r in pairs.items()
                if len(r["support"]) == 2
                and len({_normalized_origin(s["origin"]) for s in r["support"]})
                == 2
            ),
        }
    )
    expected_attribution = {
        repub_id: "Regional Wire",
        same_origin_id: "Cinderport Municipal Record Office",
        issuer_origin_shared_id: "Other Register (origin: cinderport HARBOUR authority)",
    }

    config_path, corpus, prior, paired_path, _ = _setup_support_harness(
        tmp_path, fixture
    )
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert prepared is not None
    assert report["status"] == "no_draft"
    assert report["excluded_findings"] == []
    assert report["review_inputs"]["required_points"] == []
    assert {
        row["statement"] for row in prepared["required_findings"]
    } == {
        pairs[fid]["statement"] for fid in supported_ids
    }

    def builder(request):
        assert {
            row["statement"] for row in request["required_findings"]
        } == {pairs[fid]["statement"] for fid in supported_ids}
        rows = []
        for finding in request["required_findings"]:
            for document in request["prior_documents"]:
                rows.append(
                    {
                        "finding_id": finding["id"],
                        "document_id": document["id"],
                        "judgment": "materially_new",
                        "reason": "The supplied prior body does not state this fee change.",
                        "prior_excerpts": [],
                        "actionable_difference": (
                            "Update the guide with the May 2027 inner-harbour fee change."
                        ),
                    }
                )
        return rows

    evaluated_report, evaluated, coverage_transport, coverage_calls = (
        _bounded_coverage_eval(tmp_path, prepared, builder)
    )
    assert coverage_transport.call_count == 1
    assert len(coverage_calls) == 1
    assert evaluated_report["blockers"] == []
    assert evaluated_report["status"] == "ready"
    assert evaluated_report["assessment"]["disposition"] == "update_existing"
    assert evaluated is not None

    points = evaluated["report"]["review_inputs"]["required_points"]
    points_text = json.dumps(points, ensure_ascii=False)
    assert {row["description"] for row in points} == {
        " ".join(pairs[fid]["statement"].split()) for fid in supported_ids
    }
    assert {row["id"] for row in points} == supported_ids
    assert evaluated["required_points"] == points
    assert evaluated["report"]["review_inputs"]["required_points_source"] == (
        "derived_from_validated_findings"
    )
    points_by_id = {row["id"]: row for row in points}
    for fid in supported_ids:
        point = points_by_id[fid]
        if fid in expected_attribution:
            assert point["attribution_required"] is True
            assert point["attribution"] == expected_attribution[fid]
            assert point["attribution"] in points_text
        else:
            assert "attribution_required" not in point
            assert "attribution" not in point

    sources = evaluated["probe"]["packet"].sources
    assert len(sources) == 6
    source_ids = {
        row["sourceId"]
        for row in fixture["legacy"]["body"]["sources"]
        if row["url"] in {source.url for source in sources}
    }
    assert {source.id for source in sources} == source_ids
    quote = sources[0].passages[0] if sources[0].passages else sources[0].text
    payload = _held_draft_payload(quote, sources[0].id)
    inner = _RecordingInner(payload)
    counter = _TrustedCounter()
    transport = BoundedSingleUseTransport(
        inner=inner,
        run_record_path=tmp_path / "support-writer.jsonl",
        pinned_model=PINNED_MODEL,
        input_token_counter=counter,
        max_output_tokens=24000,
        input_rate_units_per_token=2,
        output_rate_units_per_token=10,
        approved_ceiling_units=5_000_000,
        max_calls=2,
    )
    outcome = dsc.run_prepared_draft(
        evaluated, tmp_path / "support-work", model_transport=transport
    )
    assert outcome["state"] == "held"
    assert outcome["artifact_revision"] == 1
    assert outcome["model_calls"] == 2
    assert transport.call_count == 2 and len(inner.calls) == 2
    prompt_text = inner.calls[1]["system"] + "\n" + inner.calls[1]["user"]
    assert "Bounded research analysis" in prompt_text
    assert "Attribution-required facts:" in prompt_text
    assert (
        "in-text attribution naming who reported it and whom they cited"
        in prompt_text
    )
    assert "never present it as your own assertion" in prompt_text
    assert (
        "Consecutive facts from the same source within a paragraph may share one attribution"
        in prompt_text
    )
    assert "name the source at least once in every paragraph" in prompt_text
    assert WRITER_GUIDANCE in prompt_text
    for fid in supported_ids:
        assert " ".join(pairs[fid]["statement"].split()) in points_text
    for fid, attribution in expected_attribution.items():
        assert pairs[fid]["statement"] in prompt_text
        assert attribution in prompt_text
    assert "Regional Wire" in prompt_text
    assert "Other Register" in prompt_text
    assert "Other Register (origin: cinderport HARBOUR authority)" in prompt_text


def test_one_root_claim_fails_independent_review_when_stated_without_attribution():
    from editorial.models import Source
    from tests.test_claim_review import (
        _article,
        _assertion_review,
        _cite,
        _copy_span,
        _point_review,
        _review_response,
        _run,
    )

    fixture = _load_support()
    result = _run_adapter(fixture)
    one_root = next(
        row
        for row in result.material.findings
        if row.attribution_required
    )
    points, blockers = dsc._required_points_from_findings([one_root])
    assert blockers == [] and points is not None
    point = points[0]
    assert point["attribution_required"] is True
    assert point["attribution"] == one_root.attribution
    statement = point["description"]
    sources = [
        Source(
            id="src_one_root",
            url="https://regional-wire.example/reports/cinderport-berthing-fee",
            text=statement,
            passages=[statement],
            passage_ids=["p_one"],
        )
    ]
    artifact = _article(
        title="Synthetic one-root report",
        dek="Synthetic dek.",
        slug="synthetic-one-root-report",
        body_markdown=statement,
        excerpt="Synthetic excerpt.",
        meta_title="Synthetic title",
        meta_description="Synthetic description.",
        tags=["tag"],
    )

    def review_factory(request):
        assertion_specs = {}
        for assertion in request["assertions"]:
            assertion_specs[assertion["text"]] = _assertion_review(
                citations=[_cite(sources, "src_one_root", "p_one", statement)]
            )
        point_specs = {
            point["id"]: _point_review(
                "present",
                citations=[_cite(sources, "src_one_root", "p_one", statement)],
                copy_spans=[_copy_span(request, "/body_markdown", statement)],
            )
        }
        return _review_response(request, assertion_specs, point_specs)

    review, _ext_calls, rev_calls = _run(
        artifact,
        sources,
        review_factory=review_factory,
        required_points=points,
        extraction_assertive={"/body_markdown": [("fact", statement)]},
    )
    assert rev_calls[0]["required_points"] == points
    assert review["complete"] is True
    assert review["blockers"] == []
    (point_review,) = review["required_point_reviews"]
    assert point_review["verdict"] == "omitted"
    assert point_review.get("attribution_missing") is True
    assert "missing attribution" in point_review["reason"]


def test_findings_with_disclosed_conflicts_and_one_root_support_reach_writer():
    from editorial import commissioning
    from editorial.models import Brief, Post, PostState

    fixture = _load_support()
    conflict = (
        "One source attributes the closure to Profepa, while another attributes "
        "it to the state environmental prosecutor; the accounts conflict."
    )
    fixture["companion"]["body"]["report"]["unresolvedConflicts"] = [conflict]
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    assert result.material.unresolved_conflicts == (conflict,)
    assert result.inputs.analysis is not None
    assert result.inputs.analysis.unresolved_conflicts == (conflict,)
    assert result.inputs.analysis.overflow_fields == ()
    post = Post(
        id="post_support",
        tenant=TENANT,
        state=PostState.QUEUED,
        brief=Brief.model_validate(
            {
                "tenant": TENANT,
                "destination": {
                    "adapter": "filesystem",
                    "site_id": SITE,
                    "domain": "cinderport.example",
                },
                "locales": ["en"],
                "target": {"mode": "new"},
                "topic": {"question": "What changed in Cinderport berthing fees?"},
                "evidence": {
                    "manifest_hash": result.inputs.expected.manifest_hash,
                    "min_sources": 1,
                },
                "policy": {"approval": "none", "publish": False},
            }
        ),
    )
    brief, problem = commissioning.commission_writer_brief(
        post,
        result.inputs.request,
        None,
        result.inputs.analysis,
        result.inputs.companion_digest,
        provenance=result.inputs.provenance,
    )
    assert problem is None and brief is not None
    action = brief.requirements.action
    assert conflict in action
    assert "present the competing accounts" in action
    assert "do not resolve them" in action


def _append_support_row(
    finding: dict,
    template: dict,
    *,
    origin: str,
    role: str,
    quote: str,
    start: int = 5000,
) -> None:
    row = copy.deepcopy(template)
    row["origin"] = origin
    row["role"] = role
    row["quote"] = quote
    row["quoteDigest"] = "sha256:" + hashlib.sha256(
        quote.encode("utf-8")
    ).hexdigest()
    row["start"] = start
    row["end"] = start + len(quote)
    finding["support"].append(row)


def _fact_records(result, finding) -> list:
    return [
        record
        for entries in result.inputs.provenance.records.values()
        for record in entries
        if record.fact.value == finding.statement
    ]


def test_mixed_origins_in_one_ref_form_one_root_group():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if _normalized_origin(row["support"][0]["origin"])
        == "cinderport harbour authority"
        and row["support"][0]["role"] == "original_reporting"
    )
    _append_support_row(
        finding,
        finding["support"][0],
        origin="Second Newsroom",
        role="original_reporting",
        quote="A second passage in the same record states the same fee change.",
        start=5300,
    )
    _recompute_support_ids(fixture)
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    kept = next(
        row for row in result.material.findings if row.finding_id == finding["findingId"]
    )
    assert kept.attribution_required is True
    assert "Second Newsroom" in kept.attribution
    assert "cinderport HARBOUR authority" in kept.attribution
    records = _fact_records(result, kept)
    assert len(records) == 1
    assert records[0].eligibility == "primary"
    assert "second newsroom" in records[0].root
    assert "cinderport harbour authority" in records[0].root


def test_mixed_roles_in_one_ref_keep_one_root_and_issuer_authority():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if _normalized_origin(row["support"][0]["origin"])
        == "cinderport harbour authority"
        and row["support"][0]["role"] == "original_reporting"
    )
    _append_support_row(
        finding,
        finding["support"][0],
        origin="Second Agency",
        role="issuer",
        quote="The second agency also issued a statement about the same fee.",
        start=5600,
    )
    _recompute_support_ids(fixture)
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    kept = next(
        row for row in result.material.findings if row.finding_id == finding["findingId"]
    )
    assert kept.attribution_required is False
    assert kept.attribution == ""
    records = _fact_records(result, kept)
    assert len(records) == 1
    assert records[0].eligibility == "primary"
    assert "second agency" in records[0].root
    assert "cinderport harbour authority" in records[0].root
    fact = next(
        row
        for row in result.inputs.request.required_facts
        if row.key == records[0].fact.key
    )
    assert fact.controlling_authority == Authority(
        scope="second agency", identity=finding["findingId"]
    )


def test_two_refs_with_distinct_origins_form_two_independent_roots():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if len(row["support"]) == 2
        and len({_normalized_origin(s["origin"]) for s in row["support"]}) == 2
    )
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    kept = next(
        row for row in result.material.findings if row.finding_id == finding["findingId"]
    )
    assert kept.attribution_required is False
    records = _fact_records(result, kept)
    assert len(records) == 2
    assert {record.eligibility for record in records} == {"primary"}
    assert len({record.root for record in records}) == 2


def test_republication_only_finding_is_attributed_and_two_roots_are_plain():
    fixture = _load_support()
    repub = next(
        row
        for row in fixture["companion"]["body"]["report"]["findings"]
        if row["support"][0]["role"] == "republication"
    )
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    kept = next(
        row for row in result.material.findings if row.finding_id == repub["findingId"]
    )
    assert kept.attribution_required is True
    assert kept.attribution == "Regional Wire"
    points, blockers = dsc._required_points_from_findings([kept])
    assert blockers == [] and points is not None
    assert points[0]["attribution_required"] is True
    assert points[0]["attribution"] == "Regional Wire"

    two_root_fixture = _load_support()
    two_root = next(
        row
        for row in two_root_fixture["companion"]["body"]["report"]["findings"]
        if len(row["support"]) == 2
        and len({_normalized_origin(s["origin"]) for s in row["support"]}) == 2
    )
    for row in two_root["support"]:
        row["role"] = "republication"
    _recompute_support_ids(two_root_fixture)
    two_root_result = _run_adapter(two_root_fixture)
    assert two_root_result.status == "consideration"
    assert two_root_result.inputs is not None
    kept_plain = next(
        row
        for row in two_root_result.material.findings
        if row.finding_id == two_root["findingId"]
    )
    assert kept_plain.attribution_required is False
    assert kept_plain.attribution == ""
    records = _fact_records(two_root_result, kept_plain)
    assert len(records) == 2
    assert {record.eligibility for record in records} == {"primary"}
    assert len({record.root for record in records}) == 2


def test_origins_linked_through_shared_ref_form_one_root_group():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if len(row["sourceRefs"]) == 2
        and all(s["role"] == "original_reporting" for s in row["support"])
    )
    first_ref, second_ref = finding["sourceRefs"]
    first_template = next(s for s in finding["support"] if s["ref"] == first_ref)
    second_template = next(s for s in finding["support"] if s["ref"] == second_ref)
    finding["support"] = []
    for template, origin, quote, start in (
        (first_template, "Alpha Bureau", "Alpha bureau reports the fee change.", 5000),
        (first_template, "Shared Bureau", "Shared bureau passage one on the fee.", 5300),
        (second_template, "Shared Bureau", "Shared bureau passage two on the fee.", 5600),
        (second_template, "Beta Bureau", "Beta bureau separate account of the fee.", 5900),
    ):
        _append_support_row(
            finding,
            template,
            origin=origin,
            role="original_reporting",
            quote=quote,
            start=start,
        )
    _recompute_support_ids(fixture)
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    kept = next(
        row for row in result.material.findings if row.finding_id == finding["findingId"]
    )
    assert kept.attribution_required is True
    for origin_label in ("Alpha Bureau", "Shared Bureau", "Beta Bureau"):
        assert origin_label in kept.attribution
    records = _fact_records(result, kept)
    assert len(records) == 2
    assert {record.eligibility for record in records} == {"primary"}
    assert len({record.root for record in records}) == 1
    assert "alpha bureau" in records[0].root
    assert "shared bureau" in records[0].root
    assert "beta bureau" in records[0].root


def test_semantic_support_problem_excludes_only_its_finding():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    repub = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "republication"
    )
    repub["support"][0]["role"] = "original_reporting"
    issuer = companion["report"]["findings"][0]
    _append_support_row(
        issuer,
        issuer["support"][0],
        origin="Second Authority",
        role="issuer",
        quote="A second authority also issued a conflicting order.",
        start=5200,
    )
    _recompute_support_ids(fixture)
    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    expected_excluded = {
        (issuer["findingId"], "ambiguous_controlling_authority")
    }
    assert {
        (row.finding_id, row.issue)
        for row in result.material.excluded_findings
    } == expected_excluded
    kept_ids = {
        row["findingId"]
        for row in companion["report"]["findings"]
        if row["findingId"] != issuer["findingId"]
    }
    assert {row.finding_id for row in result.material.findings} == kept_ids
    assert len(result.inputs.request.required_facts) == 4
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"


def test_run4c_packet_keeps_every_support_quote_whole_in_writer_and_reviewer_passages():
    from editorial.models import Brief
    from editorial.providers import claim_review, writer

    fixture = json.loads(RUN4C_SUPPORT_FIXTURE.read_text(encoding="utf-8"))
    legacy = fixture["legacy"]["body"]
    companion = fixture["companion"]["body"]
    assignment = companion["assignment"]
    companion_digest = "sha256:" + hashlib.sha256(
        canonical_json(companion).encode("utf-8")
    ).hexdigest()
    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        tenant=legacy["tenantId"],
        site_id=legacy["siteId"],
        run_id=legacy["runId"],
        profile_revision=assignment["profile"]["revision"],
        profile_hash=assignment["profile"]["hash"],
        assignment_id="assignment_run4c_regression",
        purpose="article",
        topic_identity="document_set_topic_988be55c05e4d6c3cccd27a921ea502e",
        profile_id="p_run4c_regression",
        context_expiry=datetime(
            2026, 12, 19, 21, 47, 26, 524000, tzinfo=timezone.utc
        ),
        as_of=datetime(2026, 12, 18, 21, 47, 26, 524000, tzinfo=timezone.utc),
        expected_companion_digest=companion_digest,
    )
    assert result.status == "consideration" and result.inputs is not None
    kept_ids = {row.finding_id for row in result.material.findings}
    assert len(kept_ids) == 16

    quotes: list[tuple[str, str]] = []
    for finding in companion["report"]["findings"]:
        if finding["findingId"] not in kept_ids:
            continue
        for row in finding.get("support") or []:
            if row["quote"]:
                quotes.append((row["sourceId"], row["quote"]))
    assert len(quotes) == 30

    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert len(packet.sources) == 6
    packet_by_source = {source.id: source for source in packet.sources}
    for source in packet.sources:
        assert source.passages
        assert all(
            1 <= len(passage) <= PASSAGE_CHAR_LIMIT
            for passage in source.passages
        )

    for source_id, quote in quotes:
        source = packet_by_source[source_id]
        assert any(quote in passage for passage in source.passages), (
            source_id,
            quote,
        )

    brief = Brief.model_validate(
        {
            "tenant": legacy["tenantId"],
            "mode": "brief",
            "locales": ["en"],
            "topic": {
                "question": assignment["question"],
                "primary_keyword": "Quintana Roo land risks",
            },
            "evidence": {"min_sources": 1},
            "policy": {"approval": "owner", "publish": False},
        }
    )
    writer_prompt = writer._write_prompt(
        brief=brief, locale="en", sources=list(packet.sources)
    )
    assert WRITER_GUIDANCE in writer_prompt
    assert "the same report" in WRITER_GUIDANCE
    pinned = {
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
        "checker": {"model": "glm-5.3-flash", "family": "zhipu"},
    }
    wire_sources = claim_review._wire_sources(
        claim_review._freeze_sources(list(packet.sources))
    )
    review_request = claim_review._build_review_request(
        {
            "digest": "sha256:" + "a" * 64,
            "locale": "en",
            "deliverable": "article",
            "surfaces": [],
            "assertions": [],
        },
        pinned,
        wire_sources,
        [{"id": "point_demo", "description": "State the change."}],
    )
    review_passages = {
        source["id"]: [passage["text"] for passage in source["passages"]]
        for source in review_request["sources"]
    }
    for source_id, quote in quotes:
        assert quote in writer_prompt, (source_id, quote)
        assert any(quote in passage for passage in review_passages[source_id]), (
            source_id,
            quote,
        )


def test_support_quote_outside_excerpt_keeps_long_excerpt_and_quote_whole():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    legacy = fixture["legacy"]["body"]
    issuer = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "issuer"
    )
    support = issuer["support"][0]
    original_quote = support["quote"]
    source = next(
        row
        for row in legacy["sources"]
        if row["sourceId"] == support["sourceId"]
    )
    binding = next(
        row for row in companion["readSources"] if row["ref"] == support["ref"]
    )
    retained_excerpt = "R" * 1900
    selection_start = 12
    source["excerpt"] = retained_excerpt
    binding["excerptDigest"] = (
        "sha256:" + hashlib.sha256(retained_excerpt.encode("utf-8")).hexdigest()
    )
    binding["selection"] = {
        "kind": "selected_passage",
        "unit": "unicode_code_point",
        "start": selection_start,
        "end": selection_start + len(retained_excerpt),
    }
    support["start"] = selection_start + len(retained_excerpt) + 25
    support["end"] = support["start"] + len(original_quote)
    _recompute_support_ids(fixture)
    _refresh_companion_digest(fixture)

    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    passage = next(
        row
        for row in result.inputs.manifest["passages"]
        if row["passageId"] == support["ref"]
    )
    assert retained_excerpt in passage["quote"]
    assert original_quote in passage["quote"]
    assert passage["quote"] == (
        retained_excerpt + "\n\n" + original_quote
    )
    assert len(passage["quote"]) <= PASSAGE_CHAR_LIMIT
    assert len(passage["quote"]) > 2000
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    issuer_source = next(
        row for row in packet.sources if row.id == support["sourceId"]
    )
    assert passage["quote"] in issuer_source.passages


def test_compose_passage_quote_spills_overflow_quotes_whole_without_trimming():
    excerpt = "E" * 11940
    first = "F" * 50
    overflow = "O" * 100
    combined, retained, leftover = rc._compose_passage_quote(
        excerpt, [first, overflow]
    )
    assert retained == len(excerpt)
    assert leftover == (overflow,)
    assert combined == excerpt + rc._PASSAGE_QUOTE_SEPARATOR + first
    assert len(combined) <= rc.PASSAGE_CHAR_LIMIT
    assert overflow not in combined
    assert len(overflow) <= PASSAGE_CHAR_LIMIT


def test_commissioning_holds_named_errors_at_passage_and_total_bounds(monkeypatch):
    fixture = _load_support()
    monkeypatch.setattr(rc, "PASSAGE_CHAR_LIMIT", 50)
    passage_result = _run_adapter(fixture)
    assert passage_result.status == "hold"
    assert passage_result.reason == "passage_overflow"
    assert passage_result.inputs is None

    monkeypatch.setattr(rc, "PASSAGE_CHAR_LIMIT", PASSAGE_CHAR_LIMIT)
    monkeypatch.setattr(rc, "PASSAGE_TOTAL_CHAR_LIMIT", 100)
    total_result = _run_adapter(fixture)
    assert total_result.status == "hold"
    assert total_result.reason == "passages_total_overflow"
    assert total_result.inputs is None


def test_overflow_support_quotes_become_whole_support_only_passages():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    finding = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "issuer"
    )
    base = finding["support"][0]
    quotes: list[str] = []
    rows = []
    for index in range(20):
        quote = f"QUOTE{index:02d}_" + "x" * 592
        assert len(quote) == 600
        start = 10_000 + index * 1_000
        row = {key: base[key] for key in SUPPORT_FIELDS}
        row["quote"] = quote
        row["quoteDigest"] = (
            "sha256:" + hashlib.sha256(quote.encode("utf-8")).hexdigest()
        )
        row["start"] = start
        row["end"] = start + len(quote)
        rows.append(row)
        quotes.append(quote)
    finding["support"] = rows
    _recompute_support_ids(fixture)
    _refresh_companion_digest(fixture)

    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    manifest = result.inputs.manifest
    manifest_passages = manifest["passages"]
    assert all(
        1 <= len(row["quote"]) <= PASSAGE_CHAR_LIMIT
        for row in manifest_passages
    )
    assert any(
        row["passageId"].startswith("support_")
        or ":support:" in row["passageId"]
        for row in manifest_passages
    )
    for quote in quotes:
        assert any(quote in row["quote"] for row in manifest_passages), quote

    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    for quote in quotes:
        assert any(
            quote in passage
            for source in packet.sources
            for passage in source.passages
        ), quote
